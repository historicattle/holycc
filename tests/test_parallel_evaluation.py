"""Paired concurrent rounds, wave-atomic resume and clustered reporting."""

import copy
import csv
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import rlmoe as rl
from test_report import case, document


class Meter:
    def __init__(self):
        self.core = rl.CORE
        self.stats = dict(compile_seconds=0.0, benchmark_seconds=0.0)
        self.shared = SimpleNamespace(
            lock=threading.Lock(), active=0, maximum=0, calls={}, fail=None
        )

    def sample(self, binary):
        with self.shared.lock:
            count = self.shared.calls.get(self.core, 0) + 1
            self.shared.calls[self.core] = count
            self.shared.active += 1
            self.shared.maximum = max(self.shared.maximum, self.shared.active)
        try:
            time.sleep(0.002)
            if self.shared.fail == (self.core, count):
                raise rl.MeasurementError("interrupted parallel wave")
            self.stats["benchmark_seconds"] += 0.002
            return dict(time=float(count), energy=count / 10, wall=count + 0.01)
        finally:
            with self.shared.lock:
                self.shared.active -= 1


class ParallelRoundTests(unittest.TestCase):
    def setUp(self):
        self.backend = Meter()
        self.binaries = {name: Path(name) for name in rl._VARIANTS}

    def test_rounds_run_concurrently_and_preserve_all_samples_and_pairing(self):
        snapshots = []
        result = rl.parallel_interleaved(
            self.backend,
            self.binaries,
            15,
            2,
            7,
            rl.TRAIN_CORES,
            on_round=lambda rows: snapshots.append(copy.deepcopy(rows)),
        )
        self.assertGreater(self.backend.shared.maximum, 1)
        self.assertEqual(sum(self.backend.shared.calls.values()), (4 * 2 + 15) * 5)
        self.assertEqual([len(rows["HolyCC"]) for rows in snapshots], [4, 8, 12, 15])
        self.assertEqual({len(rows) for rows in result.values()}, {15})
        for i in range(15):
            self.assertEqual(
                {rows[i]["core"] for rows in result.values()}, {rl.TRAIN_CORES[i % 4]}
            )
            self.assertEqual({rows[i]["wave"] for rows in result.values()}, {i // 4})
            self.assertTrue(all(rows[i]["time"] > 10 for rows in result.values()))
        self.assertGreater(self.backend.stats["benchmark_seconds"], 0)
        self.assertEqual(self.backend.core, rl.CORE)

    def test_failed_wave_retains_only_preceding_complete_waves(self):
        previous = {name: [] for name in self.binaries}
        snapshots = []
        self.backend.shared.fail = (rl.TRAIN_CORES[1], 6)
        with self.assertRaisesRegex(rl.MeasurementError, "interrupted"):
            rl.parallel_interleaved(
                self.backend,
                self.binaries,
                12,
                0,
                7,
                rl.TRAIN_CORES,
                previous=previous,
                on_round=lambda rows: snapshots.append(copy.deepcopy(rows)),
            )
        self.assertEqual(len(snapshots), 1)
        self.assertEqual({len(rows) for rows in previous.values()}, {4})
        self.assertEqual(previous, snapshots[0])
        self.assertEqual(self.backend.shared.active, 0)

    def test_resume_excludes_warmups_and_preserves_saved_samples(self):
        previous = rl.parallel_interleaved(
            self.backend, self.binaries, 4, 0, 7, rl.TRAIN_CORES
        )
        original = copy.deepcopy(previous)
        before = sum(self.backend.shared.calls.values())
        result = rl.parallel_interleaved(
            self.backend, self.binaries, 9, 1, 7, rl.TRAIN_CORES, previous=previous
        )
        self.assertEqual(sum(self.backend.shared.calls.values()) - before, (4 + 5) * 5)
        self.assertEqual({len(rows) for rows in result.values()}, {9})
        for name in self.binaries:
            self.assertEqual(result[name][:4], original[name])
        before = sum(self.backend.shared.calls.values())
        callback = mock.Mock()
        rl.parallel_interleaved(
            self.backend,
            self.binaries,
            9,
            3,
            7,
            rl.TRAIN_CORES,
            previous=result,
            on_round=callback,
        )
        self.assertEqual(sum(self.backend.shared.calls.values()), before)
        callback.assert_not_called()

    def test_resume_rejects_serial_samples_or_incomplete_waves_before_execution(self):
        for count in (1, 4):
            previous = {
                name: [dict(time=1.0, energy=1.0, wall=1.0)] * count
                for name in self.binaries
            }
            with self.assertRaises(ValueError):
                rl.parallel_interleaved(
                    self.backend,
                    self.binaries,
                    15,
                    2,
                    7,
                    rl.TRAIN_CORES,
                    previous=previous,
                )
        self.assertEqual(self.backend.shared.calls, {})


def parallel_case():
    data = case(times=tuple(range(1, 16)))
    for rows in data["samples"].values():
        for i, row in enumerate(rows):
            row.update(core=rl.TRAIN_CORES[i % 4], wave=i // 4)
    return data


class ClusteredReportingTests(unittest.TestCase):
    def test_cluster_bootstrap_matches_manual_whole_wave_resampling(self):
        data = parallel_case()
        baseline = np.array(
            [2, 4, 10, 11, 90, 70, 60, 50, 20, 30, 80, 40, 17, 25, 60.0]
        )
        target = np.arange(1, 16, dtype=float)
        for row, value in zip(data["samples"]["O2"], baseline):
            row["time"] = float(value)
        result = rl.summarize([data], seed=19)
        groups = [np.arange(i, min(i + 4, 15)) for i in range(0, 15, 4)]
        choices = np.random.default_rng(19).integers(0, 4, size=(2000, 4))
        ratios = []
        for selected in choices:
            indexes = np.concatenate([groups[i] for i in selected])
            ratios.append(np.median(baseline[indexes]) / np.median(target[indexes]))
        interval = result["cases"][0]["time_speedup"]["O2"]
        expected = np.quantile(ratios, [0.025, 0.975])
        np.testing.assert_allclose([interval["low"], interval["high"]], expected)
        self.assertAlmostEqual(
            interval["value"], np.median(baseline) / np.median(target)
        )
        self.assertEqual(result["bootstrap_unit"], "concurrent-wave")
        self.assertIn("not isolated", result["ci_scope"])

    def test_default_protocol_and_compact_tables_explicitly_identify_concurrent_load(
        self,
    ):
        self.assertEqual(rl.evaluation_args().eval_cores, rl.TRAIN_CORES)
        self.assertEqual(
            rl.evaluation_args(eval_cores=(rl.CORE,)).eval_cores, (rl.CORE,)
        )
        rows = [{name: dict(runtime=1.0, codeSize=100) for name in rl.VARIANTS}]
        self.assertIn("concurrent", rl.table("SMALL", rows, loaded=True))
        self.assertNotIn("concurrent", rl.table("SMALL", rows))

    def test_proportional_rounds_keep_exact_speedup_with_clustered_draws(self):
        result = rl.summarize([parallel_case()])
        for field in ("value", "low", "high"):
            self.assertAlmostEqual(
                result["aggregate"]["time_speedup"]["O2"][field], 2.0
            )

    def test_mismatched_core_or_wave_pairing_is_rejected(self):
        for field, value in (("core", 99), ("wave", 99)):
            data = parallel_case()
            data["samples"]["O2"][1][field] = value
            with self.assertRaisesRegex(ValueError, "paired wave/core"):
                rl.summarize([data])

    def test_csv_exports_actual_core_and_wave_and_report_identifies_loaded_conditions(
        self,
    ):
        data = document([parallel_case()])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "evaluation.json"
            rl.write_report(out, data)
            with out.with_suffix(".csv").open() as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                self.assertEqual(
                    reader.fieldnames[-2:], ["cpu_core", "measurement_wave"]
                )
            self.assertEqual(len(rows), 15 * 5)
            self.assertEqual(rows[0]["cpu_core"], str(rl.TRAIN_CORES[0]))
            self.assertIn(
                "CONCURRENT-LOAD EVALUATION", out.with_suffix(".md").read_text()
            )
            self.assertEqual(
                json.loads(out.read_text())["summary"]["bootstrap_unit"],
                "concurrent-wave",
            )


@unittest.skipUnless(
    os.environ.get("HOLYCC_INTEGRATION") == "1", "native multicore timing"
)
class NativeParallelEvaluation(unittest.TestCase):
    def test_native_binaries_are_measured_on_all_four_cores_without_changing_round_count(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            backend = rl.Backend(Path(directory))
            program = rl.discover_programs()["2mm"]
            binaries = {
                f"O{level}": backend.build(program, "MINI", level=level)
                for level in range(4)
            }
            binaries["HolyCC"] = rl.sequence_binary(backend, program, "MINI", ())
            result = rl.parallel_interleaved(backend, binaries, 7, 1, 7, rl.TRAIN_CORES)
            self.assertEqual({len(rows) for rows in result.values()}, {7})
            self.assertEqual(
                {row["core"] for row in result["HolyCC"]}, set(rl.TRAIN_CORES)
            )
            self.assertTrue(
                all(row["time"] > 0 for rows in result.values() for row in rows)
            )
            data = dict(
                program="2mm",
                dataset="MINI",
                samples=result,
                correctness=dict(passed=True),
                sequence=[],
                policy_sequence=[],
            )
            summary = rl.summarize([data])
            self.assertEqual(summary["bootstrap_unit"], "concurrent-wave")


if __name__ == "__main__":
    unittest.main()
