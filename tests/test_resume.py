"""Paired-round retention and evaluation resume, entirely with fake measurements."""

import contextlib
import copy
from dataclasses import asdict
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

import rlmoe as rl
from rlmoe import HOLDOUT, MeasurementError, Program


def measurement(serial):
    return {"time": float(serial), "energy": serial / 10, "wall": serial + 0.5}


class InterleavedResumeTests(unittest.TestCase):
    def setUp(self):
        self.binaries = {name: Path(name) for name in ("O2", "O3", "HolyCC")}
        self.backend = mock.Mock(spec=["sample"])

    def test_mid_round_failure_retains_only_complete_rounds_and_calls_callback_once(
        self,
    ):
        previous = {name: [] for name in self.binaries}
        snapshots = []

        def sample(binary):
            serial = self.backend.sample.call_count
            if serial == 5:
                raise MeasurementError("interrupted mid-round")
            return measurement(serial)

        self.backend.sample.side_effect = sample
        with self.assertRaisesRegex(MeasurementError, "interrupted mid-round"):
            rl.interleaved(
                self.backend,
                self.binaries,
                3,
                0,
                random.Random(7),
                previous=previous,
                on_round=lambda rows: snapshots.append(copy.deepcopy(rows)),
            )
        self.assertEqual(self.backend.sample.call_count, 5)
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(previous, snapshots[0])
        self.assertEqual({len(rows) for rows in previous.values()}, {1})
        self.assertEqual({rows[0]["time"] for rows in previous.values()}, {1, 2, 3})

    def test_failure_in_first_round_leaves_no_partial_samples_or_checkpoint(self):
        previous = {name: [] for name in self.binaries}
        callback = mock.Mock()
        self.backend.sample.side_effect = [
            measurement(1),
            MeasurementError("first round failed"),
        ]
        with self.assertRaisesRegex(MeasurementError, "first round failed"):
            rl.interleaved(
                self.backend,
                self.binaries,
                2,
                0,
                random.Random(7),
                previous=previous,
                on_round=callback,
            )
        self.assertEqual(previous, {name: [] for name in self.binaries})
        callback.assert_not_called()

    def test_resume_appends_only_missing_aligned_rounds_and_excludes_repeated_warmups(
        self,
    ):
        previous = {
            name: [measurement(index)] for index, name in enumerate(self.binaries, 1)
        }
        original = copy.deepcopy(previous)
        emitted = {name: [] for name in self.binaries}
        checkpoints = []

        def sample(binary):
            value = measurement(100 + self.backend.sample.call_count)
            emitted[binary.name].append(value)
            return value

        self.backend.sample.side_effect = sample
        result = rl.interleaved(
            self.backend,
            self.binaries,
            3,
            2,
            random.Random(7),
            previous=previous,
            on_round=lambda rows: checkpoints.append(copy.deepcopy(rows)),
        )
        self.assertEqual(self.backend.sample.call_count, (2 + 2) * len(self.binaries))
        self.assertEqual(
            [{len(rows) for rows in saved.values()} for saved in checkpoints],
            [{2}, {3}],
        )
        for name, rows in result.items():
            with self.subTest(variant=name):
                self.assertEqual(rows[:1], original[name])
                self.assertEqual(rows[1:], emitted[name][2:])
                self.assertEqual(len(rows), 3)
        serials = [row["time"] for rows in result.values() for row in rows]
        self.assertEqual(len(serials), len(set(serials)))

    def test_invalid_previous_keys_or_counts_fail_before_any_measurement(self):
        valid = {name: [measurement(1)] for name in self.binaries}
        invalid = [
            {},
            {name: rows for name, rows in valid.items() if name != "O2"},
            {**valid, "unexpected": [measurement(1)]},
            {**valid, "O2": []},
            {name: [measurement(1)] * 4 for name in self.binaries},
        ]
        for previous in invalid:
            with self.subTest(previous=previous):
                before = copy.deepcopy(previous)
                callback = mock.Mock()
                with self.assertRaises(ValueError):
                    rl.interleaved(
                        self.backend,
                        self.binaries,
                        3,
                        2,
                        random.Random(7),
                        previous=previous,
                        on_round=callback,
                    )
                self.backend.sample.assert_not_called()
                callback.assert_not_called()
                self.assertEqual(previous, before)

    def test_already_complete_skips_warmups_measurements_and_callback(self):
        previous = {name: [measurement(1), measurement(2)] for name in self.binaries}
        before = copy.deepcopy(previous)
        callback = mock.Mock()
        result = rl.interleaved(
            self.backend,
            self.binaries,
            2,
            5,
            random.Random(7),
            previous=previous,
            on_round=callback,
        )
        self.assertEqual(result, before)
        self.assertEqual(previous, before)
        self.backend.sample.assert_not_called()
        callback.assert_not_called()


class EvaluateResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="holycc-resume-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("O0", "O1", "O2", "O3", "HolyCC", "DQN-only"):
            (self.root / name).write_bytes(b"test binary")
        self.out = self.root / "report.json"
        self.progress_path = self.out.with_suffix(".partial.json")
        self.argv = [
            "eval",
            str(self.root / "unused-model"),
            "--out",
            str(self.out),
            "--cache",
            str(self.root / "unused-cache"),
            "--corpus",
            str(self.root / "unused-corpus"),
            "--split",
            "train",
            "--programs",
            "2mm",
            "--datasets",
            "MINI",
            "--repeats",
            "3",
            "--warmups",
            "0",
            "--search-budget",
            "3",
        ]
        settings = rl.Settings()
        self.manifest = {
            "model_sha256": "synthetic-model-hash",
            "settings": asdict(settings),
            "training_programs": ["2mm", "atax"],
            "heldout_programs": list(HOLDOUT),
            "timesteps": 1,
            "prefill_transitions": 0,
            "total_seconds": 0.0,
            "learn_seconds": 0.0,
            "backend_stats": {},
        }
        self.backend = mock.Mock(
            spec=["fingerprint", "stats", "sample", "build", "check"]
        )
        self.backend.fingerprint = {"test-backend": "v1"}
        self.backend.stats = {"compile_seconds": 0.0, "benchmark_seconds": 0.0}
        self.backend.build.side_effect = lambda program, dataset, level: (
            self.root / f"O{level}"
        )
        self.backend.check.side_effect = lambda program, dataset, sequence: {
            "passed": True,
            "checked_sequence": list(sequence),
        }
        self.backend.sample.side_effect = self.sample
        self.serial = 0
        self.fail_at = None
        self.emitted = []
        all_programs = {
            name: Program(name, self.root / f"{name}.c", self.root)
            for name in ("2mm", "atax")
        }
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(
            mock.patch.object(rl, "Backend", return_value=self.backend)
        )
        patches.enter_context(
            mock.patch.object(rl, "discover_programs", return_value=all_programs)
        )
        patches.enter_context(
            mock.patch.object(
                rl,
                "load_agent",
                return_value=(
                    mock.Mock(),
                    self.manifest,
                    settings,
                    np.zeros(rl.FEATURE_DIM),
                    np.ones(rl.FEATURE_DIM),
                ),
            )
        )
        patches.enter_context(mock.patch.object(rl, "RLMOEEnv"))
        self.policy = patches.enter_context(
            mock.patch.object(rl, "policy_rollout", return_value=(0,))
        )
        self.tuning = {
            "candidate_count": 3,
            "rejected": [],
            "samples": [],
            "min_gain": 0.02,
        }
        self.tune = patches.enter_context(
            mock.patch.object(rl, "tune", return_value=((1,), self.tuning))
        )
        self.sequence_binary = patches.enter_context(
            mock.patch.object(
                rl,
                "sequence_binary",
                side_effect=lambda backend, program, dataset, sequence: (
                    self.root / ("HolyCC" if sequence == (1,) else "DQN-only")
                ),
            )
        )

    def sample(self, binary):
        self.serial += 1
        if self.serial == self.fail_at:
            raise MeasurementError("test interruption mid-round")
        value = measurement(self.serial)
        self.emitted.append((binary.name, value))
        return value

    def args(self, resume=False, **changes):
        return rl.evaluation_args(
            self.root,
            **(
                dict(
                    model=self.root / "unused-model",
                    out=self.out,
                    split="train",
                    programs=["2mm"],
                    datasets=["MINI"],
                    repeats=3,
                    warmups=0,
                    search_budget=3,
                    resume=resume,
                    eval_cores=(rl.CORE,),
                )
                | changes
            ),
        )

    def evaluate(self, resume=False, **changes):
        with contextlib.redirect_stdout(io.StringIO()):
            rl.evaluate(self.args(resume, **changes))

    def interrupt_after_one_round(self):
        # Five comparison variants plus DQN-only; fail on the second sample of round two.
        self.fail_at = 8
        with self.assertRaisesRegex(MeasurementError, "test interruption mid-round"):
            self.evaluate()
        self.fail_at = None
        self.assertFalse(self.out.exists())
        return json.loads(self.progress_path.read_text())

    def assert_no_more_work(self, counts):
        self.assertEqual(
            (
                self.policy.call_count,
                self.tune.call_count,
                self.backend.check.call_count,
                self.backend.build.call_count,
                self.sequence_binary.call_count,
                self.backend.sample.call_count,
            ),
            counts,
        )

    def work_counts(self):
        return (
            self.policy.call_count,
            self.tune.call_count,
            self.backend.check.call_count,
            self.backend.build.call_count,
            self.sequence_binary.call_count,
            self.backend.sample.call_count,
        )

    def test_resume_defaults_off_and_can_be_enabled_without_expanding_cli(self):
        self.assertFalse(self.args().resume)
        self.assertTrue(self.args(resume=True).resume)
        with mock.patch.object(rl, "evaluate") as evaluate:
            rl.main(["eval"])
        evaluate.assert_called_once_with()

    def test_interrupted_progress_resumes_without_reselection_rechecking_or_duplicate_samples(
        self,
    ):
        progress = self.interrupt_after_one_round()
        self.assertEqual(set(progress), {"signature", "cases", "active", "costs"})
        args = self.args()
        self.assertEqual(
            progress["signature"],
            rl.digest(
                {
                    "model": self.manifest["model_sha256"],
                    "backend": self.backend.fingerprint,
                    "programs": ["2mm"],
                    "datasets": ["MINI"],
                    "repeats": 3,
                    "warmups": 0,
                    "search_budget": 3,
                    "tune_repeats": args.tune_repeats,
                    "min_gain": args.min_gain,
                    "seed": args.seed,
                }
            ),
        )
        self.assertEqual(progress["cases"], [])
        active = progress["active"]
        self.assertEqual(
            set(active),
            {
                "program",
                "dataset",
                "policy",
                "sequence",
                "tuning",
                "samples",
                "correctness",
            },
        )
        self.assertEqual((active["program"], active["dataset"]), ("2mm", "MINI"))
        self.assertEqual(active["policy"], [0])
        self.assertEqual(active["sequence"], [1])
        self.assertEqual(active["tuning"], self.tuning)
        self.assertEqual(
            active["correctness"],
            {
                "passed": True,
                "checked_sequence": [1],
                "policy": {"passed": True, "checked_sequence": [0]},
            },
        )
        self.assertEqual(
            set(active["samples"]), {"O0", "O1", "O2", "O3", "HolyCC", "DQN-only"}
        )
        self.assertEqual({len(rows) for rows in active["samples"].values()}, {1})
        self.assertEqual(
            {rows[0]["time"] for rows in active["samples"].values()}, set(range(1, 7))
        )
        self.assertEqual(
            set(progress["costs"]),
            {"selection_seconds", "correctness_seconds", "final_measurement_seconds"},
        )
        self.evaluate(resume=True)
        self.policy.assert_called_once()
        self.tune.assert_called_once()
        self.assertEqual(self.backend.check.call_count, 2)
        self.assertEqual(self.backend.sample.call_count, 8 + 2 * 6)
        result = json.loads(self.out.read_text())
        self.assertTrue(result["method"]["resumed"])
        self.assertEqual(len(result["cases"]), 1)
        row = result["cases"][0]
        self.assertEqual(row["sequence"], [rl.RECIPES[1].name])
        self.assertEqual(row["policy_sequence"], [rl.RECIPES[0].name])
        for name, rows in row["samples"].items():
            with self.subTest(variant=name):
                self.assertEqual(len(rows), 3)
                self.assertEqual(rows[:1], active["samples"][name])
                self.assertEqual(
                    rows[1:],
                    [
                        value
                        for variant, value in self.emitted
                        if variant == name and value["time"] > 8
                    ],
                )
        serials = [
            sample["time"] for rows in row["samples"].values() for sample in rows
        ]
        self.assertEqual(len(serials), len(set(serials)))
        self.assertNotIn(
            7, serials
        )  # The successful sample from the interrupted round was discarded.
        final_progress = json.loads(self.progress_path.read_text())
        self.assertIsNone(final_progress["active"])
        self.assertEqual(final_progress["cases"], result["cases"])

    def test_stdout_has_only_requested_tables_while_details_go_to_sidecars(self):
        for datasets, filename in (
            (list(rl.DATASETS[1:]), "default.json"),
            (["SMALL", "MEDIUM"], "two.json"),
        ):
            with (
                self.subTest(datasets=datasets),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                args = self.args(
                    out=self.root / filename,
                    datasets=datasets,
                    search_budget=0,
                    repeats=1,
                )
                rl.evaluate(args)
            tables = stdout.getvalue().strip().split("\n\n")
            self.assertEqual([t.splitlines()[0] for t in tables], datasets)
            self.assertTrue(all(len(t.splitlines()) == 8 for t in tables))
            self.assertTrue(all("runtime" in t and "codeSize" in t for t in tables))
            report = json.loads(args.out.read_text())
            self.assertEqual(report["summary"]["bootstrap_samples"], 2000)
            self.assertTrue(args.out.with_suffix(".md").exists())
            self.assertTrue(args.out.with_suffix(".csv").exists())

    def test_failed_dqn_ablation_is_not_reported_as_correct(self):
        self.backend.check.side_effect = [
            dict(passed=True),
            dict(passed=False, reason="DQN arrays differ"),
        ]
        self.evaluate(repeats=1)
        report = json.loads(self.out.read_text())
        self.assertFalse(report["cases"][0]["correctness"]["passed"])
        self.assertFalse(report["summary"]["cases"][0]["correctness_passed"])
        self.assertIn(
            "not correctness-qualified", self.out.with_suffix(".md").read_text()
        )

    def test_completed_case_can_publish_report_on_resume_without_any_more_work(self):
        with mock.patch.object(
            rl, "write_report", side_effect=OSError("test report publication failure")
        ):
            with self.assertRaisesRegex(OSError, "publication failure"):
                self.evaluate()
        self.assertFalse(self.out.exists())
        progress = json.loads(self.progress_path.read_text())
        self.assertIsNone(progress["active"])
        self.assertEqual(len(progress["cases"]), 1)
        counts = self.work_counts()
        self.evaluate(resume=True)
        self.assert_no_more_work(counts)
        self.assertEqual(json.loads(self.out.read_text())["cases"], progress["cases"])

    def test_changed_request_signature_is_rejected_without_touching_progress_or_doing_work(
        self,
    ):
        self.interrupt_after_one_round()
        original = self.progress_path.read_bytes()
        counts = self.work_counts()
        changes = [
            {"programs": ["atax"]},
            {"datasets": ["SMALL"]},
            {"repeats": 4},
            {"warmups": 1},
            {"search_budget": 0},
            {"tune_repeats": 6},
            {"min_gain": 0.5},
            {"seed": 8},
            {"eval_cores": rl.TRAIN_CORES},
        ]
        for change in changes:
            with self.subTest(change=change):
                with self.assertRaisesRegex(
                    ValueError, "incompatible with this exact evaluation request"
                ):
                    self.evaluate(resume=True, **change)
                self.assert_no_more_work(counts)
                self.assertEqual(self.progress_path.read_bytes(), original)
                self.assertFalse(self.out.exists())
        for mapping, key in (
            (self.manifest, "model_sha256"),
            (self.backend.fingerprint, "test-backend"),
        ):
            with (
                self.subTest(identity=key),
                mock.patch.dict(mapping, {key: "changed identity"}),
            ):
                with self.assertRaisesRegex(
                    ValueError, "incompatible with this exact evaluation request"
                ):
                    self.evaluate(resume=True)
                self.assert_no_more_work(counts)
                self.assertEqual(self.progress_path.read_bytes(), original)

    def test_existing_partial_requires_explicit_resume(self):
        self.interrupt_after_one_round()
        original = self.progress_path.read_bytes()
        counts = self.work_counts()
        with self.assertRaisesRegex(ValueError, "partial report exists:.*use --resume"):
            self.evaluate()
        self.assert_no_more_work(counts)
        self.assertEqual(self.progress_path.read_bytes(), original)

    def test_existing_report_and_sidecars_are_never_overwritten_even_with_resume(self):
        paths = [
            self.out,
            self.out.with_suffix(".csv"),
            self.out.with_suffix(".md"),
            self.progress_path,
        ]
        for path in paths:
            path.write_text(f"existing content: {path.name}")
        original = {path: path.read_bytes() for path in paths}
        counts = self.work_counts()
        for resume in (False, True):
            with (
                self.subTest(resume=resume),
                self.assertRaisesRegex(ValueError, "report already exists"),
            ):
                self.evaluate(resume=resume)
            self.assert_no_more_work(counts)
            self.assertEqual({path: path.read_bytes() for path in paths}, original)


if __name__ == "__main__":
    unittest.main()
