"""Synthetic paired-round reporting tests, with no benchmark artifacts."""

import copy
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import rlmoe as report


VARIANTS = ("O0", "O1", "O2", "O3", "HolyCC")


def case(
    program="2mm",
    dataset="MINI",
    o2=2.0,
    o3=3.0,
    times=(1.0, 2.0, 4.0, 8.0, 16.0),
    passed=True,
):
    factors = {"O0": 8, "O1": 4, "O2": o2, "O3": o3, "HolyCC": 1}
    samples = {
        variant: [
            {
                "time": time * factor,
                "energy": time * factor / 2,
                "wall": time * factor + 0.1,
            }
            for time in times
        ]
        for variant, factor in factors.items()
    }
    correctness: dict = {"passed": passed}
    if not passed:
        correctness["variants"] = {
            "HolyCC": {"passed": False, "reason": "A[0]: incorrect value"}
        }
    return {
        "program": program,
        "dataset": dataset,
        "samples": samples,
        "correctness": correctness,
        "sequence": ["scalar-cleanup"],
        "policy_sequence": ["scalar-cleanup"],
        "tuning": None,
    }


def document(cases):
    return {
        "cases": cases,
        "summary": report.summarize(cases, seed=7),
        "method": {"split": "train", "energy": "CPU seconds, not joules"},
        "costs": {"evaluation_seconds": 1.0},
        "training": {"timesteps": 1},
    }


class BootstrapTests(unittest.TestCase):
    def test_proportional_paired_rounds_have_exact_speedup_and_collapsed_ci(self):
        result = report.summarize([case()], seed=7)
        self.assertEqual(result["bootstrap_samples"], 2000)
        for scope in (result["cases"][0], result["aggregate"]):
            for metric in ("time_speedup", "energy_speedup"):
                for baseline, expected in (("O2", 2), ("O3", 3)):
                    with self.subTest(metric=metric, baseline=baseline):
                        interval = scope[metric][baseline]
                        for field in ("value", "low", "high"):
                            self.assertAlmostEqual(interval[field], expected)

    def test_seeded_ci_matches_paired_bootstrap_of_ratios_of_medians(self):
        data = case(times=(1.0, 3.0, 4.0, 10.0, 20.0))
        baseline = np.array([2.0, 12.0, 9.0, 15.0, 80.0])
        target = np.array([row["time"] for row in data["samples"]["HolyCC"]])
        for sample, value in zip(data["samples"]["O2"], baseline):
            sample["time"] = float(value)
        before = copy.deepcopy(data)
        first = report.summarize([data], seed=19)
        self.assertEqual(first, report.summarize([data], seed=19))
        self.assertEqual(data, before)
        indexes = np.random.default_rng(19).integers(
            0, len(target), size=(2000, len(target))
        )
        paired_ratios = np.median(baseline[indexes], axis=1) / np.median(
            target[indexes], axis=1
        )
        low, high = np.quantile(paired_ratios, [0.025, 0.975])
        interval = first["cases"][0]["time_speedup"]["O2"]
        self.assertAlmostEqual(
            interval["value"], np.median(baseline) / np.median(target)
        )
        self.assertAlmostEqual(interval["low"], low)
        self.assertAlmostEqual(interval["high"], high)
        self.assertNotAlmostEqual(interval["value"], np.median(baseline / target))

    def test_sizes_are_weighted_within_kernel_before_equal_kernel_weight(self):
        cases = [
            case("2mm", "MINI", o2=4, o3=16),
            case("2mm", "SMALL", o2=16, o3=64),
            case("atax", "MINI", o2=1, o3=1),
        ]
        result = report.summarize(cases)
        # 2mm contributes sqrt(4*16)=8, not two independent program votes.
        self.assertAlmostEqual(
            result["aggregate"]["time_speedup"]["O2"]["value"], math.sqrt(8)
        )
        self.assertAlmostEqual(
            result["aggregate"]["time_speedup"]["O3"]["value"], math.sqrt(32)
        )
        self.assertAlmostEqual(
            result["aggregate"]["energy_speedup"]["O2"]["value"], math.sqrt(8)
        )

    def test_zero_cpu_proxy_makes_case_and_full_suite_ratio_unavailable(self):
        for variant in ("O2", "HolyCC"):
            with self.subTest(variant=variant):
                zero = case("2mm")
                for sample in zero["samples"][variant]:
                    sample["energy"] = 0
                result = report.summarize([zero, case("atax")])
                missing = {"value": None, "low": None, "high": None}
                self.assertEqual(result["cases"][0]["energy_speedup"]["O2"], missing)
                self.assertEqual(result["aggregate"]["energy_speedup"]["O2"], missing)
                markdown = report.render_report(document([zero]))
                self.assertIn("N/A", markdown)
                self.assertNotIn("Infinity", markdown)

    def test_undefined_bootstrap_draws_make_whole_ci_unavailable_not_filtered(self):
        data = case(times=(1, 2, 3))
        for variant in ("O2", "HolyCC"):
            data["samples"][variant][0]["energy"] = 0
        result = report.summarize([data])
        interval = result["cases"][0]["energy_speedup"]["O2"]
        self.assertAlmostEqual(interval["value"], 2)
        self.assertIsNone(interval["low"])
        self.assertIsNone(interval["high"])

    def test_correctness_failure_stays_in_rows_and_aggregate(self):
        cases = [case("2mm", o2=4), case("atax", o2=0.25, passed=False)]
        result = report.summarize(cases)
        self.assertEqual(len(result["cases"]), 2)
        self.assertFalse(result["cases"][1]["correctness_passed"])
        self.assertAlmostEqual(result["aggregate"]["time_speedup"]["O2"]["value"], 1)
        markdown = report.render_report(document(cases))
        self.assertIn("1/2 passed; 1 failed", markdown)
        self.assertIn("not correctness-qualified", markdown)
        self.assertIn("| atax | MINI | FAIL |", markdown)
        self.assertIn("A[0]: incorrect value", markdown)

    def test_dqn_ablation_does_not_drop_a_case_with_a_different_unmeasured_recipe(self):
        measured = case("2mm")
        measured["samples"]["DQN-only"] = copy.deepcopy(measured["samples"]["HolyCC"])
        identical = case("atax")
        unavailable = case("bicg")
        unavailable["policy_sequence"] = ["licm"]
        result = report.summarize([measured, identical, unavailable])
        self.assertEqual(
            result["aggregate"]["dqn_only_coverage"],
            {"measured_cases": 1, "identical_recipe_cases": 1, "unavailable_cases": 1},
        )
        self.assertIsNone(result["aggregate"]["dqn_only_time_speedup"]["O2"]["value"])
        self.assertAlmostEqual(
            result["cases"][1]["dqn_only_time_speedup"]["O2"]["value"], 2
        )


class ValidationTests(unittest.TestCase):
    def test_missing_empty_or_misaligned_sample_counts_are_rejected(self):
        mutations = [
            lambda samples: samples["O2"].pop(),
            lambda samples: samples["HolyCC"].clear(),
            lambda samples: samples.pop("O0"),
            lambda samples: samples.update({"DQN-only": []}),
            lambda samples: samples.update({"DQN-only": samples["HolyCC"][:-1]}),
            lambda samples: samples.update({"unexpected": samples["HolyCC"]}),
        ]
        for number, mutate in enumerate(mutations):
            with self.subTest(mutation=number):
                data = case()
                mutate(data["samples"])
                with self.assertRaises(ValueError):
                    report.summarize([data])
        with self.assertRaises(ValueError):
            report.summarize([])

    def test_invalid_measurements_are_rejected(self):
        invalid = [
            ("time", 0),
            ("time", -1),
            ("time", float("nan")),
            ("energy", -1),
            ("energy", float("inf")),
            ("wall", 0),
            ("wall", float("nan")),
            ("time", True),
        ]
        for field, value in invalid:
            with self.subTest(field=field, value=value):
                data = case()
                data["samples"]["HolyCC"][0][field] = value
                with self.assertRaisesRegex(ValueError, field):
                    report.summarize([data])

    def test_duplicate_cases_and_invalid_seeds_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate case"):
            report.summarize([case(), case()])
        for seed in (-1, True, 1.5):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "seed"):
                report.summarize([case()], seed=seed)  # type: ignore[arg-type]


class ExportTests(unittest.TestCase):
    def test_csv_and_markdown_include_all_five_variants_and_failed_cases(self):
        data = document([case(), case("atax", passed=False)])
        before = copy.deepcopy(data)
        with tempfile.TemporaryDirectory(prefix="holycc-report-test-") as directory:
            out = Path(directory) / "report.json"
            sentinel = Path(directory) / "existing-artifact"
            sentinel.write_text("leave this alone")
            report.write_report(out, data)
            self.assertEqual(json.loads(out.read_text()), data)
            self.assertEqual(sentinel.read_text(), "leave this alone")
            with out.with_suffix(".csv").open(newline="") as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                self.assertEqual(
                    reader.fieldnames,
                    [
                        "program",
                        "dataset",
                        "variant",
                        "round",
                        "time_seconds",
                        "energy_proxy_cpu_seconds",
                        "process_wall_seconds",
                    ],
                )
            self.assertEqual(len(rows), 2 * 5 * 5)
            for name in ("2mm", "atax"):
                for round_index in range(1, 6):
                    matched = [
                        row
                        for row in rows
                        if row["program"] == name and row["round"] == str(round_index)
                    ]
                    self.assertEqual(
                        [row["variant"] for row in matched], list(VARIANTS)
                    )
            first = rows[0]
            self.assertEqual(
                float(first["time_seconds"]),
                data["cases"][0]["samples"]["O0"][0]["time"],
            )
            self.assertEqual(float(first["energy_proxy_cpu_seconds"]), 4)
            self.assertEqual(float(first["process_wall_seconds"]), 8.1)
            markdown = out.with_suffix(".md").read_text()
            self.assertEqual(
                markdown.count("| Program | Dataset | O0 | O1 | O2 | O3 | HolyCC |"), 2
            )
            self.assertIn("| atax | MINI | FAIL |", markdown)
            self.assertIn("not joules", markdown)
        self.assertEqual(data, before)

    def test_invalid_report_is_rejected_before_publishing_any_sidecar(self):
        data = document([case()])
        data["summary"]["cases"][0]["program"] = "wrong-kernel"
        with tempfile.TemporaryDirectory(
            prefix="holycc-invalid-report-test-"
        ) as directory:
            out = Path(directory) / "report.json"
            with self.assertRaisesRegex(ValueError, "summary cases"):
                report.write_report(out, data)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
