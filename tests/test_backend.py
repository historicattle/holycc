"""Backend parsing and error handling without requiring LLVM or RAPL."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

import rlmoe as backend


def dump(data="1 2.00", name="A"):
    return f"==BEGIN DUMP_ARRAYS==\nbegin dump: {name}\n{data}\nend dump: {name}\n==END DUMP_ARRAYS==\n"


def bare_backend() -> Any:
    instance = backend.Backend.__new__(backend.Backend)
    instance._env = dict(os.environ)
    instance.timeout = 2.0
    return instance


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.backend: Any = bare_backend()

    def sample(self, stdout="0.125\n", stderr="HOLYCC_CPU_SECONDS=0.100000000\n"):
        result = subprocess.CompletedProcess(["test-kernel"], 0, stdout, stderr)
        with mock.patch.object(self.backend, "_execute", return_value=(result, 0.25)):
            return self.backend._sample(Path("test-kernel"))

    def test_cpu_seconds_marker_is_the_energy_proxy_without_rapl(self):
        original_read = Path.read_text

        def no_rapl(path, *args, **kwargs):
            if (
                "powercap" in str(path)
                or "energy_uj" in str(path)
                or "intel-rapl" in str(path)
            ):
                raise PermissionError("RAPL unavailable in this test")
            if str(path) == "/proc/cpuinfo":
                return "vendor_id : GenuineIntel\nmodel name : test CPU\n"
            return original_read(path, *args, **kwargs)

        with (
            tempfile.TemporaryDirectory(prefix="holycc-no-rapl-test-") as directory,
            mock.patch.object(backend.os, "sched_getaffinity", return_value={0}),
            mock.patch.object(Path, "read_text", autospec=True, side_effect=no_rapl),
            mock.patch.object(backend, "_file_digest", return_value="test tool hash"),
            mock.patch.object(
                backend.Backend,
                "_run",
                return_value=subprocess.CompletedProcess(
                    [], 0, "test tool version", ""
                ),
            ),
        ):
            instance = backend.Backend(Path(directory), core=0)
        self.assertIn("CPU seconds", instance.fingerprint["energy_unit"])
        self.assertIn("not joules", instance.fingerprint["energy_unit"])
        self.backend = instance
        sample = self.sample()
        self.assertEqual(sample, {"time": 0.125, "energy": 0.1, "wall": 0.25})

    def test_zero_cpu_proxy_is_valid_but_zero_kernel_time_is_not(self):
        self.assertEqual(self.sample(stderr="HOLYCC_CPU_SECONDS=0\n")["energy"], 0)
        with self.assertRaises(backend.MeasurementError):
            self.sample(stdout="0\n")

    def test_missing_duplicate_malformed_or_nonfinite_markers_are_rejected(self):
        invalid = [
            ("", "HOLYCC_CPU_SECONDS=0.1\n"),
            ("0.1 0.2\n", "HOLYCC_CPU_SECONDS=0.1\n"),
            ("nan\n", "HOLYCC_CPU_SECONDS=0.1\n"),
            ("inf\n", "HOLYCC_CPU_SECONDS=0.1\n"),
            ("-1\n", "HOLYCC_CPU_SECONDS=0.1\n"),
            ("text\n", "HOLYCC_CPU_SECONDS=0.1\n"),
            ("0.1\n", ""),
            ("0.1\n", "HOLYCC_ENERGY_JOULES=1\n"),
            ("0.1\n", "HOLYCC_CPU_SECONDS=0.1\nHOLYCC_CPU_SECONDS=0.2\n"),
            ("0.1\n", "HOLYCC_CPU_SECONDS=nan\n"),
            ("0.1\n", "HOLYCC_CPU_SECONDS=inf\n"),
            ("0.1\n", "HOLYCC_CPU_SECONDS=-1\n"),
            ("0.1\n", "HOLYCC_CPU_SECONDS=text\n"),
        ]
        for stdout, stderr in invalid:
            with (
                self.subTest(stdout=stdout, stderr=stderr),
                self.assertRaises(backend.MeasurementError),
            ):
                self.sample(stdout, stderr)

    def test_measure_rejects_invalid_counts_before_accessing_binary(self):
        for runs, warmups in (
            (0, 0),
            (-1, 1),
            (True, 0),
            (1.5, 0),
            (1, -1),
            (1, True),
            (1, 0.5),
        ):
            with (
                self.subTest(runs=runs, warmups=warmups),
                self.assertRaises(ValueError),
            ):
                self.backend.measure(
                    Path("not-a-real-binary"), runs=runs, warmups=warmups
                )

    def test_generated_harness_uses_kernel_cpu_marker_not_rapl_or_perf(self):
        source = """static
double rtclock()
{
  return 0;
}
void polybench_timer_start()
{
}
void polybench_timer_stop()
{
}
void polybench_timer_print()
{
}
"""
        patched = backend._patched_harness(source)
        self.assertIn("CLOCK_MONOTONIC_RAW", patched)
        self.assertIn("getrusage(RUSAGE_SELF", patched)
        self.assertIn("HOLYCC_CPU_SECONDS=%.9f\\n", patched)
        self.assertNotIn("energy_uj", patched)
        self.assertNotIn("perf stat", patched)
        with self.assertRaisesRegex(
            backend.BuildError, "unsupported PolyBench harness"
        ):
            backend._patched_harness("unsupported harness")


class DumpTests(unittest.TestCase):
    def test_named_arrays_preserve_tokens_and_order_around_cpu_marker(self):
        stderr = (
            "HOLYCC_CPU_SECONDS=0.001\n==BEGIN DUMP_ARRAYS==\n"
            "begin dump: A\n+7 1.25 -2e-3\nend dump: A\n"
            "begin dump: B\n9007199254740993\nend dump: B\n==END DUMP_ARRAYS==\n"
        )
        self.assertEqual(
            backend._parse_dump(stderr),
            {"A": ["+7", "1.25", "-2e-3"], "B": ["9007199254740993"]},
        )

    def test_nonfinite_dump_tokens_are_rejected_not_treated_as_numeric_arrays(self):
        for token in ("nan", "NaN", "inf", "-inf", "1e999"):
            with self.subTest(token=token), self.assertRaises(backend.MeasurementError):
                backend._parse_dump(dump(token))

    def test_malformed_dumps_are_rejected(self):
        invalid = [
            "",
            "HOLYCC_CPU_SECONDS=0.1\n",
            dump() + dump(),
            dump().replace("==END DUMP_ARRAYS==", ""),
            dump().replace("end dump: A", "end dump: B"),
            dump().replace("1 2.00", ""),
            dump("1 text"),
            dump().replace("begin dump: A", "stray\nbegin dump: A"),
            dump().replace("==END DUMP_ARRAYS==", "stray\n==END DUMP_ARRAYS=="),
            "==BEGIN DUMP_ARRAYS==\n==END DUMP_ARRAYS==\n",
            dump().replace(
                "==END DUMP_ARRAYS==",
                "begin dump: A\n3\nend dump: A\n==END DUMP_ARRAYS==",
            ),
            dump().replace("end dump: A", ""),
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(backend.MeasurementError):
                backend._parse_dump(text)

    def test_integer_comparison_is_exact_even_above_float_precision(self):
        self.assertIsNone(backend._compare_dump({"A": ["+0007"]}, {"A": ["7"]}))
        for left, right in (
            ("9007199254740992", "9007199254740993"),
            ("1000000", "1000001"),
            ("1", "1.0"),
        ):
            with self.subTest(left=left, right=right):
                self.assertIsNotNone(
                    backend._compare_dump({"A": [left]}, {"A": [right]})
                )

    def test_float_comparison_uses_absolute_and_relative_tolerances(self):
        for left, right in (
            ("100.00", "100.005"),
            ("1000000.0", "1000009.0"),
            ("0.0", "0.009"),
        ):
            with self.subTest(left=left, right=right):
                self.assertIsNone(backend._compare_dump({"A": [left]}, {"A": [right]}))
        for left, right in (
            ("100.00", "100.02"),
            ("1000000.0", "1000011.0"),
            ("nan", "nan"),
            ("inf", "inf"),
        ):
            with self.subTest(left=left, right=right):
                self.assertIsNotNone(
                    backend._compare_dump({"A": [left]}, {"A": [right]})
                )

    def test_array_order_and_token_counts_must_match(self):
        self.assertIn(
            "names/order",
            backend._compare_dump({"A": ["1"], "B": ["2"]}, {"B": ["2"], "A": ["1"]})
            or "",
        )
        self.assertIn(
            "token counts", backend._compare_dump({"A": ["1"]}, {"A": ["1", "2"]}) or ""
        )

    def test_correctness_keeps_failed_variants_instead_of_falling_back(self):
        with tempfile.TemporaryDirectory(prefix="holycc-check-test-") as directory:
            instance = bare_backend()
            instance.cache = Path(directory)
            instance.stats = {"correctness_hits": 0}
            instance._context = mock.Mock(
                return_value={"program": "2mm", "dataset": "MINI"}
            )
            instance._key = mock.Mock(return_value="test-correctness")
            instance.build = mock.Mock(return_value=Path(directory) / "fake-binary")
            instance.initial_ir = mock.Mock(return_value=Path(directory) / "initial.ll")
            instance.transform = mock.Mock(
                return_value=Path(directory) / "transformed.ll"
            )
            outputs = [dump("1 2.0")] * 3 + [dump("9 2.0"), dump("1 8.0")]
            instance._execute = mock.Mock(
                side_effect=[
                    (subprocess.CompletedProcess([], 0, "0.1\n", output), 0.2)
                    for output in outputs
                ]
            )
            result = instance.check(
                backend.Program("2mm", Path(directory) / "2mm.c", Path(directory)),
                "MINI",
                (0, len(backend.RECIPES) - 1),
            )
            self.assertFalse(result["passed"])
            self.assertEqual(
                set(result["variants"]), {"O0", "O1", "O2", "O3", "HolyCC"}
            )
            self.assertTrue(result["variants"]["O2"]["passed"])
            self.assertFalse(result["variants"]["O3"]["passed"])
            self.assertFalse(result["variants"]["HolyCC"]["passed"])
            self.assertIn("A[1]", result["variants"]["HolyCC"]["reason"])
            self.assertEqual(
                [call.args[1] for call in instance.transform.call_args_list],
                [backend.RECIPES[0], backend.RECIPES[-1]],
            )
            self.assertEqual(instance._execute.call_count, 5)

    def test_correctness_recipe_indexes_are_zero_based_and_validated_early(self):
        instance = bare_backend()
        for sequence in ((-1,), (len(backend.RECIPES),), (True,), (1.5,)):
            with (
                self.subTest(sequence=sequence),
                self.assertRaisesRegex(ValueError, "zero-based"),
            ):
                instance.check(None, "MINI", sequence)


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.backend = bare_backend()

    def test_success_keeps_stdout_and_stderr_separate_for_parsing(self):
        result = self.backend._run(
            [
                sys.executable,
                "-c",
                "import sys; print('0.125'); print('HOLYCC_CPU_SECONDS=0', file=sys.stderr)",
            ],
            backend.MeasurementError,
        )
        self.assertEqual(result.stdout, "0.125\n")
        self.assertEqual(result.stderr, "HOLYCC_CPU_SECONDS=0\n")

    def test_nonzero_exit_with_plausible_timing_still_fails_and_keeps_diagnostic(self):
        for error in (backend.BuildError, backend.MeasurementError):
            with self.subTest(error=error), self.assertRaises(error) as caught:
                self.backend._run(
                    [
                        sys.executable,
                        "-c",
                        "import sys; print('0.125'); print('kernel exploded', file=sys.stderr); sys.exit(7)",
                    ],
                    error,
                )
            self.assertIn("exit 7", str(caught.exception))
            self.assertIn("kernel exploded", str(caught.exception))

    def test_missing_executable_is_wrapped_in_requested_error(self):
        with tempfile.TemporaryDirectory(prefix="holycc-process-test-") as directory:
            with self.assertRaisesRegex(backend.BuildError, "cannot execute"):
                self.backend._run(
                    [str(Path(directory) / "missing-executable")], backend.BuildError
                )

    def test_default_timeout_is_one_hour_in_every_entry_point(self):
        import inspect

        self.assertEqual(backend.PROCESS_TIMEOUT, 3600)
        self.assertEqual(backend.training_args().timeout, 3600)
        self.assertEqual(backend.evaluation_args().timeout, 3600)
        self.assertEqual(
            inspect.signature(backend.Backend).parameters["timeout"].default, 3600
        )
        self.backend.timeout = backend.PROCESS_TIMEOUT
        process = mock.Mock(returncode=0)
        process.communicate.return_value = ("0.125\n", "")
        with mock.patch.object(backend.subprocess, "Popen", return_value=process):
            self.backend._run(["test-kernel"], backend.MeasurementError)
        process.communicate.assert_called_once_with(timeout=3600)

    def test_timeout_terminates_process_and_reports_requested_error(self):
        self.backend.timeout = 0.05
        with self.assertRaisesRegex(backend.MeasurementError, "timeout after 0.05s"):
            self.backend._run(
                [sys.executable, "-c", "import time; time.sleep(2)"],
                backend.MeasurementError,
            )

    def test_execute_failure_does_not_become_a_parsed_sample(self):
        self.backend.core = 0
        self.backend.stats = {"benchmark_seconds": 0.0}
        with mock.patch.object(
            self.backend, "_run", side_effect=backend.MeasurementError("exit 7: failed")
        ) as run:
            with self.assertRaisesRegex(backend.MeasurementError, "exit 7"):
                self.backend._sample(Path("fake-binary"))
            self.assertIs(run.call_args.args[1], backend.MeasurementError)
        self.assertGreaterEqual(self.backend.stats["benchmark_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
