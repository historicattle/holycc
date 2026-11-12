"""Opt-in native LLVM smoke tests: HOLYCC_INTEGRATION=1, training 2mm/MINI only."""

import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import rlmoe as backend
import rlmoe


@unittest.skipUnless(
    os.environ.get("HOLYCC_INTEGRATION") == "1",
    "set HOLYCC_INTEGRATION=1 to run native LLVM tests",
)
class LLVMIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="holycc-llvm-test-")
        cls.addClassCleanup(temporary.cleanup)
        cls.cache = Path(temporary.name)
        allowed = os.sched_getaffinity(0)
        cls.backend = backend.Backend(
            cls.cache, core=4 if 4 in allowed else min(allowed), timeout=20
        )
        cls.program = backend.discover_programs(rlmoe.CORPUS)["2mm"]
        cls.dataset = "MINI"
        if cls.program.name in backend.HOLDOUT:
            raise AssertionError("integration must never compile a held-out kernel")

    def test_native_o0_through_o3_and_composed_recipe_are_correct(self):
        before = {
            path: backend._file_digest(path)
            for path in (self.program.source, self.program.utilities / "polybench.c")
        }
        indexes = tuple(
            next(i for i, recipe in enumerate(backend.RECIPES) if recipe.name == name)
            for name in ("llvm-o3-pipeline", "scalar-cleanup")
        )
        result = self.backend.check(self.program, self.dataset, indexes)
        self.assertTrue(result["passed"], result)
        self.assertEqual(set(result["variants"]), {"O0", "O1", "O2", "O3", "HolyCC"})
        for name, variant in result["variants"].items():
            with self.subTest(variant=name):
                self.assertTrue(variant["passed"], variant)
                self.assertGreater(variant["tokens"], 0)
        binaries = {
            f"O{level}": self.backend.build(self.program, self.dataset, level=level)
            for level in range(4)
        }
        binaries["HolyCC"] = rlmoe.sequence_binary(
            self.backend, self.program, self.dataset, indexes
        )
        for name, binary in binaries.items():
            with self.subTest(variant=name):
                self.assertTrue(binary.is_relative_to(self.cache))
                sample = self.backend.sample(binary)
                self.assertTrue(math.isfinite(sample["time"]))
                self.assertGreater(sample["time"], 0)
                self.assertTrue(math.isfinite(sample["energy"]))
                self.assertGreaterEqual(sample["energy"], 0)
        self.assertEqual(before, {path: backend._file_digest(path) for path in before})
        self.assertIn("-march=raptorlake", self.backend.fingerprint["native_flags"])
        self.assertIn("-fno-fast-math", self.backend.fingerprint["native_flags"])

    def test_invalid_llvm_pipeline_is_an_explicit_build_failure(self):
        ir = self.backend.initial_ir(self.program, self.dataset)
        with self.assertRaisesRegex(
            backend.BuildError,
            "exit .*unknown pass|exit .*unknown.*pipeline|unknown pass",
        ):
            self.backend.transform(
                ir, backend.Recipe("invalid-test-recipe", "holycc-no-such-pass")
            )

    def test_timing_only_ir_cannot_be_reused_for_correctness_dump(self):
        ir = self.backend.initial_ir(self.program, self.dataset, dump=False)
        with self.assertRaisesRegex(backend.BuildError, "matching.*dump setting"):
            self.backend.build(self.program, self.dataset, ir=ir, dump=True)

    def test_real_subprocess_timeout_is_an_explicit_failure(self):
        with mock.patch.object(self.backend, "timeout", 0.05):
            with self.assertRaisesRegex(backend.MeasurementError, "timeout after"):
                self.backend._run(
                    [sys.executable, "-c", "import time; time.sleep(2)"],
                    backend.MeasurementError,
                )


if __name__ == "__main__":
    unittest.main()
