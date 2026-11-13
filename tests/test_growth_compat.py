"""O3 growth allowance and narrowly scoped saved-checkpoint compatibility."""

import copy
import itertools
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import rlmoe as rl


class GrowthBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.ir = self.root / "seed.ll"
        self.ir.write_text("x" * 100)
        self.backend = rl.Backend.__new__(rl.Backend)
        self.backend.work = self.root
        self.backend._counter = itertools.count()
        self.backend._inputs = {self.ir: ("kernel", "SMALL", False, 100)}
        self.backend.seed_level = 2

    def transform(self, recipe, size):
        def compile_ir(command):
            Path(command[-1]).write_text("x" * size)

        with mock.patch.object(self.backend, "_compile", side_effect=compile_ir):
            return self.backend.transform(self.ir, recipe)

    def test_standard_o3_can_expand_beyond_old_threefold_cap(self):
        output = self.transform(rl.RECIPES[0], 700)
        self.assertEqual(output.stat().st_size, 700)
        self.assertEqual(self.backend._inputs[output], self.backend._inputs[self.ir])

    def test_standard_o3_is_still_bounded(self):
        with self.assertRaisesRegex(rl.BuildError, "8x size limit"):
            self.transform(rl.RECIPES[0], 801)

    def test_custom_recipes_retain_threefold_cap(self):
        with self.assertRaisesRegex(rl.BuildError, "3x size limit"):
            self.transform(rl.RECIPES[2], 301)

    def test_o0_reference_size_bound_still_applies(self):
        self.backend.seed_level = 0
        self.backend._inputs[self.ir] = ("kernel", "SMALL", False, 500)
        self.assertEqual(self.transform(rl.RECIPES[0], 3900).stat().st_size, 3900)


class CheckpointCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.training_source = next(iter(rl.CHECKPOINT_SOURCE_COMPATIBILITY))
        self.current = dict(
            source="runtime-source",
            schema=rl.SCHEMA,
            tools={"clang": "same-tool", "opt": "same-tool"},
            native_flags=["same-flags"],
            core=4,
        )
        self.saved = self.current | {"source": self.training_source}
        self.model_path = self.root / "model.zip"
        self.model_path.write_bytes(b"original checkpoint bytes")
        self.manifest_path = self.root / "manifest.json"
        self.manifest = dict(
            schema=rl.SCHEMA,
            recipes=[asdict(r) for r in rl.RECIPES],
            backend=self.saved,
            corpus="same-corpus",
            settings=asdict(rl.Settings()),
            model_sha256=rl._file_digest(self.model_path),
            mean=[0.0] * rl.FEATURE_DIM,
            std=[1.0] * rl.FEATURE_DIM,
        )
        rl.json_dump(self.manifest_path, self.manifest)
        self.agent = SimpleNamespace(
            observation_space=SimpleNamespace(shape=(rl.OBSERVATION_DIM,)),
            action_space=SimpleNamespace(n=len(rl.RECIPES) + 1),
        )
        self.loader = mock.Mock()
        self.loader.load.return_value = self.agent
        self.backend = SimpleNamespace(fingerprint=self.current)

    def load(self, corpus="same-corpus"):
        with (
            mock.patch.object(rl, "corpus_fingerprint", return_value=corpus),
            mock.patch.object(rl, "dqn_class", return_value=self.loader),
        ):
            return rl.load_agent(self.model_path, self.backend, {})

    def test_only_reviewed_training_source_is_accepted(self):
        self.assertTrue(rl.checkpoint_backend_compatible(self.saved, self.current))
        self.assertFalse(
            rl.checkpoint_backend_compatible(
                self.saved | {"source": "unknown"}, self.current
            )
        )
        self.assertTrue(rl.checkpoint_backend_compatible(self.current, self.current))

    def test_compatibility_does_not_ignore_toolchain_core_or_native_flags(self):
        for change in (
            dict(core=6),
            dict(tools={"clang": "different"}),
            dict(native_flags=["different"]),
        ):
            with self.subTest(change=change):
                self.assertFalse(
                    rl.checkpoint_backend_compatible(self.saved, self.current | change)
                )

    def test_loading_preserves_model_and_original_training_manifest(self):
        before = {p: p.read_bytes() for p in (self.model_path, self.manifest_path)}
        _, returned, _, _, _ = self.load()
        self.assertEqual(returned["backend"]["source"], self.training_source)
        self.assertEqual(
            returned["checkpoint_compatibility"]["training_source"],
            self.training_source,
        )
        self.assertEqual(
            returned["checkpoint_compatibility"]["runtime_source"],
            self.current["source"],
        )
        self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_model_integrity_is_still_enforced(self):
        self.model_path.write_bytes(b"modified checkpoint")
        with self.assertRaisesRegex(ValueError, "model integrity mismatch"):
            self.load()
        self.loader.load.assert_not_called()

    def test_corpus_integrity_is_still_enforced(self):
        with self.assertRaisesRegex(ValueError, "corpus or implementation changed"):
            self.load(corpus="different-corpus")
        self.loader.load.assert_not_called()

    def test_model_dimensions_are_still_enforced(self):
        self.agent.observation_space.shape = (rl.OBSERVATION_DIM + 1,)
        with self.assertRaisesRegex(ValueError, "dimensions changed"):
            self.load()

    def test_unknown_source_is_rejected_without_loading_weights(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["backend"]["source"] = "unknown-source"
        rl.json_dump(self.manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "implementation changed"):
            self.load()
        self.loader.load.assert_not_called()


@unittest.skipUnless(
    os.environ.get("HOLYCC_INTEGRATION") == "1", "native 3mm/SMALL O3 regression"
)
class NativeO3Growth(unittest.TestCase):
    def test_real_o3_expansion_and_array_check_work_for_timing_and_dump_ir(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = rl.Backend(Path(directory))
            program = rl.discover_programs()["3mm"]
            for dump in (False, True):
                ir = backend.initial_ir(program, "SMALL", dump=dump)
                transformed = backend.transform(ir, rl.RECIPES[0])
                self.assertGreater(transformed.stat().st_size, 3 * ir.stat().st_size)
                self.assertLessEqual(transformed.stat().st_size, 8 * ir.stat().st_size)
            self.assertTrue(backend.check(program, "SMALL", (0,))["passed"])


if __name__ == "__main__":
    unittest.main()
