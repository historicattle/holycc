"""No-EXTRALARGE experiments, balanced profiling, and finite-action DQN fitting."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import rlmoe as rl
from test_rlmoe import FakeBackend, programs


class SeedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_extralarge_is_excluded_and_state_shape_is_consistent(self):
        self.assertEqual(rl.DATASETS, ("MINI", "SMALL", "MEDIUM", "LARGE"))
        self.assertEqual(rl.training_args().datasets, list(rl.DATASETS))
        self.assertEqual(rl.evaluation_args().datasets, ["SMALL", "MEDIUM", "LARGE"])
        self.assertEqual(rl.Settings().datasets, rl.DATASETS)
        self.assertEqual(rl.OBSERVATION_DIM, 316)
        self.assertEqual(rl.training_args().seed_level, 2)
        self.assertEqual(rl.training_args(seed_level=0).seed_level, 0)

    def test_four_size_grid_does_not_create_one_size_only_worker(self):
        shards = [rl.grid_shard(27, 4, rank, 4) for rank in range(4)]
        self.assertEqual([len(shard) for shard in shards], [27] * 4)
        self.assertEqual(sorted(i for shard in shards for i in shard), list(range(108)))
        for shard in shards:
            counts = [sum(i % 4 == size for i in shard) for size in range(4)]
            self.assertTrue(all(6 <= count <= 7 for count in counts), counts)

    def test_normalization_uses_experiment_seed_and_o3_only(self):
        backend = FakeBackend(self.root)
        backend.seed_level = 0
        rl.normalization(backend, programs(self.root), ("MINI", "SMALL"))
        self.assertEqual({call[2] for call in backend.initial_calls}, {0, 3})
        self.assertEqual(len(backend.initial_calls), 4)

    def test_replay_optimizer_obeys_budget_and_synchronizes_target(self):
        model = mock.Mock()
        with contextlib.redirect_stderr(io.StringIO()):
            rl.fit_replay(model, updates=520, batch_size=64)
        self.assertEqual(
            model.train.call_args_list,
            [
                mock.call(gradient_steps=250, batch_size=64),
                mock.call(gradient_steps=250, batch_size=64),
                mock.call(gradient_steps=20, batch_size=64),
            ],
        )
        self.assertEqual(model.q_net_target.load_state_dict.call_count, 3)
        model.learn.assert_not_called()

    def test_real_contextual_dqn_fits_grid_without_online_reprofiling(self):
        backend = FakeBackend(self.root)
        args = rl.training_args(
            self.root / "model",
            datasets=["MINI"],
            timesteps=500,
            device="cpu",
            worker_cores=(rl.CORE,),
            compile_jobs=1,
        )
        with (
            mock.patch.object(rl, "Backend", return_value=backend),
            mock.patch.object(
                rl,
                "discover_programs",
                return_value=programs(self.root, ("2mm", "atax")),
            ),
            mock.patch.object(rl, "corpus_fingerprint", return_value="corpus"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            rl.train(args)
        self.assertEqual(len(backend.measure_calls), 2 * 17)
        self.assertEqual(len(backend.transform_calls), 2 * 16)
        manifest = json.loads((args.out / "manifest.json").read_text())
        self.assertEqual(manifest["training_mode"], "offline-contextual")
        self.assertEqual(manifest["online_transitions"], 0)
        self.assertEqual(manifest["learning_updates"], 500)
        self.assertEqual(manifest["budget_unit"], "gradient_updates")
        self.assertEqual(manifest["prefill_transitions"], 34)
        self.assertEqual(manifest["settings"]["seed_level"], 2)
        model = rl.dqn_class().load(args.out / "model.zip", device="cpu")
        self.assertEqual(model._n_updates, 500)
        self.assertEqual(model.observation_space.shape, (316,))

    def test_one_step_online_training_remains_available(self):
        backend = FakeBackend(self.root)
        model = mock.Mock(num_timesteps=1, _n_updates=1)
        model.save.side_effect = lambda path: Path(path).write_bytes(b"model")
        args = rl.training_args(
            self.root / "online",
            datasets=["MINI"],
            timesteps=1,
            device="cpu",
            worker_cores=(rl.CORE,),
            offline_one_step=False,
        )
        with (
            mock.patch.object(rl, "Backend", return_value=backend),
            mock.patch.object(
                rl, "discover_programs", return_value=programs(self.root)
            ),
            mock.patch.object(rl, "corpus_fingerprint", return_value="corpus"),
            mock.patch.object(
                rl, "dqn_class", return_value=mock.Mock(return_value=model)
            ),
            mock.patch.object(rl, "fit_replay") as fit,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            rl.train(args)
        fit.assert_not_called()
        model.learn.assert_called_once_with(total_timesteps=1)


@unittest.skipUnless(
    os.environ.get("HOLYCC_INTEGRATION") == "1", "native O0-seed LLVM experiment"
)
class NativeO0Seed(unittest.TestCase):
    def test_optimizable_o0_seed_preserves_real_o0_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = rl.Backend(Path(directory), seed_level=0)
            program = rl.discover_programs()["2mm"]
            baseline = backend.initial_ir(program, "MINI", level=0)
            seed = backend.initial_ir(program, "MINI")

            def attrs(path):
                return "\n".join(
                    line
                    for line in path.read_text().splitlines()
                    if line.startswith("attributes #")
                )

            self.assertRegex(attrs(baseline), r"\boptnone\b")
            self.assertRegex(attrs(baseline), r"\bnoinline\b")
            self.assertNotRegex(attrs(seed), r"\b(?:optnone|noinline)\b")
            np.testing.assert_array_equal(
                rl.path_features(seed), rl.path_features(baseline)
            )
            o2 = backend.initial_ir(program, "MINI", level=2)
            self.assertGreater(
                rl.path_features(seed)[rl.OPCODE_INDEX["alloca"]],
                rl.path_features(o2)[rl.OPCODE_INDEX["alloca"]],
            )
            transformed = backend.transform(seed, rl.RECIPES[0])
            self.assertFalse(
                np.array_equal(rl.path_features(seed), rl.path_features(transformed))
            )
            self.assertTrue(backend.check(program, "MINI", (0,))["passed"])

    def test_cuda_contextual_replay_fitting_with_four_actors(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            corpus = {"2mm": rl.discover_programs()["2mm"]}
            args = rl.training_args(
                out, datasets=["MINI"], runs=1, warmups=0, timesteps=250
            )
            with (
                mock.patch.object(rl, "discover_programs", return_value=corpus),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rl.train(args)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["training_mode"], "offline-contextual")
            self.assertEqual(manifest["learning_updates"], 250)
            self.assertEqual(manifest["online_transitions"], 0)
            self.assertEqual(manifest["prefill_transitions"], 17)
            self.assertEqual(manifest["replay_padding"], 3)
            model = rl.dqn_class().load(out / "model.zip", device="cpu")
            self.assertEqual(model._n_updates, 250)
            self.assertEqual(model.observation_space.shape, (316,))

    def test_o0_contextual_training_checkpoint_and_evaluation_use_same_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            corpus = {"2mm": rl.discover_programs()["2mm"]}
            args = rl.training_args(
                out,
                datasets=["MINI"],
                seed_level=0,
                runs=1,
                warmups=0,
                timesteps=200,
                device="cpu",
                worker_cores=(rl.CORE,),
            )
            with (
                mock.patch.object(rl, "discover_programs", return_value=corpus),
                contextlib.redirect_stderr(io.StringIO()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rl.train(args)
                rl.evaluate(
                    rl.evaluation_args(
                        out, datasets=("MINI",), split="train", repeats=1, warmups=0
                    )
                )
            manifest = json.loads((out / "manifest.json").read_text())
            report = json.loads((out / "evaluation.json").read_text())
            self.assertEqual(manifest["settings"]["seed_level"], 0)
            self.assertEqual(manifest["online_transitions"], 0)
            self.assertEqual(manifest["learning_updates"], 200)
            self.assertEqual(report["method"]["seed_level"], 0)
            self.assertTrue(report["cases"][0]["correctness"]["passed"])


if __name__ == "__main__":
    unittest.main()
