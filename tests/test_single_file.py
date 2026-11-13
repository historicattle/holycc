"""Additional regressions for the single-file, no-cache restoration."""

import contextlib
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import rlmoe as rl
from test_rlmoe import FakeBackend, programs


class RestoredFeatures(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_all_application_code_is_in_one_module(self):
        self.assertEqual(
            sorted(p.name for p in (rl.ROOT / "src").glob("*.py")), ["rlmoe.py"]
        )

    def test_corpus_has_30_unique_kernels_and_no_orig_copy(self):
        paths = rl.corpus()
        self.assertEqual(len(paths), 30)
        self.assertEqual(len({p.stem for p in paths}), 30)
        self.assertTrue(all(p.is_relative_to(rl.ROOT / "test") for p in paths))
        self.assertNotIn("Nussinov.orig", {p.stem for p in paths})

    def test_cli_keeps_only_four_commands(self):
        for name in ("corpus", "actions", "train", "eval"):
            self.assertEqual(rl.parser().parse_args([name]).command, name)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rl.parser().parse_args(["train", "--cache", "unused"])

    def test_versioned_run_retains_all_sizes_in_training_and_only_requested_eval_sizes(
        self,
    ):
        out = self.root / "v2"
        train = rl.training_args(out, max_steps=3)
        evaluate = rl.evaluation_args(out, datasets=("SMALL", "MEDIUM", "LARGE"))
        self.assertEqual(train.datasets, list(rl.DATASETS))
        self.assertEqual(train.max_steps, 3)
        self.assertEqual(evaluate.datasets, ["SMALL", "MEDIUM", "LARGE"])
        self.assertEqual(evaluate.model.parent, out)
        self.assertEqual(evaluate.out.parent, out)
        self.assertEqual(evaluate.split, "heldout")
        self.assertFalse(hasattr(train, "cache"))

    def test_objective_separates_runtime_size_and_cpu_budget(self):
        baseline = dict(time=2.0, size=100, energy=4.0)
        current = dict(time=1.0, size=200, energy=8.0)
        self.assertAlmostEqual(
            rl.objective(current, baseline, rl.Settings()), -np.log(2)
        )
        self.assertAlmostEqual(
            rl.objective(current, baseline, rl.Settings(size_weight=1)), 0
        )
        self.assertAlmostEqual(
            rl.objective(current, baseline, rl.Settings(energy_weight=1)), 1 - np.log(2)
        )
        below = dict(current, energy=1.0)
        self.assertAlmostEqual(
            rl.objective(below, baseline, rl.Settings(energy_weight=1)), -np.log(2)
        )

    def test_first_action_grid_covers_all_training_sizes_without_holdout_leakage(self):
        backend = FakeBackend(self.root)
        all_programs = programs(self.root, ("2mm", "atax", *rl.HOLDOUT))
        model = mock.Mock()
        model.num_timesteps, model._n_updates = 1, 0
        model.save.side_effect = lambda path: Path(path).write_bytes(
            b"fake DQN checkpoint"
        )
        dqn = mock.Mock(return_value=model)
        args = rl.training_args(
            self.root / "v2",
            max_steps=3,
            timesteps=1,
            device="cpu",
            worker_cores=(rl.CORE,),
            compile_jobs=1,
        )
        with (
            mock.patch.object(rl, "Backend", return_value=backend),
            mock.patch.object(rl, "discover_programs", return_value=all_programs),
            mock.patch.object(rl, "dqn_class", return_value=dqn),
            mock.patch.object(rl, "corpus_fingerprint", return_value="corpus"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            rl.train(args)
        self.assertEqual(model.replay_buffer.add.call_count, 2 * len(rl.DATASETS) * 17)
        self.assertEqual(dqn.call_args.kwargs["gamma"], 1.0)
        env = dqn.call_args.args[1]
        self.assertEqual(set(env.programs), {"2mm", "atax"})
        self.assertEqual(
            set(env.cases), {(n, d) for n in env.programs for d in rl.DATASETS}
        )
        nonterminal = [
            call
            for call in model.replay_buffer.add.call_args_list
            if not call.args[4][0]
        ]
        self.assertEqual(len(nonterminal), 2 * len(rl.DATASETS) * 16)
        model.learn.assert_called_once_with(total_timesteps=1)
        manifest = json.loads((args.out / "manifest.json").read_text())
        self.assertEqual(manifest["prefill_transitions"], 2 * len(rl.DATASETS) * 17)
        self.assertEqual(manifest["settings"]["max_steps"], 3)
        self.assertEqual(manifest["heldout_programs"], sorted(rl.HOLDOUT))

    def test_actual_dqn_updates_from_nonterminal_and_terminal_replay(self):
        import torch

        env = rl.RLMOEEnv(
            FakeBackend(self.root),
            programs(self.root),
            rl.Settings(datasets=("MINI",), max_steps=3),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        DQN = rl.dqn_class()
        model = DQN(
            "MlpPolicy",
            env,
            buffer_size=32,
            batch_size=8,
            learning_starts=0,
            gamma=1.0,
            policy_kwargs={"net_arch": [16]},
            seed=7,
            device="cpu",
        )
        model._setup_learn(total_timesteps=1)
        obs, _ = env.reset()
        for action in (1, 2, 0):
            nxt, reward, done, _, info = env.step(action)
            model.replay_buffer.add(
                obs[None],
                nxt[None],
                np.array([action]),
                np.array([reward]),
                np.array([done]),
                [info],
            )
            obs = nxt
        np.testing.assert_array_equal(model.replay_buffer.dones[:3, 0], [0, 0, 1])
        self.assertFalse(
            np.array_equal(
                model.replay_buffer.observations[0],
                model.replay_buffer.next_observations[0],
            )
        )
        before = [p.detach().clone() for p in model.q_net.parameters()]
        model.train(gradient_steps=10, batch_size=8)
        self.assertTrue(
            any(not torch.equal(a, b) for a, b in zip(before, model.q_net.parameters()))
        )

    def test_multi_step_policy_executes_prior_actions_and_preserves_order(self):
        backend = FakeBackend(self.root)
        env = rl.RLMOEEnv(
            backend,
            programs(self.root),
            rl.Settings(datasets=("MINI",), max_steps=3),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        with mock.patch.object(rl, "q_ranking", side_effect=[[2], [1], [3]]):
            sequence = rl.policy_rollout(mock.Mock(), env, "2mm", "MINI")
        self.assertEqual(sequence, (1, 0, 2))
        self.assertEqual(
            [call[1] for call in backend.transform_calls],
            [rl.RECIPES[1], rl.RECIPES[0]],
        )
        self.assertEqual(len(backend.measure_calls), 3)

    def test_multi_step_policy_stops_without_an_extra_transform(self):
        backend = FakeBackend(self.root)
        env = rl.RLMOEEnv(
            backend,
            programs(self.root),
            rl.Settings(datasets=("MINI",), max_steps=3),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        with mock.patch.object(rl, "q_ranking", side_effect=[[2], [0]]):
            self.assertEqual(rl.policy_rollout(mock.Mock(), env, "2mm", "MINI"), (1,))
        self.assertEqual(len(backend.transform_calls), 1)

    def test_autotuning_includes_policy_stop_and_llvm_o3_with_a_fixed_budget(self):
        backend = FakeBackend(self.root)
        env = rl.RLMOEEnv(
            backend,
            programs(self.root),
            rl.Settings(datasets=("MINI",)),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        paths = {
            seq: self.root / f"binary-{i}" for i, seq in enumerate(((4,), (), (0,)))
        }
        for path in paths.values():
            path.write_bytes(b"binary")

        def samples(_, binaries, *args):
            return {
                seq: [dict(time=1.0 if seq == (4,) else 2.0, energy=1.0, wall=3.0)] * 3
                for seq in binaries
            }

        with (
            mock.patch.object(rl, "q_ranking", return_value=list(range(17))),
            mock.patch.object(
                rl, "sequence_binary", side_effect=lambda b, p, d, s: paths[s]
            ) as build,
            mock.patch.object(rl, "interleaved", side_effect=samples),
        ):
            selected, details = rl.tune(
                mock.Mock(),
                env,
                env.programs["2mm"],
                "MINI",
                (4,),
                rl.evaluation_args(search_budget=3),
                random.Random(7),
            )
        self.assertEqual([c.args[3] for c in build.call_args_list], [(4,), (), (0,)])
        self.assertEqual(selected, (4,))
        self.assertEqual(details["candidate_count"], 3)

    def test_autotuning_does_not_hide_a_rejected_dqn_policy(self):
        backend = FakeBackend(self.root)
        env = rl.RLMOEEnv(
            backend,
            programs(self.root),
            rl.Settings(datasets=("MINI",)),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        with (
            mock.patch.object(rl, "q_ranking", return_value=list(range(17))),
            mock.patch.object(
                rl, "sequence_binary", side_effect=rl.BuildError("rejected")
            ),
            self.assertRaisesRegex(rl.BuildError, "refusing to hide"),
        ):
            rl.tune(
                mock.Mock(),
                env,
                env.programs["2mm"],
                "MINI",
                (4,),
                rl.evaluation_args(search_budget=3),
                random.Random(7),
            )

    def test_resumed_round_order_matches_uninterrupted_final_rounds(self):
        binaries = {str(i): Path(str(i)) for i in range(5)}
        full, resumed = [], []

        def execute(calls):
            return lambda path: (
                calls.append(path) or dict(time=1.0, energy=1.0, wall=1.0)
            )

        backend = mock.Mock()
        backend.sample.side_effect = execute(full)
        rl.interleaved(backend, binaries, 4, 2, random.Random(7))
        previous = {key: [dict(time=1.0, energy=1.0, wall=1.0)] * 2 for key in binaries}
        backend.sample.side_effect = execute(resumed)
        rl.interleaved(backend, binaries, 4, 2, random.Random(7), previous=previous)
        self.assertEqual(full[-10:], resumed[-10:])


@unittest.skipUnless(os.environ.get("HOLYCC_INTEGRATION") == "1", "native LLVM tests")
class AllRecipes(unittest.TestCase):
    def test_every_recipe_runs_and_matches_o0_arrays_on_2mm_mini(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = rl.Backend(Path(directory))
            program = rl.discover_programs()["2mm"]
            for action in range(len(rl.RECIPES)):
                with self.subTest(action=rl.RECIPES[action].name):
                    result = backend.check(program, "MINI", (action,))
                    self.assertTrue(result["passed"], result)

    def test_llvm_ir_matches_pre_simplification_baselines_recipes_and_composition(self):
        import hashlib

        fixture = json.loads(
            (Path(__file__).parent / "fixtures/llvm23-2mm-mini-ir.json").read_text()
        )
        with tempfile.TemporaryDirectory() as directory:
            backend = rl.Backend(Path(directory))
            program = rl.discover_programs()["2mm"]
            outputs = {
                f"O{level}": backend.initial_ir(program, "MINI", level)
                for level in range(4)
            }
            initial = outputs["O2"]
            for recipe in rl.RECIPES:
                outputs[recipe.name] = backend.transform(initial, recipe)
            outputs["llvm-o3-pipeline+scalar-cleanup"] = backend.transform(
                backend.transform(initial, rl.RECIPES[0]), rl.RECIPES[14]
            )
            for name, path in outputs.items():
                normalized = "\n".join(
                    line
                    for line in path.read_text().splitlines()
                    if not line.startswith("; ModuleID =")
                )
                self.assertEqual(
                    hashlib.sha256(normalized.encode()).hexdigest(),
                    fixture["sha256"][name],
                    name,
                )

    def test_cuda_dqn_performs_real_updates_with_fused_adam(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = FakeBackend(root)
            args = rl.training_args(
                root / "cuda",
                datasets=["MINI"],
                max_steps=3,
                prefill=False,
                timesteps=132,
                device="cuda",
                worker_cores=(rl.CORE,),
                compile_jobs=1,
            )
            with (
                mock.patch.object(rl, "Backend", return_value=backend),
                mock.patch.object(rl, "discover_programs", return_value=programs(root)),
                mock.patch.object(rl, "corpus_fingerprint", return_value="corpus"),
            ):
                rl.train(args)
            model = rl.dqn_class().load(args.out / "model.zip", device="cuda")
            self.assertEqual(model.device.type, "cuda")
            self.assertGreater(model._n_updates, 0)
            self.assertTrue(model.policy.optimizer.defaults["fused"])
            cpu_model = rl.dqn_class().load(args.out / "model.zip", device="cpu")
            action, _ = cpu_model.predict(
                np.zeros(rl.OBSERVATION_DIM, dtype=np.float32), deterministic=True
            )
            self.assertTrue(0 <= int(action) <= len(rl.RECIPES))

    def test_actual_cpu_sequential_dqn_can_train_save_load_and_infer(self):
        # Real LLVM transitions, real DQN updates, real checkpoint round trip.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            programs = {"2mm": rl.discover_programs()["2mm"]}
            args = rl.training_args(
                root,
                datasets=["MINI"],
                max_steps=3,
                runs=1,
                warmups=0,
                timesteps=12,
                prefill=False,
                device="cpu",
                learning_starts=0,
            )
            with mock.patch.object(rl, "discover_programs", return_value=programs):
                rl.train(args)
            backend = rl.Backend(root / "load-work")
            model, manifest, settings, mean, std = rl.load_agent(
                root, backend, programs
            )
            self.assertEqual(settings.max_steps, 3)
            self.assertEqual(manifest["schema"], rl.SCHEMA)
            self.assertEqual(manifest["training_cores"], list(rl.TRAIN_CORES))
            self.assertEqual(
                len({w["pid"] for w in manifest["training_workers"]}),
                len(rl.TRAIN_CORES),
            )
            self.assertEqual(model._n_updates, args.timesteps)
            self.assertTrue(
                all(
                    not Path(f"/proc/{w['pid']}").exists()
                    for w in manifest["training_workers"]
                )
            )
            env = rl.RLMOEEnv(backend, programs, settings, mean, std)
            sequence = rl.policy_rollout(model, env, "2mm", "MINI")
            self.assertLessEqual(len(sequence), 3)
            self.assertTrue(backend.check(programs["2mm"], "MINI", sequence)["passed"])


if __name__ == "__main__":
    unittest.main()
