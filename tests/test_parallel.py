"""Parallel compilation/measurement, replay packing, and learner-budget proofs."""

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

import rlmoe as rl
from test_rlmoe import FakeBackend, programs


class ParallelTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def env(self, rank=0, workers=1, datasets=("MINI", "SMALL")):
        directory = self.root / f"worker-{rank}"
        directory.mkdir()
        backend = FakeBackend(directory)
        backend.core = rl.TRAIN_CORES[rank]
        env = rl.RLMOEEnv(
            backend,
            programs(directory, ("2mm", "atax")),
            rl.Settings(datasets=datasets, max_steps=3),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        env.worker_rank, env.worker_count = rank, workers
        return env

    def test_benchmark_workers_use_different_physical_cores_not_smt_siblings(self):
        physical = [
            Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id")
            .read_text()
            .strip()
            for cpu in rl.TRAIN_CORES
        ]
        self.assertEqual(len(set(physical)), 4)
        self.assertTrue(set(rl.COMPILE_CORES).isdisjoint(range(2, 10)))

    def test_normalization_compiles_concurrently_without_changing_features(self):
        backend = FakeBackend(self.root)
        data = programs(self.root, ("2mm", "atax"))
        expected = rl.normalization(backend, data, ("MINI", "SMALL"))
        original = backend.initial_ir
        lock, counts = threading.Lock(), dict(active=0, maximum=0)

        def compile_ir(*args):
            with lock:
                counts["active"] += 1
                counts["maximum"] = max(counts["maximum"], counts["active"])
            try:
                time.sleep(0.01)
                return original(*args)
            finally:
                with lock:
                    counts["active"] -= 1

        with mock.patch.object(backend, "initial_ir", side_effect=compile_ir):
            actual = rl.normalization(backend, data, ("MINI", "SMALL"), compile_jobs=4)
        self.assertGreater(counts["maximum"], 1)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    def test_compiler_commands_exclude_benchmark_cores(self):
        backend = rl.Backend.__new__(rl.Backend)
        backend.compile_cores = rl.COMPILE_CORES
        backend._stats_lock = threading.Lock()
        backend.stats = dict(compile_seconds=0.0)
        with mock.patch.object(backend, "_run") as run:
            backend._compile(["/usr/bin/clang", "kernel.c"])
        command, error = run.call_args.args
        self.assertEqual(command[:2], ["/usr/bin/taskset", "-c"])
        self.assertEqual(command[2], ",".join(map(str, rl.COMPILE_CORES)))
        self.assertEqual(command[3:], ["/usr/bin/clang", "kernel.c"])
        self.assertIs(error, rl.BuildError)

    def test_grid_shards_cover_all_cases_and_actions_once(self):
        envs = [self.env(rank, 2) for rank in range(2)]
        with contextlib.redirect_stderr(io.StringIO()), ThreadPoolExecutor(2) as pool:
            shards = list(
                pool.map(
                    lambda env: env.first_action_grid(self.root, compile_jobs=2), envs
                )
            )
        self.assertEqual([row[0] for row in shards[0]], [0, 3])
        self.assertEqual([row[0] for row in shards[1]], [1, 2])
        rows = [row for shard in shards for row in shard]
        self.assertEqual(
            len(rows), len({(row[1]["program"], row[1]["dataset"]) for row in rows})
        )
        for _, label, transitions in rows:
            self.assertEqual([t[2] for t in transitions], list(range(17)))
            self.assertEqual(len(label["rewards"]), 17)
            self.assertTrue(all(not t[4] for t in transitions[1:]))
            self.assertEqual(
                label["core"],
                rl.TRAIN_CORES[
                    (
                        (0 if label["program"] == "2mm" else 1)
                        + (label["dataset"] == "SMALL")
                    )
                    % 2
                ],
            )
        self.assertEqual(
            len(json.loads((self.root / "labels-worker-0.json").read_text())), 2
        )
        self.assertEqual(
            len(json.loads((self.root / "labels-worker-1.json").read_text())), 2
        )

    def test_four_worker_grid_shards_are_disjoint_and_complete(self):
        envs = [self.env(rank, 4, datasets=rl.DATASETS) for rank in range(4)]
        with contextlib.redirect_stderr(io.StringIO()), ThreadPoolExecutor(4) as pool:
            shards = list(
                pool.map(
                    lambda env: env.first_action_grid(self.root, compile_jobs=2), envs
                )
            )
        self.assertEqual(
            [[row[0] for row in shard] for shard in shards],
            [[0, 7], [1, 4], [2, 5], [3, 6]],
        )
        self.assertEqual(
            [shard[0][1]["core"] for shard in shards], list(rl.TRAIN_CORES)
        )
        self.assertEqual(sum(len(row[2]) for shard in shards for row in shard), 8 * 17)
        for rank in range(4):
            self.assertEqual(
                len(json.loads((self.root / f"labels-worker-{rank}.json").read_text())),
                2,
            )

    def test_recipe_compilation_overlaps_but_finishes_before_action_measurements(self):
        env = self.env()
        lock, counts = threading.Lock(), dict(active=0, maximum=0)
        transform, measure = env.backend.transform, env.backend.measure

        def compile_ir(*args):
            with lock:
                counts["active"] += 1
                counts["maximum"] = max(counts["maximum"], counts["active"])
            try:
                time.sleep(0.01)
                return transform(*args)
            finally:
                with lock:
                    counts["active"] -= 1

        def measure_binary(*args):
            self.assertEqual(counts["active"], 0)
            return measure(*args)

        with (
            mock.patch.object(env.backend, "transform", side_effect=compile_ir),
            mock.patch.object(env.backend, "measure", side_effect=measure_binary),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            env.first_action_grid(self.root, compile_jobs=2)
        self.assertGreater(counts["maximum"], 1)

    def test_prepared_recipe_has_same_reward_and_observation_without_recompiling(self):
        env = self.env()
        env.reset(options={"case": ("2mm", "MINI")})
        expected = env.step(1)
        env.reset(options={"case": ("2mm", "MINI")})
        ir = env.backend.transform(env.state.ir, rl.RECIPES[0])
        binary = env.backend.build(env.programs["2mm"], "MINI", ir=ir)
        calls = len(env.backend.transform_calls)
        actual = env.step(1, prepared=(ir, binary))
        np.testing.assert_array_equal(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:])
        self.assertEqual(len(env.backend.transform_calls), calls)

    def test_precompiled_rejection_is_an_explicit_failed_transition(self):
        env = self.env()
        env.reset(options={"case": ("2mm", "MINI")})
        _, reward, done, _, info = env.step(
            1, prepared=rl.BuildError("rejected recipe")
        )
        self.assertEqual(reward, -10)
        self.assertTrue(done)
        self.assertFalse(info["accepted"])
        self.assertEqual(env.backend.transform_calls, [])

    def test_replay_packing_preserves_order_and_only_pads_with_real_entries(self):
        replay = mock.Mock()

        def record(i):
            return (
                np.full(rl.OBSERVATION_DIM, i),
                np.full(rl.OBSERVATION_DIM, i + 1),
                i,
                float(i),
                i % 2 == 0,
                {"id": i},
            )

        grid = [
            (2, {}, [record(4)]),
            (0, {}, [record(0), record(1)]),
            (1, {}, [record(2), record(3)]),
        ]
        padding = rl.add_grid_replay(replay, grid, workers=2)
        self.assertEqual(padding, 1)
        self.assertEqual(replay.add.call_count, 3)
        actions = np.concatenate([c.args[2] for c in replay.add.call_args_list])
        np.testing.assert_array_equal(actions, [0, 1, 2, 3, 4, 4])
        for call in replay.add.call_args_list:
            self.assertEqual(call.args[0].shape, (2, rl.OBSERVATION_DIM))
            self.assertEqual(call.args[1].shape, (2, rl.OBSERVATION_DIM))
            self.assertEqual(len(call.args[5]), 2)

    def test_single_worker_replay_needs_no_padding(self):
        replay = mock.Mock()
        transition = (
            np.zeros(rl.OBSERVATION_DIM),
            np.ones(rl.OBSERVATION_DIM),
            1,
            2.0,
            False,
            {},
        )
        self.assertEqual(
            rl.add_grid_replay(replay, [(0, {}, [transition])], workers=1), 0
        )
        self.assertEqual(replay.add.call_args.args[0].shape, (1, rl.OBSERVATION_DIM))
        self.assertEqual(replay.add.call_args.args[3][0], 2.0)


@unittest.skipUnless(
    os.environ.get("HOLYCC_INTEGRATION") == "1", "native parallel LLVM/CUDA test"
)
class NativeParallelTraining(unittest.TestCase):
    def test_parallel_prefill_cuda_learning_budget_checkpoints_and_worker_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            corpus = {"2mm": rl.discover_programs()["2mm"]}
            args = rl.training_args(
                out,
                datasets=["MINI", "SMALL", "MEDIUM"],
                max_steps=3,
                runs=1,
                warmups=0,
                timesteps=4,
                learning_starts=0,
            )
            original_affinity = os.sched_getaffinity(0)
            with mock.patch.object(rl, "discover_programs", return_value=corpus):
                rl.train(args)
            self.assertEqual(os.sched_getaffinity(0), original_affinity)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["training_cores"], [2, 4, 6, 8])
            self.assertEqual(manifest["compile_jobs_per_worker"], 2)
            self.assertEqual(manifest["prefill_transitions"], 51)
            self.assertEqual(manifest["replay_padding"], 1)
            self.assertEqual(manifest["online_transitions"], 4)
            self.assertEqual(manifest["learning_updates"], 4)
            self.assertEqual(manifest["gradient_steps"], -1)
            self.assertEqual(
                manifest["training_measurement_mode"],
                "parallel independent physical cores",
            )
            labels = json.loads((out / "labels.json").read_text())
            self.assertEqual(
                [r["dataset"] for r in labels], ["MINI", "SMALL", "MEDIUM"]
            )
            self.assertEqual([r["core"] for r in labels], [2, 4, 6])
            self.assertEqual(len({w["pid"] for w in manifest["training_workers"]}), 4)
            self.assertTrue(
                all(
                    not Path(f"/proc/{w['pid']}").exists()
                    for w in manifest["training_workers"]
                )
            )
            model = rl.dqn_class().load(out / "model.zip", device="cpu")
            self.assertEqual(model.n_envs, 4)
            self.assertEqual(model._n_updates, 4)


if __name__ == "__main__":
    unittest.main()
