"""CLI, static features, split isolation, and measured-environment contracts."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

import numpy as np

import rlmoe as rl
from rlmoe import (
    DATASETS,
    HOLDOUT,
    RECIPES,
    BuildError,
    MeasurementError,
    Program,
)


ROOT = Path(__file__).resolve().parents[1]
IR = """@table = global [2 x i32] [i32 7, i32 8]
@callback = global ptr @external
declare i32 @external(i32)
declare float @llvm.sqrt.f32(float)
define i32 @kernel(i32 %n, ptr %p) {
entry:
  %x = load i32, ptr %p, align 4
  %a = add i32 %x, 1
  %v = insertelement <4 x i32> poison, i32 %a, i32 0
  %sum = add <4 x i32> %v, <i32 1, i32 1, i32 1, i32 1>
  %c = icmp slt i32 %a, %n
  br i1 %c, label %loop, label %exit
loop: ; preds = %entry, %loop
  %i = phi i32 [0, %entry], [%next, %loop]
  %next = add i32 %i, 1
  %call = tail call i32 @external(i32 %next)
  %done = icmp slt i32 %call, %n
  br i1 %done, label %loop, label %exit, !llvm.loop !0
exit: ; preds = %entry, %loop
  %root = notail call float @llvm.sqrt.f32(float 4.0)
  ret i32 %a
}
define i32 @wrapper(i32 %n) {
  %r = musttail call i32 @external(i32 %n)
  ret i32 %r
}
attributes #0 = { nounwind }
!0 = distinct !{!0, !1}
!1 = !{!\"llvm.loop.unroll.disable\"}
"""


class FakeBackend:
    """Only creates IR in a test-owned directory; no compiler or subprocesses."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.initial_calls = []
        self.transform_calls = []
        self.build_calls = []
        self.measure_calls = []
        self.depths = {}
        self.fingerprint = {"fake": True}
        self.stats = {}
        self.core = rl.CORE
        self.seed_level = 2

    def release(self):
        pass

    def initial_ir(self, program, dataset, level=None):
        level = self.seed_level if level is None else level
        self.initial_calls.append((program.name, dataset, level))
        path = self.directory / f"{program.name}-{dataset}-O{level}.ll"
        path.write_text(IR)
        self.depths[path] = 0
        return path

    def transform(self, ir, recipe):
        self.transform_calls.append((ir, recipe))
        path = self.directory / f"transition-{len(self.transform_calls)}.ll"
        path.write_text(IR)
        self.depths[path] = self.depths[ir] + 1
        return path

    def build(self, program, dataset, *, ir):
        self.build_calls.append((program.name, dataset, ir))
        return ir

    def measure(self, binary, runs, warmups):
        self.measure_calls.append((binary, runs, warmups))
        depth = self.depths[binary]
        return {
            "time": 10 * 0.9**depth,
            "energy": 0.01 * 0.95**depth,
            "size": 1000 + 10 * depth,
        }


def programs(directory, names=("2mm",)):
    root = Path(directory)
    return {name: Program(name, root / f"{name}.c", root) for name in names}


class CLITests(unittest.TestCase):
    def test_parser_defaults_paths_alias_and_boolean_option(self):
        args = rl.training_args(prefill=False, warmups=0)
        self.assertEqual(args.datasets, list(DATASETS))
        self.assertEqual(args.max_steps, 1)
        self.assertEqual(args.warmups, 0)
        self.assertFalse(args.prefill)
        self.assertIsInstance(args.out, Path)
        args = rl.evaluation_args(Path("checkpoint"), datasets=("MINI",))
        self.assertEqual(args.model, Path("checkpoint/model.zip"))
        self.assertEqual(args.split, "heldout")
        self.assertEqual(rl.parser().parse_args(["eval"]).command, "eval")

    def test_invalid_cli_values_fail_before_backend_creation(self):
        invalid = [
            [],
            ["unknown"],
            ["evaluate"],
            ["train", "--datasets", "tiny"],
            ["train", "--runs", "0"],
            ["train", "--timesteps", "-1"],
            ["train", "--max-steps", "0"],
            ["train", "--timeout", "0"],
            ["train", "--core", "-1"],
            ["train", "--warmups", "-1"],
            ["train", "--seed", "-1"],
            ["train", "--runs", "1.5"],
            ["train", "--size-weight", "nan"],
            ["train", "--energy-weight", "inf"],
            ["train", "--energy-target", "-0.1"],
            ["train", "--datasets", "MINI", "MINI"],
            ["eval", "model", "--datasets", "SMALL", "SMALL"],
            ["eval", "model", "--repeats", "0"],
            ["eval", "model", "--min-gain", "inf"],
            ["eval", "model", "--search-budget", "1"],
            ["eval", "model", "--search-budget", "2"],
            ["eval", "model", "--search-budget", str(len(RECIPES) + 3)],
        ]
        for argv in invalid:
            with self.subTest(argv=argv), mock.patch.object(rl, "Backend") as backend:
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    rl.main(argv)
                self.assertEqual(caught.exception.code, 2)
                backend.assert_not_called()

    def test_search_budget_is_configurable_without_more_cli_flags(self):
        for budget in (0, 3, len(RECIPES) + 2):
            with self.subTest(budget=budget):
                self.assertEqual(
                    rl.evaluation_args(search_budget=budget).search_budget, budget
                )

    def test_main_reports_expected_operational_errors(self):
        for error in (BuildError, MeasurementError, ValueError):
            with (
                self.subTest(error=error),
                mock.patch.object(rl, "train", side_effect=error("test failure")),
            ):
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as caught,
                ):
                    rl.main(["train"])
                self.assertEqual(caught.exception.code, 1)
                self.assertIn("holycc: test failure", stderr.getvalue())

    def test_direct_script_and_module_main_list_exact_action_indexes(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        for entry in ([str(ROOT / "src" / "rlmoe.py")], ["-m", "rlmoe"]):
            with self.subTest(entry=entry):
                result = subprocess.run(
                    [sys.executable, *entry, "actions"],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                lines = result.stdout.splitlines()
                self.assertEqual(len(lines), len(RECIPES) + 1)
                self.assertTrue(lines[0].strip().startswith("0  STOP"))
                for index, recipe in enumerate(RECIPES, 1):
                    self.assertTrue(
                        lines[index].strip().startswith(f"{index}  {recipe.name}:")
                    )


class FeatureTests(unittest.TestCase):
    def test_real_instructions_labels_tail_calls_and_structural_features(self):
        features = rl.extract_ir_features(IR)
        count = round(float(np.expm1(features[2 * len(rl.OPCODES)])))
        decoded = np.expm1(features)
        n = len(rl.OPCODES)
        structural: dict = dict(
            zip(rl.STRUCTURAL, decoded[2 * n : 2 * n + len(rl.STRUCTURAL)])
        )
        self.assertEqual(count, 15)
        expected = {
            "instructions": 15,
            "functions": 2,
            "declarations": 2,
            "globals": 2,
            "blocks": 4,
            "edges": 4,
            "backedges": 1,
            "conditional_branches": 2,
            "returns": 2,
            "calls": 3,
            "intrinsics": 1,
            "external_calls": 2,
            "phis": 1,
            "loads": 1,
            "vector_instructions": 2,
            "vector_lanes": 8,
            "loop_metadata": 1,
            "block_max": 6,
        }
        for name, value in expected.items():
            with self.subTest(feature=name):
                self.assertAlmostEqual(float(structural[name]), value, places=4)
        self.assertAlmostEqual(float(decoded[:n].sum()), count, places=4)
        self.assertAlmostEqual(float(decoded[rl.OPCODE_INDEX["add"]]), 3, places=4)
        self.assertAlmostEqual(float(decoded[n + rl.OPCODE_INDEX["add"]]), 1, places=4)
        self.assertAlmostEqual(float(decoded[-rl.BIGRAM_BUCKETS :].sum()), 11, places=4)

    def test_globals_declarations_attributes_and_metadata_are_not_instructions(self):
        text = """@x = global i32 123
@p = global ptr @load
declare i32 @add(i32)
attributes #0 = { nounwind }
!0 = !{!\"call load ret add\", i32 999}
; store i32 1, ptr @x
"""
        features = rl.extract_ir_features(text)
        count = round(float(np.expm1(features[2 * len(rl.OPCODES)])))
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(features[: 2 * len(rl.OPCODES)], 0)
        self.assertEqual(features[2 * len(rl.OPCODES)], 0)

    def test_large_fixed_dimension_finite_read_only_and_hash_seed_independent(self):
        features = rl.extract_ir_features(IR)
        self.assertGreater(rl.FEATURE_DIM, 192)
        self.assertEqual(features.shape, (rl.FEATURE_DIM,))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())
        self.assertFalse(features.flags.writeable)
        code = "import json, sys, rlmoe; print(json.dumps(rlmoe.extract_ir_features(sys.stdin.read()).tolist()))"
        for seed in ("1", "999"):
            with self.subTest(hash_seed=seed):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    input=IR,
                    text=True,
                    capture_output=True,
                    timeout=20,
                    cwd=ROOT,
                    env=dict(
                        os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONHASHSEED=seed
                    ),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                np.testing.assert_array_equal(json.loads(result.stdout), features)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="holycc-env-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.backend: Any = FakeBackend(self.directory)
        self.settings = rl.Settings(
            datasets=("MINI", "SMALL"),
            max_steps=3,
            size_weight=0.2,
            energy_weight=0.3,
            action_cost=0.002,
        )
        self.env = rl.RLMOEEnv(
            self.backend,
            programs(self.directory),
            self.settings,
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )

    def reset(self):
        return self.env.reset(options={"case": ("2mm", "MINI")})

    def test_observation_shape_and_stop_are_terminal_without_transform(self):
        observation, info = self.reset()
        self.assertEqual(info, {})
        self.assertTrue(self.env.observation_space.contains(observation))
        self.assertEqual(
            observation.size, rl.FEATURE_DIM + len(RECIPES) + len(DATASETS) + 8
        )
        state = self.env.state
        _, reward, done, truncated, info = self.env.step(0)
        self.assertEqual(reward, 0)
        self.assertTrue(done)
        self.assertFalse(truncated)
        self.assertEqual(info, {"stop": True})
        self.assertIs(self.env.state, state)
        self.assertEqual(self.backend.transform_calls, [])
        with self.assertRaisesRegex(RuntimeError, "reset"):
            self.env.step(0)

    def test_one_based_actions_map_to_zero_based_recipes_and_observation_counts(self):
        for action in (1, len(RECIPES)):
            with self.subTest(action=action):
                self.reset()
                observation, _, done, truncated, info = self.env.step(action)
                self.assertEqual(
                    self.backend.transform_calls[-1][1], RECIPES[action - 1]
                )
                self.assertEqual(self.env.state.sequence, (action - 1,))
                counts = observation[rl.FEATURE_DIM : rl.FEATURE_DIM + len(RECIPES)]
                expected = np.zeros(len(RECIPES))
                expected[action - 1] = 1 / self.settings.max_steps
                np.testing.assert_allclose(counts, expected)
                self.assertFalse(done)
                self.assertFalse(truncated)
                self.assertTrue(info["accepted"])

    def test_potential_difference_rewards_telescope_at_gamma_one(self):
        self.reset()
        baseline = self.env.baseline
        total = 0
        for step, action in enumerate((1, 2, 3), 1):
            previous = self.env.state
            _, reward, done, truncated, info = self.env.step(action)
            expected = 10 * (
                rl.objective(previous.metrics, baseline.metrics, self.settings)
                - rl.objective(self.env.state.metrics, baseline.metrics, self.settings)
                - self.settings.action_cost
            )
            self.assertAlmostEqual(reward, expected)
            total += reward
            self.assertEqual(done, step == self.settings.max_steps)
            self.assertFalse(truncated)
            self.assertTrue(info["accepted"])
        expected_total = -10 * (
            rl.objective(self.env.state.metrics, baseline.metrics, self.settings)
            + self.settings.max_steps * self.settings.action_cost
        )
        self.assertAlmostEqual(total, expected_total)
        with self.assertRaises(RuntimeError):
            self.env.step(1)

    def test_stop_after_a_transform_adds_no_terminal_reward(self):
        self.reset()
        _, first, done, _, _ = self.env.step(1)
        self.assertFalse(done)
        _, final, done, _, _ = self.env.step(0)
        self.assertTrue(done)
        self.assertEqual(final, 0)
        expected = -10 * (
            rl.objective(
                self.env.state.metrics, self.env.baseline.metrics, self.settings
            )
            + self.settings.action_cost
        )
        self.assertAlmostEqual(first + final, expected)

    def test_repeated_episode_remeasures_instead_of_using_a_cache(self):
        self.reset()
        first = [self.env.step(action) for action in (1, 2, 0)]
        calls = len(self.backend.measure_calls)
        self.reset()
        second = [self.env.step(action) for action in (1, 2, 0)]
        self.assertEqual(len(self.backend.measure_calls), 2 * calls)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left[0], right[0])
            self.assertEqual(left[1:], right[1:])
        self.assertEqual(self.env.episodes, 2)
        self.assertFalse(hasattr(self.env, "transitions"))

    def test_failed_build_or_measurement_terminates_but_is_not_cached(self):
        for method, error in (("transform", BuildError), ("measure", MeasurementError)):
            with self.subTest(method=method):
                env = rl.RLMOEEnv(
                    self.backend,
                    programs(self.directory),
                    self.settings,
                    np.zeros(rl.FEATURE_DIM),
                    np.ones(rl.FEATURE_DIM),
                )
                env.reset(options={"case": ("2mm", "MINI")})
                for _ in range(2):
                    env.reset(options={"case": ("2mm", "MINI")})
                    original = env.state
                    with mock.patch.object(
                        self.backend, method, side_effect=error("rejected test action")
                    ) as failing:
                        _, reward, done, truncated, info = env.step(1)
                        failing.assert_called_once()
                    self.assertEqual(reward, -10)
                    self.assertTrue(done)
                    self.assertFalse(truncated)
                    self.assertFalse(info["accepted"])
                    self.assertIn("rejected test action", str(info["error"]))
                    self.assertIs(env.state, original)
                    with self.assertRaises(RuntimeError):
                        env.step(0)
                self.assertIn(("2mm", "MINI", (0,)), env.failures)

    def test_invalid_actions_and_unexpected_python_errors_are_not_swallowed(self):
        self.reset()
        for action in (-1, len(RECIPES) + 1):
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.env.step(action)
        with mock.patch.object(
            self.backend, "transform", side_effect=TypeError("programming error")
        ):
            with self.assertRaisesRegex(TypeError, "programming error"):
                self.env.step(1)

    def test_cpu_proxy_zero_is_safe_without_energy_objective_but_rejected_with_one(
        self,
    ):
        metrics = {"time": 1.0, "size": 100, "energy": 0.0}
        self.assertEqual(rl.objective(metrics, metrics, rl.Settings()), 0)
        with self.assertRaisesRegex(MeasurementError, "below resolution"):
            rl.objective(metrics, metrics, rl.Settings(energy_weight=1))
        self.reset()
        self.env.state.metrics["energy"] = 0
        observation = self.env.observation(self.env.state, self.env.baseline, "MINI")
        self.assertTrue(np.isfinite(observation).all())


class SplitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="holycc-split-test-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.backend: Any = FakeBackend(self.directory)
        self.all_programs = programs(self.directory, ("atax", "2mm", *HOLDOUT))

    def test_kernel_split_keeps_duplicates_and_every_size_out_of_training(self):
        train, heldout = rl.choose_split(list(self.all_programs) * 3)
        self.assertEqual(train, ["2mm", "atax"])
        self.assertEqual(heldout, sorted(HOLDOUT))
        env = rl.RLMOEEnv(
            self.backend,
            {n: self.all_programs[n] for n in train},
            rl.Settings(datasets=DATASETS),
            np.zeros(rl.FEATURE_DIM),
            np.ones(rl.FEATURE_DIM),
        )
        self.assertEqual(
            set(env.cases), {(name, size) for name in train for size in DATASETS}
        )
        for name in HOLDOUT:
            for size in DATASETS:
                with (
                    self.subTest(name=name, size=size),
                    self.assertRaisesRegex(ValueError, "split"),
                ):
                    env.reset(options={"case": (name, size)})
        self.assertEqual(self.backend.initial_calls, [])

    def test_normalization_rejects_holdouts_before_reading_any_size(self):
        for name in HOLDOUT:
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "held-out"),
            ):
                rl.normalization(
                    self.backend, {name: self.all_programs[name]}, DATASETS
                )
        self.assertEqual(self.backend.initial_calls, [])

    def test_training_normalizes_only_training_kernels_all_requested_sizes_and_uses_gamma_one(
        self,
    ):
        args = rl.training_args(
            self.directory / "checkpoint",
            datasets=list(DATASETS),
            prefill=False,
            timesteps=1,
            device="cpu",
            worker_cores=(rl.CORE,),
            compile_jobs=1,
        )
        model = mock.Mock()
        model.num_timesteps, model._n_updates = 1, 0
        model.save.side_effect = lambda path: Path(path).write_bytes(
            b"test model, not a DQN"
        )
        dqn = mock.Mock(return_value=model)
        with (
            mock.patch.object(rl, "Backend", return_value=self.backend),
            mock.patch.object(rl, "discover_programs", return_value=self.all_programs),
            mock.patch.object(rl, "dqn_class", return_value=dqn),
            mock.patch.object(rl, "corpus_fingerprint", return_value="test corpus"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rl.train(args)
        self.assertEqual(
            set(self.backend.initial_calls),
            {
                (name, size, level)
                for name in ("2mm", "atax")
                for size in DATASETS
                for level in (2, 3)
            },
        )
        self.assertEqual(dqn.call_args.kwargs["gamma"], 1.0)
        env = dqn.call_args.args[1]
        self.assertEqual(set(env.programs), {"2mm", "atax"})
        self.assertEqual(
            set(env.cases), {(name, size) for name in env.programs for size in DATASETS}
        )
        self.assertTrue(np.isfinite(env.mean).all())
        self.assertTrue((env.std > 0).all())
        model.learn.assert_called_once_with(total_timesteps=1)
        manifest = json.loads((args.out / "manifest.json").read_text())
        self.assertEqual(manifest["training_programs"], ["2mm", "atax"])
        self.assertEqual(manifest["heldout_programs"], sorted(HOLDOUT))

    def test_evaluation_cannot_select_programs_from_the_other_split(self):
        for split, name in (("heldout", "2mm"), ("train", HOLDOUT[0])):
            with self.subTest(split=split):
                args = rl.evaluation_args(
                    self.directory, split=split, programs=[name], datasets=DATASETS
                )
                agent = (
                    mock.Mock(),
                    {},
                    rl.Settings(),
                    np.zeros(rl.FEATURE_DIM),
                    np.ones(rl.FEATURE_DIM),
                )
                with (
                    mock.patch.object(rl, "Backend", return_value=self.backend),
                    mock.patch.object(
                        rl, "discover_programs", return_value=self.all_programs
                    ),
                    mock.patch.object(rl, "load_agent", return_value=agent),
                    mock.patch.object(rl, "RLMOEEnv") as env,
                ):
                    with self.assertRaisesRegex(ValueError, "selected --split"):
                        rl.evaluate(args)
                    env.assert_not_called()


if __name__ == "__main__":
    unittest.main()
