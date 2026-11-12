"""Focused contracts; native compilation and numerical checks are opt-in."""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import rlmoe as rl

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
!1 = !{!"llvm.loop.unroll.disable"}
"""


class Contracts(unittest.TestCase):
    def test_corpus_is_exactly_30_local_kernels(self):
        paths = rl.corpus()
        self.assertEqual(len(paths), 30)
        self.assertTrue(all(p.is_relative_to(rl.ROOT / "test") for p in paths))
        self.assertTrue({"gemm", "3mm", "floyd-warshall"} <= {p.stem for p in paths})
        self.assertEqual(rl.DATASETS, ("MINI", "SMALL", "MEDIUM", "LARGE", "EXTRALARGE"))

    def test_cli_has_only_four_commands(self):
        with mock.patch.object(rl, "train") as train:
            rl.main(["train"])
            train.assert_called_once_with()
        with mock.patch.object(rl, "evaluate") as evaluate:
            rl.main(["eval"])
            evaluate.assert_called_once_with()
        for args in (["doctor"], ["evaluate"], ["train", "--cache", "x"],
                     ["train", "--split", "all"], ["train", "--warmups", "1"],
                     ["train", "--prefill"], ["train", "--datasets", "SMALL"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    rl.main(args)

    def test_actions_and_corpus_need_no_torch(self):
        for command, count in (("actions", 17), ("corpus", 31)):
            result = subprocess.run([os.sys.executable, "-c",
                                     "import rlmoe,sys; rlmoe.main(sys.argv[1:]); "
                                     "assert 'torch' not in sys.modules", command],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(len(result.stdout.splitlines()), count)

    def test_ir_features_preserve_structural_information(self):
        features = rl.extract_ir_features(IR)
        self.assertEqual(features.shape, (288,))
        self.assertEqual(features.dtype, np.float32)
        decoded = np.expm1(features)
        n = len(rl.OPCODES)
        structural = dict(zip(rl.STRUCTURAL, decoded[2 * n:2 * n + len(rl.STRUCTURAL)]))
        for key, expected in {"instructions": 15, "functions": 2, "declarations": 2,
                              "globals": 2, "blocks": 4, "edges": 4, "backedges": 1,
                              "conditional_branches": 2, "returns": 2, "calls": 3,
                              "intrinsics": 1, "external_calls": 2, "phis": 1,
                              "loads": 1, "vector_instructions": 2, "vector_lanes": 8,
                              "loop_metadata": 1, "block_max": 6}.items():
            self.assertAlmostEqual(float(structural[key]), expected, places=4, msg=key)
        self.assertAlmostEqual(float(decoded[:n].sum()), 15, places=4)
        self.assertAlmostEqual(float(decoded[n + rl.OPCODE_INDEX["add"]]), 1, places=4)
        self.assertAlmostEqual(float(decoded[-128:].sum()), 11, places=4)

    def test_non_instructions_are_ignored(self):
        features = np.expm1(rl.extract_ir_features('''@x = global i32 123
@p = global ptr @load
declare i32 @add(i32)
attributes #0 = { nounwind }
!0 = !{!"call load ret add", i32 999}
; store i32 1, ptr @x
'''))
        self.assertEqual(features[:2 * len(rl.OPCODES)].sum(), 0)

    def test_observation_uses_size_context_and_clipping(self):
        obs = rl.observation(np.full(rl.FEATURE_DIM, 100), "EXTRALARGE",
                             np.zeros(rl.FEATURE_DIM), np.ones(rl.FEATURE_DIM))
        self.assertEqual(obs.shape, (293,))
        np.testing.assert_array_equal(obs[:288], 8)
        np.testing.assert_array_equal(obs[-5:], [0, 0, 0, 0, 1])

    def test_stop_and_runtime_reward(self):
        self.assertEqual(rl.reward(2, 1, 0), 0)
        self.assertGreater(rl.reward(1, 2, 1), 0)
        self.assertLess(rl.reward(2, 1, 1), 0)
        self.assertAlmostEqual(rl.reward(1, 1, 1), -0.02)
        self.assertEqual(rl.reward(1e-10, 1, 1), 10)

    def test_randomized_measurement_is_fresh_and_discards_warmups(self):
        import random

        calls = []

        def sample(path):
            calls.append(path)
            return len(calls)

        with mock.patch.object(rl, "sample", side_effect=sample):
            samples = rl.measure({"a": Path("a"), "b": Path("b")}, 3, 2, random.Random(7))
            self.assertEqual(len(calls), 10)
            self.assertEqual(len(samples["a"]), 3)
            self.assertTrue(all(t > 4 for rows in samples.values() for t in rows))
            rl.measure({"a": Path("a")}, 1, 0, random.Random(7))
            self.assertEqual(len(calls), 11)

    def test_table_has_only_requested_metrics_and_rows(self):
        cases = [{v: {"runtime": runtime, "codeSize": size} for v in rl.VARIANTS}
                 for runtime, size in ((1, 100), (9, 400))]
        lines = rl.table("SMALL", cases).splitlines()
        self.assertEqual(lines[0], "SMALL")
        self.assertEqual(len(lines), 8)
        self.assertIn("runtime", lines[1])
        self.assertIn("codeSize", lines[1])
        for variant, line in zip(rl.VARIANTS, lines[3:]):
            self.assertIn(variant, line)
            self.assertIn("3.000000000", line)
            self.assertIn("200.0", line)

    def test_harness_keeps_initialization_and_cache_flush_outside_timer(self):
        original = (rl.CORPUS / "utilities/polybench.c").read_text()
        patched = rl.patch_harness(original)
        self.assertIn("CLOCK_MONOTONIC_RAW", patched)
        self.assertIn('%0.9f', patched)
        self.assertEqual(original[original.index("void polybench_timer_start"):],
                         patched[patched.index("void polybench_timer_start"):].replace("%0.9f", "%0.6f"))

    def test_eval_prints_exactly_four_tables(self):
        import torch

        class FakeCompiler:
            def __init__(self, work):
                pass

            def initial_ir(self, source, dataset, directory, level=2):
                path = directory / f"O{level}.ll"
                path.write_text(IR)
                return path

            def transform(self, ir, action, directory):
                return ir

            def build(self, ir, output, level=3):
                return output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save({"network": rl.q_network().state_dict(), "mean": [0.] * rl.FEATURE_DIM,
                        "std": [1.] * rl.FEATURE_DIM}, root / "model.pt")
            with mock.patch.object(rl, "RESULTS", root), mock.patch.object(rl, "Compiler", FakeCompiler), \
                    mock.patch.object(rl, "corpus", return_value=[Path("gemm.c"), Path("3mm.c")]), \
                    mock.patch.object(rl, "measure", return_value={v: [0.1] * 15 for v in rl.VARIANTS}), \
                    mock.patch.object(rl, "code_size", return_value=1234), \
                    contextlib.redirect_stdout(io.StringIO()) as stdout:
                rl.evaluate()
                default_output = stdout.getvalue()
                self.assertEqual(len((root / "evaluation.csv").read_text().splitlines()), 601)
                stdout.seek(0)
                stdout.truncate(0)
                rl.evaluate(results=root, datasets=("SMALL", "MEDIUM", "LARGE"))
            selected = stdout.getvalue().strip().split("\n\n")
            self.assertEqual([t.splitlines()[0] for t in selected], ["SMALL", "MEDIUM", "LARGE"])
            tables = default_output.strip().split("\n\n")
            self.assertEqual(len(tables), 4)
            self.assertEqual([t.splitlines()[0] for t in tables], list(rl.DATASETS[1:]))
            self.assertTrue(all(len(t.splitlines()) == 8 for t in tables))
            self.assertEqual(len((root / "evaluation.csv").read_text().splitlines()), 451)

    def test_training_measures_every_kernel_size_and_action(self):
        import torch

        class FakeCompiler:
            def __init__(self, work):
                pass

            def initial_ir(self, source, dataset, directory):
                path = directory / "O2.ll"
                path.write_text(IR)
                return path

            def transform(self, ir, action, directory):
                return ir

            def build(self, ir, output, level=3):
                return output

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(rl, "RESULTS", root), mock.patch.object(rl, "Compiler", FakeCompiler), \
                    mock.patch.object(rl, "corpus", return_value=[Path("gemm.c"), Path("3mm.c")]), \
                    mock.patch.object(rl, "measure", return_value={a: [0.1] * 5 for a in range(17)}) as measure, \
                    mock.patch.object(rl, "fit_dqn", return_value=rl.q_network()) as fit, \
                    contextlib.redirect_stderr(io.StringIO()):
                rl.train(results=root)
            self.assertEqual(measure.call_count, 10)
            states, actions, rewards = fit.call_args.args
            self.assertEqual(states.shape, (170, 293))
            np.testing.assert_array_equal(np.bincount(actions), [10] * 17)
            np.testing.assert_array_equal(states[:, -5:].sum(axis=0), [34] * 5)
            self.assertEqual(len(rewards), 170)
            self.assertEqual(len((root / "training.csv").read_text().splitlines()), 851)
            saved = torch.load(root / "model.pt", weights_only=True)
            self.assertEqual(set(saved), {"network", "mean", "std"})

    def test_dqn_fits_terminal_action_values(self):
        import torch

        states = np.zeros((3, 293), dtype=np.float32)
        model = rl.fit_dqn(states, np.arange(3), np.array([0., 1., -1.]), updates=250, device="cpu")
        with torch.inference_mode():
            values = model(torch.from_numpy(states[:1]))[0, :3].numpy()
        np.testing.assert_allclose(values, [0, 1, -1], atol=0.05)

    def test_dqn_bootstrap_is_masked_for_terminal_transitions(self):
        import torch

        torch.set_num_threads(1)
        network, target = torch.nn.Linear(1, 2), torch.nn.Linear(1, 2)
        with torch.no_grad():
            network.weight.zero_()
            network.bias.zero_()
            target.weight.zero_()
            target.bias.fill_(2)
        optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
        loss = rl.dqn_step(network, target, optimizer, torch.zeros(2, 1),
                           torch.zeros(2, dtype=torch.long), torch.ones(2),
                           torch.zeros(2, 1), torch.tensor([True, False]))
        self.assertAlmostEqual(loss.item(), 1.5)


@unittest.skipUnless(os.environ.get("HOLYCC_INTEGRATION") == "1", "native LLVM tests")
class NativeLLVM(unittest.TestCase):
    def test_all_recipes_compile_run_and_match_arrays(self):
        import random

        source = next(p for p in rl.corpus() if p.stem == "2mm")
        original_source = source.read_bytes()
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            compiler = rl.Compiler(directory)
            ir = compiler.initial_ir(source, "MINI", directory)
            binaries = {"holycc": compiler.build(ir, directory / "stop")}
            for level in range(4):
                baseline = compiler.initial_ir(source, "MINI", directory, level)
                binaries[f"O{level}"] = compiler.build(baseline, directory / f"baseline-{level}", level)
            samples = rl.measure(binaries, 2, 1, random.Random(7))
            self.assertTrue(all(t > 0 for times in samples.values() for t in times))
            self.assertGreater(rl.code_size(binaries["holycc"]), 0)

            def dump(binary):
                output = subprocess.run(["/usr/bin/taskset", "-c", str(rl.CORE), str(binary)],
                                        check=True, capture_output=True, text=True).stderr
                arrays = __import__("re").findall(r"begin dump: \S+(.*?)end   dump: \S+", output,
                                                 __import__("re").DOTALL)
                self.assertTrue(arrays, output[:200])
                return np.array([float(t) for array in arrays for t in array.split()])

            reference_ir = compiler.initial_ir(source, "MINI", directory, 0, dump=True)
            reference = dump(compiler.build(reference_ir, directory / "reference", 0))
            dump_ir = compiler.initial_ir(source, "MINI", directory, dump=True)
            for action in range(len(rl.RECIPES) + 1):
                transformed = compiler.transform(ir, action, directory) if action else ir
                self.assertGreater(rl.sample(compiler.build(transformed, directory / f"time-{action}")), 0)
                transformed = compiler.transform(dump_ir, action, directory) if action else dump_ir
                actual = dump(compiler.build(transformed, directory / f"dump-{action}"))
                np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-2,
                                           err_msg=f"action {action}")
        self.assertEqual(source.read_bytes(), original_source)


if __name__ == "__main__":
    unittest.main()
