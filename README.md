# HolyCC

Local LLVM 23 recipe selection using **DQN only**, in `src/rlmoe.py`.
Targets this PC's Raptor Lake CPU and RTX 4060. No compiler/timing cache,
backend modules, environment checks, holdout splits, or tuning/reporting commands.

```sh
uv sync --locked
uv run holycc corpus
uv run holycc actions
uv run holycc train
uv run holycc eval
```

Direct execution also works: `uv run python src/rlmoe.py eval`.
These are the only four commands; there are no configuration flags.

For the versioned run (training still uses all five sizes; evaluation uses
SMALL, MEDIUM and LARGE), keep the outputs separate:

```sh
uv run python -c 'import rlmoe as r; p = r.RESULTS / "v2"; r.train(p); r.evaluate(p, ("SMALL", "MEDIUM", "LARGE"))'
```

## Training

The fixed corpus is `test/medium/polybench/polybench-c-4.2.1-beta`.
All **30 kernels × MINI, SMALL, MEDIUM, LARGE, EXTRALARGE** are used: 150
cases, including GEMM, 3mm, and Floyd–Warshall. Duplicate corpus copies and
`Nussinov.orig.c` are not additional training programs. Nothing outside this
PolyBench tree is used.

For each case, compile O2 IR, then measure STOP and all 16 LLVM recipes
with five fresh timing rounds and one warmup. Candidate compilation uses
four threads; executions stay serial and pinned to CPU 4. Recipe selection
is one decision per episode, matching the previous default. Each action can
contain multiple LLVM passes; this is not unrestricted sequential phase search.

Measured transitions enter in-memory DQN replay. A 256×256 MLP learns for
20,000 updates with batch 128, learning rate `3e-4`, gamma 1, Huber loss,
gradient clipping at 10, and a target-network update every 250 updates.
All recipes are explored rather than relying on epsilon sampling. Since
these episodes are terminal, their Bellman targets reduce to the measured
rewards. The runtime-only objective is:

```text
STOP: 0
recipe: clip(10 * (log(STOP_time / recipe_time) - 0.002), -10, 10)
```

Static state features retain opcode/vector histograms, CFG statistics and
opcode bigrams, plus the input-size indicator. Normalization uses all training
cases. Replay and updates run on CUDA with fused Adam and TF32-enabled
matrix multiplication; inference uses the CPU to avoid tiny GPU transfers.
Native benchmark kernels themselves remain on the CPU for a fair LLVM comparison.

`train` overwrites `results/model.pt` and `results/training.csv`. Measurements
are never loaded back as labels or used to skip compilation. Build products
are disposable temporary files; replay is not a persistent measurement cache.
Full-size training, especially EXTRALARGE cubic kernels, can take many hours.

## Evaluation

`eval` reads `results/model.pt` and prints **exactly four tables**, titled
SMALL, MEDIUM, LARGE and EXTRALARGE. Each has rows O0, O1, O2, O3, holycc
and columns runtime and codeSize.

- Each table aggregates all 30 kernels with equal-weight **geometric means**.
- Runtime is seconds: the geometric mean of each kernel's median over
  15 fresh, randomized, interleaved rounds after two warmups.
- codeSize is bytes: the geometric mean of `llvm-size`'s text column
  (executable code plus read-only data, excluding writable data/BSS).
- `results/evaluation.csv` retains every kernel, selected action, raw timing,
  and code size. No Markdown/JSON reports, bootstrap analysis, or autotuning.

Timing uses `CLOCK_MONOTONIC_RAW` around the PolyBench kernel only, excluding
initialization, process launch and the original PolyBench cache flush.
O0–O3 use their actual Clang optimization and backend levels. HolyCC applies
its learned recipe to Clang O2 IR, then uses O3 backend code generation with
middle-end passes disabled. STOP is thus **O2 IR + O3 codegen**, not necessarily
an identical O2 executable. All variants use identical native-target and
strict floating-point flags; there is no fast-math or benchmark-source rewrite.

There are no runtime provenance, correctness, timeout, or installation checks.
Compiler/process failures propagate directly. Numerical regression checks live
in the opt-in tests instead. Evaluation covers the **training suite**, not
unseen-program generalization. Beating O2 and approaching O3 is the goal,
not a guaranteed result. Historical files retained under `results/` describe
the previous implementation; its old `dqn/model.zip` is not the new checkpoint.
Retrain before evaluating this implementation.

## Paper

Inspired by [MileStone, arXiv:2605.23435](https://arxiv.org/abs/2605.23435),
particularly §§4.2.1–4.2.2: program representations, replay-based DQN,
Bellman targets and periodic target-network updates. This lean implementation
uses measured LLVM recipe rewards and explicit IR features, not the paper's
GCN predictor, node annotations, energy objective, or database. It uses no PPO;
the paper's headline 45% improvement is not a DQN guarantee.

## Verification

```sh
PYTHONPATH=src uv run python -m unittest discover -s tests -v
PYTHONPATH=src HOLYCC_INTEGRATION=1 uv run python -m unittest discover -s tests -v
ruff check src/rlmoe.py tests
```

All 15 tests passed, including native LLVM compilation/execution. The native
test checks all 17 actions for 2mm/MINI against rounded O0 array dumps
(`atol=1e-2`, `rtol=1e-5`); this is not full-suite or full-precision proof.

A separate CUDA-trained, three-kernel MEDIUM **in-sample smoke run** achieved
1.334× geometric-mean speedup over O2 and 1.334× over O3, using fresh final
measurements (`results/smoke-medium.csv`). This is only GEMM, 3mm and
Floyd–Warshall, not an all-size/all-kernel result. Full training and the full
four-table evaluation have not been run for this implementation.
