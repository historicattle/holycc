# HolyCC

Native LLVM 23 optimization using **DQN only**. All application code lives in
`src/rlmoe.py`; the CLI still has only four commands:

```sh
uv sync --locked
uv run holycc corpus
uv run holycc actions
uv run holycc train
uv run holycc eval
```

This is a local Raptor Lake / RTX 4060 project. The fixed corpus is
`test/medium/polybench/polybench-c-4.2.1-beta`. Compiler and measurement caches
remain removed. Installed tools and the corpus location are assumed, not probed.

## Restored functionality

- Sequential LLVM phase ordering: ordered compositions, STOP, nonterminal
  transitions, replay, Bellman bootstrapping and periodic target-network updates.
- Runtime, linked-binary size and CPU-time-proxy budget objectives.
- Kernel-grouped train/holdout splits, with no normalization or replay leakage.
- DQN-guided fixed-budget autotuning, separate final measurements and DQN-only
  ablations when the tuned recipe differs.
- Paired bootstrap confidence intervals, detailed Markdown/JSON/CSV reports,
  compilation/selection/checking/measurement costs and checkpoint manifests.
- Atomic round checkpoints and explicit evaluation resume, without repeating
  completed rounds, retuning or rechecking saved selections.
- Numerical checks on the complete selected compositions, measurement parsing,
  process timeouts, IR-growth rejection and explicit failed-action rewards.

The latter checks are retained with the restored regression suite: invalid or
incorrect transformations must not be counted as performance improvements.
There are still no doctor, cache, prefill, split or warmup CLI options.

## Training and objectives

All five sizes are used: **MINI, SMALL, MEDIUM, LARGE, EXTRALARGE**. Copies of
the corpus and `Nussinov.orig.c` are not additional programs. Restoring holdout
isolation means **27 training kernels × 5 sizes**, with `gemm`, `3mm` and
`floyd-warshall` excluded from training and normalization at every size.

The state retains the original 317 inputs: opcode/vector histograms, structural
statistics, opcode bigrams, recipe counts, input size, progress and objective
context. Normalization includes O2 and O3 IR from training kernels only.

The default remains the pre-simplification **one-decision** setting, for a
comparable baseline; `max_steps=3` enables actual sequential phase ordering.
The DQN uses Stable-Baselines3, a 256×256 MLP, learning rate `3e-4`, replay
capacity 50,000, batch 128, gamma 1, target update interval 250 decisions
(rounded to vector-rollout granularity),
epsilon 1 → 0.05, and 20,000 fresh online decisions. The exhaustive first-action
grid initializes replay. A case shares its measured O2-seeded starting state
across that grid; transformations and action measurements are always fresh.

```text
cost = log(time / initial_time)
     + size_weight * log(binary_bytes / initial_binary_bytes)
     + energy_weight * max(0, cpu_seconds / initial_cpu_seconds - energy_target)
reward = clip(10 * (previous_cost - next_cost - 0.002), -10, 10)
STOP reward = 0
```

Size/energy weights default to zero: the default objective is runtime. Energy
is kernel user+system **CPU seconds, not joules**. No energy-hardware access is
needed. The DQN runs on CUDA with fused Adam and TF32-enabled matrix products;
CPU inference avoids tiny GPU transfers. Training now uses **four independent
workers on physical P-cores (logical CPUs 2, 4, 6 and 8)**, with their SMT
siblings 3, 5, 7 and 9 left idle. Each worker times one executable at a time,
but the workers run concurrently. Normalization uses eight compiler jobs,
and each training worker can compile two recipes concurrently. Compilation
and learner coordination use CPUs 0, 1, 10–15: the remaining two P-cores
(including their SMT threads) and four E-cores. They stay off the benchmark
cores and their SMT siblings.

DQN still receives 20,000 total online transitions, not 20,000 per worker.
Gradient steps scale with transitions (`gradient_steps=-1`), preserving one
learning update per transition after learning starts; the target-network and
exploration schedules also count total transitions. Incomplete first-action replay rows
repeat real replay entries to fill the last four-environment row; this is
recorded as `replay_padding`, never fabricated as a measurement.

Parallel training measurements can compete for shared cache, memory bandwidth
and turbo power. **Final evaluation remains serial on CPU 4**, after the
training workers have exited. There is no claim that parallel labels are as
quiet as serial labels or that throughput doubles on every kernel. Generated
build files are discarded between episodes; there is no persistent build,
timing, correctness or transition cache.

`train` saves `model.zip`, `manifest.json` and first-action `labels.json` under
`results/`. Existing checkpoints are not silently overwritten. Without caches,
fresh online training on the full-size corpus can take many hours or days.
The per-process timeout is **3,600 seconds (one hour)** for both training and
evaluation, including EXTRALARGE executions; it was increased from 120 seconds.
Per-action and per-worker online-episode progress goes to stderr;
`labels-worker-0.json` through `labels-worker-3.json` retain completed first-action
cases before the combined `labels.json` is ready. The manifest records worker
cores/PIDs, compiler configuration and actual transition/update counts.
Summed compiler/benchmark work times can exceed elapsed wall time with workers.

## Evaluation and output

Default `eval` evaluates the three held-out kernels and prints exactly four
compact tables: SMALL, MEDIUM, LARGE, EXTRALARGE. Each table has rows
O0, O1, O2, O3, holycc and columns runtime and codeSize. Runtime is the geometric
mean of per-kernel median seconds; codeSize is geometric-mean linked executable
bytes. Final measurements use 15 fresh randomized, interleaved rounds after
two warmups. Detailed reporting goes to `results/evaluation.{json,csv,md}`.

Reports include 2,000-draw paired bootstrap intervals with equal kernel weight
and equal size weight within each kernel. They describe timing variability on
the fixed suite, not uncertainty over arbitrary programs. Failed correctness
cases remain visible rather than being discarded from performance summaries.

All variants use the same native target and strict floating-point flags.
O0–O3 use real matching Clang optimization/codegen levels. HolyCC transforms O2
IR and uses O3 backend code generation with the middle end disabled. STOP is
O2 IR + O3 codegen, not necessarily a byte-identical O2 executable. Kernel
`CLOCK_MONOTONIC_RAW` timing excludes initialization, launch and cache flushing.
Array checks use PolyBench's rounded dumps, not full-precision internal arrays.

## Versioned runs and internal configuration

Keep the CLI small; configure experiments through the Python entry points:

```python
import rlmoe as r

out = r.RESULTS / "v2"
r.train(r.training_args(out))  # reference defaults; max_steps=3 enables compositions
r.evaluate(r.evaluation_args(
    out, datasets=("SMALL", "MEDIUM", "LARGE"),
))  # search_budget=8 enables separate DQN-guided autotuning
```

`training_args` also accepts `size_weight`, `energy_weight`, `energy_target`,
`timesteps`, `runs`, `device`, `worker_cores`, and `compile_jobs`. Set
`worker_cores=(4,)` for a serial training comparison. `evaluation_args` accepts `split` (`heldout`,
`train`, `all`), `programs`, `search_budget`, `tune_repeats`, `min_gain`, and
`resume`. A budget of zero means greedy DQN only. Other budgets include the
policy composition, STOP, LLVM O3, then Q-ranked candidates; tuning timings
are never reused as final samples. Changed evaluation requests or checkpoints
cannot reuse incompatible progress.

To resume an interrupted evaluation, repeat the exact request with
`resume=True`; the `.partial.json` file retains complete rounds. Historical
results and the lean revision's measurements are not results for this restored
implementation. Neither the old model nor `model.pt` is a compatible checkpoint.
Beating O2 / matching O3 remains a benchmark goal, not a guaranteed outcome.

## Paper and verification

Inspired by [MileStone, arXiv:2605.23435](https://arxiv.org/abs/2605.23435),
particularly §§4.2.1–4.2.2. This implementation uses measured LLVM recipe rewards
and explicit IR features, not the paper's graph predictor or node annotations.
There is no PPO; the paper's headline improvement is not a DQN guarantee.

```sh
PYTHONPATH=src uv run python -m unittest discover -s tests -v
PYTHONPATH=src HOLYCC_INTEGRATION=1 uv run python -m unittest discover -s tests -v
ruff check src/rlmoe.py tests
```

All **95 tests passed**, including native LLVM, four-worker training and CUDA updates. The original
65-test suite is restored and adapted to the single-file layout,
four-command CLI and no-cache semantics. Added tests cover nonterminal DQN
updates, real CPU/CUDA training, ordered policy rollout, autotuning, split
isolation, resume ordering, failed ablations and compact stdout tables. Parallel
regressions cover disjoint case sharding, actual compiler overlap, replay
packing, equal learning budgets, CPU affinity restoration and worker cleanup.
Native tests check every recipe's 2mm/MINI arrays against O0. Golden IR hashes
from the pre-simplification backend verify O0–O3, every recipe and an ordered
composition on this machine's LLVM 23.1.5. These are regression checks, not proof
that a newly trained policy preserves full-suite runtime performance.
