# HolyCC

Native LLVM 23 recipe selection using **DQN only**. All application code is in
`src/rlmoe.py`; `DEVELOPERS.md` explains its architecture and numerical semantics.

```sh
uv sync --locked
uv run holycc corpus
uv run holycc actions
uv run holycc train
uv run holycc eval
```

The CLI has only these four commands. This is a local Raptor Lake / RTX 4060
project with a fixed PolyBench tree at
`test/medium/polybench/polybench-c-4.2.1-beta`. No compiler or measurement cache
is used, and tools/corpus locations are assumed rather than probed.

## Data and objective

**EXTRALARGE is excluded.** Training uses all 27 non-held-out kernels at MINI,
SMALL, MEDIUM and LARGE: 108 cases. `gemm`, `3mm` and `floyd-warshall` are held
out at every size, including normalization and first-action profiling. Copies
of the corpus and `Nussinov.orig.c` do not count as extra programs.

The 322-input state combines opcode/vector histograms, structural statistics,
opcode bigrams, recipe counts, four size indicators and objective/progress context.
Normalization uses seed-level and O3 IR from training kernels only.

```text
cost = log(time / initial_time)
     + size_weight * log(binary_bytes / initial_binary_bytes)
     + energy_weight * max(0, cpu_seconds / initial_cpu_seconds - energy_target)
reward = clip(10 * (previous_cost - next_cost - 0.002), -10, 10)
STOP reward = 0
```

Size/energy weights default to zero. Energy is kernel user+system **CPU seconds,
not joules**. The objective is runtime by default. Compiler failures, invalid
measurements and rejected IR growth terminate an action with a penalty rather
than inventing a successful transition.

## Training without redundant profiling

The first-action grid measures STOP and all 22 recipes for every case: 2,484
unique transitions. Each case shares its freshly measured starting state;
its action measurements and compilation are fresh. Five recorded runs follow
one warmup for each executable.

For the default **one-decision horizon**, this grid already covers every action.
DQN therefore performs **20,000 replay gradient updates**, without re-executing
20,000 already-profiled decisions. This is terminal contextual DQN: Bellman targets
reduce to measured rewards. Measured transitions stay in memory; no label-report
files or persistent measurement caches are written. Network fitting begins only
after the complete grid is available.

Actual multi-step phase ordering remains available with `max_steps > 1`.
That mode uses fresh online interactions to explore ordered compositions;
`gradient_steps=-1` preserves one update per collected transition after learning
starts. One-step online collection also remains available explicitly.

Both modes default to a 256×256 MLP, learning rate `3e-4`, replay capacity 50,000,
batch 128, gamma 1, Huber loss and gradient clipping at 10. The learner uses CUDA,
fused Adam and TF32-enabled matrix products. The initial grid is real program
execution, not GPU work; its runtime still depends on the kernel/input size.

Four independent profiling actors use logical CPUs **2, 4, 6, 8**: four distinct
P-cores. Their SMT siblings remain idle. Compilers and learner coordination use
CPUs **0, 1, 10–15**, the remaining P-cores/SMT threads and E-cores. Normalization
uses eight compiler jobs; each actor can prepare two recipes concurrently.
Case ownership rotates across kernels and sizes so all LARGE cases cannot land
on one worker. Shared cache, bandwidth and turbo contention can make training
labels noisier. Training actors close before evaluation begins; the model is not
modified by the evaluation protocol.

The process timeout is one hour, including executable initialization. Generated
artifacts are discarded between episodes. Per-process cost counters, worker
telemetry and per-action progress spam are omitted.

## O2-seeded and O0-seeded experiments

On branch `maxstep2`, training defaults to Clang O0 IR rather
than the reference O2 seed. The O0 experiment emits unoptimized Clang IR,
disables `optnone`, and removes frontend-generated `noinline` attributes so `opt`
can actually transform it. No extra SSA/scalar cleanup pipeline is applied before
the agent acts. Ordinary O0 baselines retain normal O0 attributes.

O0's compact loops can expand substantially under LLVM's O3 unrolling. Its IR
size bound is calibrated against same-input Clang O3 IR, used only as a bound:
the agent still starts from O0. O2 uses an input-relative bound. All selectable
recipes use the 3× limit. Seed level is recorded in the checkpoint manifest and reused for rollout,
numerical checks and final binary construction.

Starting from O0 exposes basic cleanup work that an O2 seed has already done.
It may be slower and need different recipes; large gains can also saturate the
clipped reward. It is not automatically better than starting at O2.

Run the fresh four-size experiment with:

```sh
PYTHONPATH=src uv run python -u scripts/benchmark_o0.py
```

It trains on MINI/SMALL/MEDIUM/LARGE (108 training cases) and evaluates all
four sizes on the three held-out kernels (12 cases), using the existing
15-round concurrent evaluation and numerical checks. The action set uses only
explicit pass lists; Clang O0–O3 remain benchmark baselines. The model uses two
256-wide hidden layers. The two-step run pre-fills the first-action grid, then
collects a pilot budget of 432 online transitions. At inference it can STOP or
choose a second recipe using the transformed IR and measured intermediate state;
this intermediate profiling adds selection cost not included in final kernel
runtime. Use `--budget` to change the number of online transitions and `--out`
to choose a fresh artifact directory instead of `results/o0-pass-order/2-step/`.

The new recipes use ordering ideas from LLVM's
[`PassBuilderPipelines.cpp`](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Passes/PassBuilderPipelines.cpp),
not its full pipeline. LLVM simplifies and hoists before rotation to reduce
header duplication, and revisits LICM after rotation to exploit the new loop
shape. It runs loop vectorization before more aggressive CFG cleanup and SLP;
CFG cleanup can expose larger blocks for SLP. Late unrolling targets loop
backedge overhead and instruction-level parallelism, and exposes redundancies
for cleanup. These are stage dependencies and heuristics, not proof that O3
has the best ordering for any particular kernel. The new actions isolate loop
canonicalization, loop-to-SLP vectorization, and unrolling with cleanup so the
policy can test these stages separately. The previous 16-recipe O0 run remains in `results/o0-mini-large/`.
Older checkpoints cannot be loaded against the expanded action schema; their
saved benchmark tables are retained. In the new output directories,
`status.json` tracks progress and the background run redirects stdout to
`tables.txt` and stderr to `run.log`. The runner refuses to overwrite a model.

## Measurement and evaluation

Default evaluation prints three compact tables: SMALL, MEDIUM and LARGE. Rows
are O0, O1, O2, O3 and holycc; columns are runtime and codeSize. Each table covers
the three held-out kernels. Runtime is geometric-mean per-kernel median seconds;
codeSize is geometric-mean linked executable bytes, not text-section bytes.

O0–O3 use genuine matching Clang middle-end/backend levels. HolyCC transforms
the selected seed and always uses O3 backend code generation with middle-end
passes disabled. STOP is thus seed IR plus O3 codegen, not an ordinary Clang
baseline. Every variant uses identical native-target and strict FP flags.

Kernel `CLOCK_MONOTONIC_RAW` timing excludes launch, initialization and cache
flushing. Fast evaluation runs up to four independent rounds concurrently on
CPUs 2, 4, 6 and 8. All variants within a round run sequentially on the same core,
with randomized order. It retains 15 total recorded rounds per variant and two
warmups per participating core; it does not make any binary multithreaded.
Compilation of final variants is parallel; array checking remains unchanged.

**These are concurrent-load timings, not isolated single-core latency.** The
compact columns are named `runtime` and `codeSize`. For an isolated reference, use the internal
`evaluation_args(..., eval_cores=(4,))` path. Results from the two protocols must
not be silently mixed. The prior serial partial results remain archived separately.

Complete same-size array dumps are checked against O0 with `atol=1e-2`,
`rtol=1e-5`, and exact integer comparisons. These are rounded dumps, not
full-precision internal arrays. Failed numerical checks prevent printing final
performance tables.

Evaluation prints only compact tables, which can be captured as TXT. Raw samples,
selected compositions, correctness results and CPU-core/wave assignments remain
in the resume checkpoint. Concurrent rounds are committed in complete
waves. Detailed reports, DQN-only timing ablations and bootstrap confidence
intervals are no longer generated.
Optional bounded DQN-guided autotuning uses separate selection measurements.
Atomic complete-round/wave evaluation checkpoints support compatible resume without
retuning saved choices. This is evaluation resume, not training resume.

## Artifacts and internal configuration

`model.zip` contains the learned policy/target and optimizer state.
`manifest.json` records seed level, normalization, training mode, actual update
and online-transition counts, corpus/tool fingerprints and worker layout.
Grid transitions feed replay directly without separate label JSON exports.
Final evaluation output is the compact table text. JSON remains necessary
for training artifacts and atomic `evaluation.partial.json` resume checkpoints;
no final JSON/CSV/Markdown reports are generated. Existing reports are retained.

`training_args` accepts objective weights, `seed_level`, `max_steps`, `timesteps`,
`worker_cores`, `compile_jobs`, `device` and `offline_one_step`. The budget means
gradient updates in contextual mode and environment transitions in online mode;
the manifest identifies the unit. `evaluation_args` supports heldout/train/all
splits, candidate budgets, `eval_cores` and explicit compatible resume without
expanding the CLI. Core assignments and timing protocol are included in resume
signatures, preventing reuse of serial samples as concurrent measurements.

## Paper and verification

Inspired by [MileStone, arXiv:2605.23435](https://arxiv.org/abs/2605.23435), especially
its DQN discussion. HolyCC uses measured LLVM recipe rewards and explicit IR
features, not its graph predictor, node annotations or PPO implementation.

```sh
PYTHONPATH=src uv run python -m unittest discover -s tests -v
PYTHONPATH=src HOLYCC_INTEGRATION=1 uv run python -m unittest discover -s tests -v
ruff check src/rlmoe.py tests
```

The restored original suite and additional regressions cover sequential DQN,
objectives, split isolation, reporting/resume, four-core profiling, budgets,
finite-grid fitting, O0 seed preparation and checkpoint/evaluation consistency.
Native checks compare recipe output arrays and retain pre-simplification O2 IR
goldens. These are regression evidence, not a guarantee of an O2/O3 runtime win.
