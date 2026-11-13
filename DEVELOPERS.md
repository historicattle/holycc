# `rlmoe.py`: implementation and execution model

## 1. Purpose and data flow

HolyCC learns which LLVM optimization recipes improve native PolyBench execution.
The learning algorithm is DQN: a network estimates the return of each compiler
action from the current program representation. It does not predict runtime
directly; rewards come from executing compiled programs.

```text
PolyBench source + input-size macro
    → Clang IR → static features → training-only normalization
    → exhaustive first-action measurements → replay buffer
    → one-step replay fitting or online multi-step DQN → checkpoint
    → greedy policy rollout → optional measured candidate selection
    → output-array comparison → independent final measurements → summaries
```

All implementation layers reside in `src/rlmoe.py`. The representation is an
explicit IR feature vector, not a learned graph embedding. Actions apply global
LLVM pass pipelines, not directives attached to individual graph nodes.

## 2. Corpus and ownership

The canonical source tree is
`test/medium/polybench/polybench-c-4.2.1-beta`. `corpus()` selects C files whose
stem matches their containing directory, excluding utility sources and alternate
copies such as `Nussinov.orig.c`.

There are 30 kernels and four active input sizes: MINI, SMALL, MEDIUM and LARGE.
EXTRALARGE is excluded. A **case** is one kernel/size pair. `choose_split()` excludes `gemm`,
`3mm` and `floyd-warshall` from training at every size. Consequently, training
contains 27 × 4 = 108 cases. Holdouts cannot contribute normalization statistics,
first-action labels or online training transitions. One policy is shared across
kernels and sizes; the input-size indicator conditions its decisions.

The main records are:

| Record | Contents |
|---|---|
| `Program` | Kernel name, source path and PolyBench utility directory |
| `Recipe` | Stable action name, LLVM pass pipeline and associated compiler flags |
| `Settings` | Episode horizon, measurement parameters and objective coefficients |
| `State` | Current IR path, executable path, measured metrics and ordered recipe indices |

## 3. Native compilation

### Baselines and HolyCC

`Backend.initial_ir()` invokes Clang at the requested optimization level with
the selected dataset macro. `Backend.transform()` applies a recipe using `opt`.
`Backend.build()` lowers IR and links it with a common, separately compiled O2
PolyBench harness.

| Variant | Middle-end input | Backend optimization |
|---|---|---|
| O0–O3 | Clang IR produced at the corresponding level | Corresponding O0–O3 level |
| HolyCC | Selected seed IR followed by the chosen recipes | O3 |
| STOP from the initial state | Selected seed IR without added passes | O3 |

Lowering uses Clang with LLVM middle-end passes disabled. This prevents code
generation from silently running another optimization pipeline. STOP is therefore
**seed IR with O3 code generation**, not necessarily its ordinary Clang baseline.
The reference experiment uses O2 seeds; the alternative uses O0. O0 seed emission
disables `optnone` and removes frontend-generated `noinline` attributes so LLVM
passes can optimize it. Its instruction body is not preoptimized or promoted to
SSA by an extra cleanup pipeline. Explicit O0 baseline compilation retains the
ordinary attributes. Seed selection is stored in `Settings` and restored for
inference, correctness and final executable construction.

Applying `opt`'s O3 pipeline to either seed is distinct from compiling the source
directly with Clang O3.

Every variant targets Raptor Lake with identical tuning, no fast-math, FP
contraction enabled within normal compiler semantics, and no LTO. Benchmark
arithmetic and dataset initialization are not rewritten by HolyCC.

`opt` verifies transformations. Custom recipes retain a 3× IR-growth bound;
the standard `default<O3>` recipe has an 8× bound because legitimate LLVM
unrolling can exceed 3× (notably 3mm/SMALL). For O2 seeds, the reference is the
smaller of the initial and preceding IR sizes. For O0 seeds, the bound uses the
larger of the O0 seed and same-input Clang O3 IR sizes. This allows normal
LLVM unrolling without rejecting the O3 recipe merely because O0 loops are compact;
the O3 reference contributes only a size bound, never the agent's starting IR. Backend metadata associates each IR with its kernel, dataset and
array-dump mode; incompatible inputs cannot be linked accidentally.

### Action numbering

The environment exposes 17 actions. Action zero terminates the episode; actions
1–16 select `RECIPES[action - 1]`.

| Action | Transformation |
|---|---|
| 0 | STOP |
| 1 | LLVM O3 pipeline |
| 2 | Loop interchange |
| 3–4 | Bounded unrolling, maximum counts 4 and 8 |
| 5–8 | Vector widths 4/8 crossed with interleave factors 1/2 |
| 9 | SLP vectorization and vector cleanup |
| 10 | Unroll-and-jam, count 2 |
| 11 | Loop distribution followed by vectorization |
| 12 | LICM |
| 13 | GVN hoisting, sinking and cleanup |
| 14 | NewGVN and scalar cleanup |
| 15 | SROA, combination, constant propagation and dead-code cleanup |
| 16 | Aggressive combination, jump threading and CFG cleanup |

Stored sequences use **zero-based recipe indices**, excluding STOP. Thus `()`
means no added passes and `(0,)` means the O3 recipe. Sequence order is significant;
recipes can be composed and repeated.

### Lifetime and failures

Each backend owns a disposable workspace. Artifact names come from a local
counter; `_inputs` tracks provenance, not reusable compilation results.
`release()` removes the previous episode's artifacts while retaining the common
harness input. There is no persistent compiler, timing or transition cache.

Subprocess stdout and stderr are captured separately. Nonzero exits become
`BuildError` or `MeasurementError`. The 3,600-second timeout covers the **entire
spawned process**, including executable initialization, not only the measured
kernel. A timeout kills its process group.

## 4. Measurements and numerical semantics

`_patched_harness()` modifies a generated copy of `polybench.c`:

- Kernel elapsed time uses `CLOCK_MONOTONIC_RAW`.
- Kernel CPU time uses `getrusage(RUSAGE_SELF)` user plus system seconds.
- Initialization, allocation, PolyBench cache flushing and array dumping remain
  outside the kernel timer.

Each sample contains `time`, `energy` and `wall`. Here `energy` is **CPU seconds,
not joules**. It has microsecond resolution and includes timer-boundary overhead.
`wall` measures the complete executable invocation, including process launch and
initialization, but not compilation.

`Backend.measure()` discards one warmup and takes five fresh samples by default.
Median kernel time and CPU time become the state metrics. `size` is the complete
linked executable's file size, including the harness and ELF overhead; it is
not IR size or the executable text section alone.

Malformed, nonfinite or nonpositive kernel times are rejected. Zero CPU time is
accepted as resolution-limited, not interpreted as zero energy consumption.

`Backend.check()` separately compiles array-dump variants at the same input
size. O0 is the reference for O1–O3 and the full selected HolyCC composition.
Array names, order and lengths must agree. Integer tokens compare exactly;
floating-point tokens use `atol=1e-2`, `rtol=1e-5`, with nonfinite values rejected.
These are comparisons of PolyBench's rounded printed arrays, not full-precision
internal state.

## 5. Program representation

`extract_ir_features()` parses instruction lines inside function definitions.
Globals, declarations, attributes and metadata are not mistaken for instructions.
Tail-call prefixes and block labels with predecessor comments are recognized.

The static representation has 288 dimensions:

| Component | Dimensions | Meaning |
|---|---:|---|
| Opcode histogram | 64 | Instruction frequencies |
| Vector-opcode histogram | 64 | Opcode frequencies for vector instructions |
| Structural statistics | 32 | Functions, blocks, approximate CFG edges/backedges, memory operations, constants, calls and vector structure |
| Opcode bigrams | 128 | CRC32-bucketed adjacent opcode pairs within blocks |

These are structural approximations, not complete control/data-flow graphs.
Counts receive `log1p` compression and become read-only `float32` arrays.

`normalization()` fits the mean and standard deviation on seed-level and O3 IR
from all training cases: 27 × 4 × 2 = 216 feature vectors. Standard deviations below
0.1 are replaced by 1. The normalized features are `(features - mean) / std`.

The complete observation has 316 dimensions:

- 288 normalized static features.
- 16 recipe-use counts divided by the episode horizon.
- 4 input-size indicators.
- 8 context values: accepted-sequence progress, log runtime ratio, log CPU-time
  ratio, log size ratio, size weight, energy weight, energy target and the initial
  `log1p` instruction count.

Ratios refer to the episode's initial executable. CPU ratios use a small floor
to remain finite at timer resolution limits. The complete observation is clipped
to `[-8, 8]` and represented as `float32`.

## 6. Environment, objective and reward

`RLMOEEnv` implements the Gymnasium transition interface. Reset selects a case
from a seeded shuffled traversal, discards old artifacts, builds the selected-seed
starting executable and measures it. Accepted actions transform the current IR,
build a new executable, measure it and append the recipe index to `State.sequence`.

Let `T`, `B` and `E` denote kernel time, binary bytes and CPU seconds. Subscript
zero denotes the initial state. The minimized cost is:

```text
C(s) = log(T / T0)
     + ws * log(B / B0)
     + we * max(0, E / E0 - Etarget)
```

Runtime is always active. Size and CPU-budget weights default to zero. The CPU
term penalizes exceeding an upper budget; being below the target is not penalized.
A positive CPU weight requires a nonzero reference CPU measurement.

```text
accepted-action reward = clip(10 * (C(previous) - C(next) - 0.002), -10, 10)
STOP reward            = 0
rejected-action reward = -10, with immediate termination
```

With gamma 1, unclipped accepted rewards telescope into the negative final cost
plus accumulated action penalties. Clipping limits outliers. STOP adds no delayed
terminal bonus, and the small action cost discourages unnecessary passes.

An episode ends on STOP, rejection or its decision limit. The default horizon
is one: contextual recipe selection. Longer horizons learn ordered compositions
with nonterminal transitions. Objective coefficients are fixed per checkpoint;
including them in the observation does not by itself train arbitrary preference
generalization.

Expected compiler/measurement failures leave the state unchanged and terminate
with a penalty. Failure to obtain the initial reference state propagates instead:
there is no valid baseline from which to calculate a reward.

## 7. DQN and the two training phases

The online Q-network is a 316 → 256 → 256 → 17 ReLU MLP. Stable-Baselines3 supplies
DQN replay, target-network synchronization, epsilon-greedy collection and Huber
TD loss. The Bellman target is:

```text
y = reward + gamma * (1 - done) * max_a Q_target(next_state, a)
```

Terminal transitions do not bootstrap. At the default one-decision horizon this
target reduces to the measured reward; longer episodes use successor-state values.

The main learning parameters are replay capacity 50,000, batch 128, learning rate
`3e-4`, gamma 1 and gradient-norm clipping at 10. Training mode depends on the horizon:

- **One-step default:** the complete first-action replay covers the entire action
  space. `fit_replay()` performs 20,000 gradient updates without further compiler
  executions. Targets are terminal measured rewards; the target network is copied
  every 250 updates. This is contextual DQN, equivalent to action-value regression
  for terminal transitions, not a persistent measurement cache.
- **Multi-step:** fresh online interactions remain necessary to explore compositions.
  Exploration decreases from 1.0 to 0.05 over the first 70% of 20,000 transitions;
  learning starts after 128 transitions. Target synchronization has nominal interval
  250, rounded by SB3 to 248 transitions with four vector environments.

The reward's clipping can collapse large O0-to-optimized gains to the same target.
Starting from O0 is therefore an experiment, not a guaranteed improvement.

### First-action grid

Before optimization begins, `first_action_grid()` measures every initial action
for every training case: 108 × 17 = 1,836 unique transitions. Each case shares
one measured starting state. Its 16 candidate recipes are compiled concurrently,
then measured sequentially on that worker. Every action starts from the same IR;
this phase does not enumerate compositions.

For longer horizons, successful first actions enter replay as nonterminal
transitions. Workers return observations, successor observations, actions, rewards,
termination flags and measurement details. `add_grid_replay()` restores canonical
case order and packs transitions into vectorized replay rows. Incomplete rows in
smaller experiments repeat real entries; the default 1,836-entry grid needs no
padding. The manifest distinguishes padding from unique measured transitions.
Ownership rotates by `(kernel_index + size_index) % worker_count`, giving each
worker a mix of sizes instead of assigning all LARGE cases to one worker.

**DQN optimization begins only after the entire first-action grid completes.**
A completed case or input size in this phase is not a trained model. Saved label
files are measurement records, not resumable learner checkpoints.

### Online collection and updates

For a multi-step horizon, the four environments then collect fresh compiler
transitions using the evolving policy. Each actor independently traverses the full training-case set; only the
initial grid is sharded. One vector step supplies four transitions.

`gradient_steps=-1` makes SB3 perform one gradient update per collected transition
after learning starts, rather than one update per vector step. The 20,000-transition
budget is global, not per worker. CUDA executes the learner with fused Adam and
TF32-enabled matrix multiplication. Native benchmark programs remain CPU code.

## 8. Process and CPU layout

`make_training_env()` creates isolated backends through `SubprocVecEnv` using
`forkserver`; actor processes do not share the learner's CUDA context.

| Work | Placement |
|---|---|
| Four benchmark actors | Logical CPUs 2, 4, 6, 8: four distinct P-cores |
| Their SMT siblings | CPUs 3, 5, 7, 9 excluded from application work |
| Compilation and learner coordination | CPUs 0, 1, 10–15: remaining P-cores/SMT threads and E-cores |
| DQN tensor operations | RTX 4060 |
| Final measurements | Concurrent paired rounds on CPUs 2, 4, 6, 8; optional serial reference on CPU 4 |

Normalization uses eight compiler jobs. Each actor can prepare two recipes
concurrently. Compilation completes before that actor measures its prepared
candidates, although another actor may still be compiling. BLAS/OpenMP and Torch
CPU thread counts are restricted to avoid nested oversubscription.

The vectorized online collector is synchronous: slow actors can limit throughput.
Parallel benchmarks also share memory bandwidth, last-level cache and turbo power.
They accelerate label collection but do not make an individual kernel multithreaded
or guarantee a proportional speedup. Actor processes are closed and the parent's
CPU affinity restored before training returns and evaluation begins.

## 9. Inference and candidate selection

`load_agent()` restores weights, objective settings and normalization.
`q_ranking()` orders actions by descending Q-value, breaking ties stably.

For a one-decision policy, `policy_rollout()` needs only initial IR features and
size context; initial metric ratios are known to be one. No candidate execution
is needed to choose the action. Multi-step rollout measures the initial state and
accepted prefixes to construct observations for subsequent decisions.
`sequence_binary()` later rebuilds the complete chosen sequence from fresh seed IR.

Optional `tune()` performs bounded, DQN-guided measured selection. Candidate order
starts with the complete policy sequence, STOP and the O3 recipe, followed by
unique single-recipe candidates ranked from the initial observation. It does not
exhaustively search arbitrary compositions.

Candidates are scored with the same objective, using separate tuning samples.
An improvement below `log(1.02)` over STOP selects STOP instead. A rejected policy
composition aborts selection rather than being hidden behind a fallback. If tuning
changes the recipe, final measurements also include the original DQN-only policy.
Tuning samples never become final performance samples.

## 10. Final measurement, statistics and persistence

`evaluate()` reconstructs the selected programs, verifies output arrays and builds
real O0/O1/O2/O3/HolyCC binaries. Final variant compilation is parallelized.
`parallel_interleaved()` runs up to four rounds concurrently, one per P-core.
Every variant in a round executes sequentially on that round's assigned core,
with randomized variant order. The protocol retains 15 recorded rounds per
variant and performs two warmups per participating core. Results are appended
only after an entire concurrent wave succeeds; a failed wave contributes no
partial samples. Each recorded sample includes its core and wave index.

This measures concurrent-load performance: shared cache, memory bandwidth and
turbo limits differ from isolated single-core execution. It accelerates the
measurement campaign without changing model weights or parallelizing the kernels.
`interleaved()` retains the isolated, serial-round protocol. Protocol/core settings
are part of the request signature, so serial and concurrent samples cannot be
silently combined. A failed selected or DQN-only array check remains visible and
invalidates correctness-qualified claims.

`summarize()` reports ratios of per-case medians, not medians of roundwise ratios.
Its 2,000-draw paired bootstrap resamples whole concurrent waves jointly across
variants and metrics within a case, independently across cases. This preserves
within-wave dependence; the default 15 rounds provide only four independent
clusters. The last wave can be smaller, and bootstrap draws retain its actual
size without inventing samples. Serial measurements retain round-level paired
resampling. Aggregates average log
speedups across sizes within each kernel, then across kernels with equal weight.
The intervals describe timing variability on this fixed suite, not generalization
to arbitrary programs. Undefined CPU-time ratios remain unavailable; cases or
bootstrap draws are not silently discarded.

`table()` presents each dataset's geometric mean of median runtimes and linked
binary sizes; concurrent runtime headers identify the loaded condition.
`write_report()` stores raw samples and detailed summaries as JSON, CSV and Markdown.
Parallel CSV adds CPU-core and wave columns, and Markdown explicitly distinguishes
loaded timing from isolated latency. Compilation, selection, correctness and measurement costs are
separate; summed parallel work durations can exceed elapsed wall time.

Training persistence consists of:

- `model.zip`: network/target parameters, optimizer and SB3 learner state; not the
  replay buffer or temporary executables.
- `manifest.json`: schema, recipes, objective settings, normalization, corpus and
  implementation fingerprints, seed level, model hash, worker layout, training mode,
  budget units and actual learning counts.
- Worker label files and combined `labels.json`: measured initial-action outcomes,
  raw accepted measurements and explicit failures; never loaded to skip work.

Fingerprints cover the implementation, Clang/opt binaries, native flags, reference
core and corpus sources/local headers/utilities. Incompatible checkpoints are
rejected rather than silently interpreted with new features or actions. A single
reviewed v4 source revision is compatible with the evaluation-only corrections;
all non-source fingerprint fields, model hash, schema, recipes and network
input/output dimensions must still match. The original checkpoint and training
manifest are not rewritten. Evaluation reports record both source hashes and
the compatibility reason.

Evaluation persistence is independent of training replay. Atomic JSON replacement
stores completed cases plus an active case's selected sequences, tuning details,
correctness and complete timing rounds or concurrent waves. A request signature
binds progress to the model, backend, selected cases, timing protocol and core
assignments. Completed cases are
skipped. For an active case with missing rounds, resumption rebuilds executables,
repeats warmups and retains completed rounds/waves without reselecting recipes.
Per-case/per-round seeds preserve randomized order across restarts. Existing
completed reports are not overwritten.
