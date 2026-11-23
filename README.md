# HolyCC

## Setup

Requires Python 3.10+, `uv`, LLVM 23, and the PolyBench/C tree at
`test/medium/polybench/polybench-c-4.2.1-beta`. The current configuration assumes
a local Raptor Lake CPU and CUDA GPU.

```sh
uv sync --locked
uv run holycc corpus
uv run holycc actions
```

## Train and evaluate

```sh
uv run holycc train
uv run holycc eval
```

To run the two-step O0 experiment in a fresh output directory:

```sh
uv run python - <<'PY'
from pathlib import Path
import rlmoe as r

out = Path("results/o0-pass-order/2-step")
r.train(r.training_args(out, seed_level=0, max_steps=2, timesteps=432))
r.evaluate(r.evaluation_args(out))
PY
```

Default evaluation reports SMALL, MEDIUM, and LARGE. Save the printed tables by
redirecting stdout to a file. Training artifacts include `model.zip` and
`manifest.json`; evaluation resume data is stored in `evaluation.partial.json`.

## Implementation details

Refer to [ARCHITECTURE.md](ARCHITECTURE.md) for implementation details.

## Paper

Inspired by [MileStone, arXiv:2605.23435](https://arxiv.org/abs/2605.23435), especially
its DQN discussion.
