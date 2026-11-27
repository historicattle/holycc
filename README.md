# HolyCC

Various transformations are applied to the IR used by a compiler, and the order and selection of these transformations, called transformation passes, are pre defined according to the optimization level selected (O1, O2, O3) in the compiler binary itself. But this ordering and selection is not ideal for “any” source program presented.

holycc attempts to fix this. We use LLVM which provides us with a well established pipeline of a frontend, a pass manager, and a backend (which generates the asm which then gets fed to the assembler and linker and loader).
We use a DQN (from sb3) to select a recipe (each recipe is a ordered set of some xyz passes) which transforms the input IR in _some_ useful way. The main objective is reduced runtime of the binary produced. Energy utilization is also a metric but it's optional at the moment.

## Building:

Download [PolyBench/C 4.2.1 beta](https://sourceforge.net/projects/polybench/files/polybench-c-4.2.1-beta.tar.gz/download)
and extract the archive into `test/medium/polybench/` inside the repository.
The extracted folder should be at `test/medium/polybench/polybench-c-4.2.1-beta/`.

```sh
uv sync --locked
uv run holycc train
uv run holycc eval
```

Training uses MINI through LARGE. The learned policy can apply up to two LLVM
recipes and may stop early. To evaluate the held-out kernels at EXTRALARGE,
run `uv run holycc eval --dataset EXTRALARGE`.

## Benchmarks:

These figures predate second-decision replay prefill.

For the SMALL dataset: holycc is slower than O3 by 0.54%, and faster than O2, O1, O0 by 8.70%, 43.86%, 87.56%.

MEDIUM: holycc is faster than O3, O2, O1, O0 by 25.21%, 24.75%, 58.55%, 89.74%.

LARGE: holycc is faster than O3, O2, O1, O0 by 16.63%, 7.40%, 40.02%, 79.90%. :))

## Additional info:

EXTRALARGE is opt-in for evaluation because it takes substantially longer.

For more project information, see [ARCHITECTURE.md](ARCHITECTURE.md).

The benchmarks are only calculated based on local runs, on my laptop.
Specs: i7-13620H, 4060 Mobile (8GB), 32GB RAM

Inspired by [MileStone (arXiv:2605.23435)](https://arxiv.org/abs/2605.23435) :)
