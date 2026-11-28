## Architecture

We can divide the project into:
(1) compiles a program and applies LLVM transformations to its IR.
(2) use a DQN to choose which transformation to apply.
(3) check whether the resulting program produces the expected output and measure runtime

Then compile a benchmark program (from polybench) into IR and extract features from it. These features describe the program to the DQN. During training, the transformed IRs are compiled and ran so that the model can learn from their measured performance. After training, for running evals, the model is used to select transformations for programs that were kept out of training, then check their outputs and measure their performance separately.
The "state" is the current IR, the transformations (transformation passes) applied, and the structure measurements calculated. When the DQN chooses a recipe, the compiler applies it and the environment uses the new measurements to calculate a reward.

## Dataset

The dataset is from PolyBench/C. Training defaults to MINI, SMALL, MEDIUM, and
LARGE. Evaluation defaults to three held-out kernels, `gemm`, `3mm`, and
`floyd-warshall`, at SMALL, MEDIUM, and LARGE, for nine cases total.
EXTRALARGE is also available in Polybench but it is an opt in right now (due to compute limitations i have locally :( ) and is excluded from training.

For each case, evals runs two warmup/core and records 15 rounds in total. Each round runs every variant once. The runtime reported for a case is the median of those 15 measurements.

## IR Transformations

We first use Clang to generate IR for the selected program and input size. After the DQN selects a recipe, LLVM applies its passes (using LLVM’s pass manager) and verifies IR. No more further middle end optimization are done during this step.
If `STOP` is chosen, it ends optimization and keeps the IR as it is. If STOP is chosen immediately, the sequence will be empty and no transformations would be applied, it would be compiled as is.

### Action Space

The DQN has 24 actions. It can choose one of 23 LLVM recipes or STOP (See recipes.py for the full list with the exact passes which each recipe applies). Training and inference allow up to two actions.

### Recipes

1. Loop interchange.
2. Unrolls loops with a maximum count of four.
3. Unrolls loops with a maximum count of eight.
4. Tries loop vectorization with a vector width of four and an interleave factor of one.
5. Tries loop vectorization with a vector width of four and an interleave factor of two.
6. Tries loop vectorization with a vector width of eight and an interleave factor of one.
7. Tries loop vectorization with a vector width of eight and an interleave factor of two.
8. SLP
9. Unroll and jam with a count of two.
10. Distribute a loop before vectorizing it.
11. Moves loop invariant calculations outside the loop (using memory SSA)
12. the GVN pass.
13. The NewGVN pass.
14. SROA, instcombine, SCCP, ADCE, and simplifycfg
15. Aggressive Instcombine, instcombine, jump threading and simplifycfg
16. SSA memory cleanup
17. SSA loop vectorization
18. SSA loop interchange
19. SSA loop unrolling
20. SSA loop canonicalization
21. Loop then SLP vectorization
22. Unroll and LICM cleanup
23. `default<O3>`

## Program Representation

The IR is converted into a feature vector, by extracting "features". The vector has 288 values: 64 for opcode counts, 64 counts for vector ops, 32 structural measurements(like number of intrinsics, returns, calls, etc), and 128 neighboring opcode pairs(bigram). (See states.py for implementation/complete list)
We use Stable-Baselines3 (SB3) for DQN . The reward is runtime improvement of the binary.

During training, we run each executable once as a warmup and then get median of the next five runs. For binary size, we measure the complete linked executable, including the harness and executable format overhead(i only used ELF and not PE since i only use a linux machine).

## Limitations

`max_steps` is set to 2, so 2 recipes _can_ be applied. `max_steps` can be increased according to how much your compute allows.

Shorter runtimes (like for the `MINI`, `SMALL` datasets) are difficult to measure accurately since there might be some noise that cause misreadings. The CPU time does not measure energy directly (it uses the number of instructions as a sort of proxy to measure energy, I used this method since and not actually measuring the power it took was because I wasn't able to configure RAPL(Running Average Power Limit) to run properly on my machine). I test on only my machine, so the same choices may perform differently elsewhere.

Also since this was supposed to be run only on my machine I made some assumptions like hardcoding some CPU specs to optimize it for my machine. This means that the results may differ if the same is ran on another PC, but it doesnt mean that my results were in any way altered or interfered with.

## Benchmark results

### SMALL

|        | Runtime (s) | codeSize (bytes) |
| ------ | ----------: | ---------------: |
| O0     | 0.002556463 |          14216.0 |
| O1     | 0.000641639 |          14138.7 |
| O2     | 0.000343445 |          16752.5 |
| O3     | 0.000325523 |          16752.5 |
| HolyCC | 0.000344894 |          16774.5 |

### MEDIUM

|        | Runtime (s) | codeSize (bytes) |
| ------ | ----------: | ---------------: |
| O0     | 0.079967578 |          14216.0 |
| O1     | 0.020597290 |          14138.7 |
| O2     | 0.010816118 |          16752.5 |
| O3     | 0.010782753 |          16752.5 |
| HolyCC | 0.009580729 |          16774.5 |

### LARGE

|        |  Runtime (s) | codeSize (bytes) |
| ------ | -----------: | ---------------: |
| O0     | 12.347079556 |          14216.0 |
| O1     |  4.042208913 |          14138.7 |
| O2     |  2.658494559 |          16752.5 |
| O3     |  3.018770203 |          16752.5 |
| HolyCC |  2.838320412 |          16774.5 |

### EXTRALARGE

|        |  Runtime (s) | codeSize (bytes) |
| ------ | -----------: | ---------------: |
| O0     | 87.443265941 |          14216.0 |
| O1     | 40.883529152 |          14138.7 |
| O2     | 38.088135710 |          16752.5 |
| O3     | 35.276506116 |          16752.5 |
| HolyCC | 37.624272716 |          16774.5 |

Positive value is a runtime reduction.

| Dataset    |  vs O3 |  vs O2 |  vs O1 |  vs O0 |
| ---------- | -----: | -----: | -----: | -----: |
| SMALL      | -5.95% | -0.42% | 46.25% | 86.51% |
| MEDIUM     | 11.15% | 11.42% | 53.49% | 88.02% |
| LARGE      |  5.98% | -6.76% | 29.78% | 77.01% |
| EXTRALARGE | -6.66% |  1.22% |  7.97% | 56.97% |
