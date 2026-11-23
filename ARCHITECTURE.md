# Introduction

Various transformations are applied to the IR used by a compiler, and the order and selection of these transformations, called transformation passes, are pre defined according to the optimization level selected (O1, O2, O3) in the compiler binary itself. But this ordering and selection is not ideal for “any” source program presented.

For this project we will use LLVM which is a compiler infrastructure. This provides us with a well established pipeline of a frontend, a pass manager, and a backend (which generates the asm which then gets fed to the assembler and linker and loader).
We use a DQN to select useful LLVM transformations from an explicit program representation. The main objective is reduced runtime of the binary produced. Energy utilization is also a metric but it's optional.

## 2. Architecture

We can divide the project into:
(1) compiles a program and applies LLVM transformations to its IR.
(2) use a DQN to choose which transformation to apply.
(3) check whether the resulting program produces the expected output and measure runtime

Then compile a benchmark program (from polybench) into IR and extract features from it. These features describe the program to the DQN. During training, I compile and run the transformed programs so that the model can learn from their measured performance. After training, we use the model to select transformations for programs that were kept out of training, then check their outputs and measure their performance separately.
At any point, the state describes the current IR, the transformations already applied, and the measurements taken so far. When the DQN chooses a recipe, the compiler applies it and the environment uses the new measurements to calculate a reward.

## 3. Dataset

The dataset is from PolyBench/C. For inference, we use the 5 unseen programs at SMALL, MEDIUM, and LARGE each. This is like the test / train split. EXTRALARGE is excluded since it was very compute heavy and the process repeatedly errored out when i was trying to run it locally.

During inference, I run each program 6 times. First one is a warmup and then I take the median of the next 5 runs.

## 4. IR Transformations

We first use Clang to generate IR for the selected program and input size. After the DQN selects a recipe, LLVM applies its passes (using llvm’s pass manager) and verifies IR. We disable further middle end optimization during this step. For comparison, the ordinary O0, O1, O2, and O3 versions each use their corresponding middle end and backend levels.
The DQN can also choose STOP. This ends optimization and keeps the IR as it is. If STOP is chosen immediately, the binary is built from the starting IR using O3 code generation. This may differ from compiling the source directly at the same starting level. Similarly, applying LLVM's O3 passes to existing IR can produce a different result from compiling the source directly at O3.

### Action Space

The DQN has 23 choices/actions: 22 recipes and STOP. Each recipe is a fixed set of LLVM passes. In a run, the model chooses one recipe or stops (We can also configure the inference so that it applies more than 1 recipe, but this would be very compute intensive hence i choose the first option). The order matters because one transformation can change what a later transformation is able to do (They cannot be reordered simply)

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
14. Breaks suitable aggregates into scalars, propagates constants, combines instructions, and removes dead code.
15. Applies more aggressive instruction combination and jump threading, which simplifies branches when their outcomes can be determined.
16. SSA memory cleanup
17. SSA loop vectorization
18. SSA loop interchange
19. SSA loop unrolling
20. SSA loop canonicalization
21. Loop then SLP vectorization
22. Unroll and LICM cleanup

## 5. Program Representation

The IR is made into a feature vector. It has 288 values: 64 opcode counts, 64 counts for vector ops, 32 structural measurements, and 128 neighboring opcode pairs(bigram).
We use Stable-Baselines3 (SB3) for DQN and connect it to our compiler environment. Actions apply 1 of those 22 LLVM recipes, and rewards are runtime improvements of the binary.

During training, we run each executable once as a warmup and then record five runs. We use the median runtime and CPU time to describe its performance. For binary size, we measure the complete linked executable, including the harness and executable format overhead(i only used EF and not PE since i only use a linux machine).

## 6. Limitations

By default, we choose one recipe, so the model does not learn how several transformations work together. Longer sequences require more compilation and execution(My local machine took 9 hours and errors out when I included the extralarge dataset, so I decided to exclude this and also to choose one one recipe instead of a sequence of recipes). Its choices are also limited by the fixed recipes and compact IR representation.

Short runtimes are difficult to measure accurately. The CPU time does not measure energy directly (it uses the number of instructions as a sort of proxy to measure energy, I used this method since and not actually measuring the power it took was because I wasn't able to configure RAPL(Running Average Power Limit) to run properly on my machine). I test on only my machine, so the same choices may perform differently elsewhere.

Also since this was supposed to be run only on my machine I made some assumptions like hardcoding some CPU specs to optimize it for my machine. This means that the results may differ if the same is ran on another PC, but it doesnt mean that my results were in any way altered or interfered with.

## 7. Result

### SMALL

|        | Runtime (s) | codeSize (bytes) |
| ------ | ----------: | ---------------: |
| O0     | 0.002627394 |          13984.0 |
| O1     | 0.000582267 |          13909.3 |
| O2     | 0.000358054 |          16522.0 |
| O3     | 0.000325140 |          16522.0 |
| holycc | 0.000326910 |          16597.7 |

### MEDIUM

|        | Runtime (s) | codeSize (bytes) |
| ------ | ----------: | ---------------: |
| O0     | 0.066455921 |          13984.0 |
| O1     | 0.016441954 |          13909.3 |
| O2     | 0.009057989 |          16522.0 |
| O3     | 0.009112904 |          16522.0 |
| holycc | 0.006815910 |          16597.7 |

### LARGE

|        |  Runtime (s) | codeSize (bytes) |
| ------ | -----------: | ---------------: |
| O0     | 10.851167371 |          13984.0 |
| O1     |  3.636359298 |          13909.3 |
| O2     |  2.355359673 |          15159.5 |
| O3     |  2.616157423 |          15159.5 |
| holycc |  2.181157880 |          16597.7 |

Runtime _reduction_ is (higher is better :) :

| Dataset |  vs O3 |  vs O2 |  vs O1 |  vs O0 |
| ------- | -----: | -----: | -----: | -----: |
| SMALL   | -0.54% |  8.70% | 43.86% | 87.56% |
| MEDIUM  | 25.21% | 24.75% | 58.55% | 89.74% |
| LARGE   | 16.63% |  7.40% | 40.02% | 79.90% |

For SMALL: Holycc is slower than O3 by 0.54%, and faster than O2, O1, O0 by 8.70%, 43.86%, 87.56%.

For MEDIUM: Holycc is faster than O3, O2, O1, O0 by 25.21%, 24.75%, 58.55%, 89.74%.

For LARGE: Holycc is faster than O3, O2, O1, O0 by 16.63%, 7.40%, 40.02%, 79.90%.
