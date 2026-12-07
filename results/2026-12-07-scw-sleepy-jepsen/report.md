# Benchmark results: 2026-12-07-scw-sleepy-jepsen

Machine: AMD EPYC 9555P 64-Core Processor (2 cores),
Linux-7.0.0-38-generic-x86_64-with-glibc2.43, Python 3.13.18, 2026-12-07.

Versions: pytensor 0+untagged.32500.g3a6f3fe, pytensor-llvm 0.1.0, pymc
6.4.0+37.g2175bce56, numba 0.68.1, jax 0.12.1, jaxlib 0.12.1, tfp-nightly
0.26.0.dev20261207, bridgestan 2.9.0, stanli 0.34.0, numpy 2.5.5.

## Summary

Geometric means over the 20 models every backend ran. *vs LLVM serial*: how many times
longer the backend takes than LLVM serial (above 1x: LLVM serial is faster), the
geometric mean of the per-model ratios and their range. *fastest on*: the number of
models where the backend has the fastest call.

| backend       | µs per call | vs LLVM serial (range) | compile s | vs LLVM serial | fastest on |
|:--------------|------------:|-----------------------:|----------:|---------------:|-----------:|
| LLVM serial   |        16.5 |                      – |     0.283 |              – |         11 |
| LLVM parallel |        18.8 |      1.1x (0.96x–2.1x) |     0.283 |             1x |          7 |
| numba         |        36.3 |       2.2x (0.87x–52x) |      3.49 |            12x |          1 |
| JAX           |        65.7 |         4x (0.93x–22x) |     0.627 |           2.2x |          0 |
| JAX serial    |        62.2 |       3.8x (0.93x–17x) |     0.691 |           2.4x |          1 |
| Stan          |        84.8 |        5.1x (1.2x–23x) |      11.2 |            40x |          0 |
| stanli        |        53.7 |        3.2x (1.2x–10x) |    0.0168 |         0.059x |          0 |

## Time per log density + gradient (µs)

| model                 | LLVM serial | LLVM parallel | numba |  JAX | JAX serial | Stan | stanli | fastest       |
|:----------------------|------------:|--------------:|------:|-----:|-----------:|-----:|-------:|:--------------|
| births_hsgp           |        85.6 |          82.3 |   105 |  157 |        127 |  250 |    139 | LLVM parallel |
| bym2_nyc              |        12.5 |          12.6 |  17.1 | 40.9 |       34.4 |  117 |     42 | LLVM serial   |
| gmm_marginalized      |        8.15 |          8.12 |  35.5 | 28.4 |       24.9 |  191 |   83.9 | LLVM parallel |
| irt_survey_zerosum    |         289 |           412 |   453 |  950 |        865 | 5202 |   1690 | LLVM serial   |
| negbin_glm            |         157 |           156 |   179 |  147 |        146 |  189 |    189 | JAX serial    |
| pmf_movielens         |        1178 |          1219 |  1028 | 2063 |       2622 | 7403 |   5088 | numba         |
| rugby                 |        1.26 |          1.26 |  1.97 | 12.2 |       16.4 | 7.24 |   5.62 | LLVM parallel |
| sde_euler_maruyama    |       0.781 |         0.769 |  1.26 | 9.28 |       13.5 | 7.82 |   5.23 | LLVM parallel |
| stochastic_volatility |        17.2 |          26.6 |  32.1 | 81.4 |       65.6 | 68.4 |   46.9 | LLVM serial   |
| survival_piecewise    |         168 |           230 |   261 |  355 |        342 |  665 |    448 | LLVM serial   |
| arK                   |        1.18 |          1.19 |  1.73 | 9.17 |         14 | 5.34 |   5.07 | LLVM serial   |
| diamonds              |        18.1 |          18.8 |  22.4 | 41.9 |       37.8 | 33.4 |   35.4 | LLVM serial   |
| eight_schools_nc      |       0.567 |         0.566 |  0.78 | 5.74 |       5.75 | 5.02 |   4.41 | LLVM parallel |
| election88            |         139 |           139 |   246 |  222 |        173 |  311 |    226 | LLVM serial   |
| garch11               |        2.32 |          4.96 |   120 | 50.1 |       25.3 | 13.4 |   13.1 | LLVM serial   |
| gp_pois_regr          |        1.98 |          1.97 |  4.73 | 15.5 |       14.2 | 7.61 |   6.36 | LLVM parallel |
| hmm_example           |        8.76 |          16.3 |   109 | 28.2 |       24.8 | 29.9 |   10.8 | LLVM serial   |
| horseshoe_prostate    |         121 |           130 |   224 |  540 |        488 |  488 |    278 | LLVM serial   |
| irt_2pl               |          15 |          15.2 |  47.7 | 25.6 |       23.2 |   56 |   30.7 | LLVM serial   |
| radon                 |        13.7 |          13.6 |  29.7 | 88.3 |       78.1 |  151 |     58 | LLVM parallel |

## Compile time (s)

| model                 | LLVM serial | LLVM parallel | numba |   JAX | JAX serial | Stan |  stanli | fastest |
|:----------------------|------------:|--------------:|------:|------:|-----------:|-----:|--------:|:--------|
| births_hsgp           |       0.799 |         0.785 |  5.37 |  2.05 |       2.38 | 13.8 |  0.0278 | stanli  |
| bym2_nyc              |       0.209 |         0.207 |   1.7 | 0.503 |      0.581 | 10.7 |   0.011 | stanli  |
| gmm_marginalized      |        0.29 |         0.291 |  6.95 | 0.677 |      0.772 | 11.4 |  0.0254 | stanli  |
| irt_survey_zerosum    |        6.05 |          6.02 |  41.6 |  3.69 |       4.16 | 19.9 |  0.0875 | stanli  |
| negbin_glm            |       0.196 |         0.195 |  2.09 | 0.563 |      0.637 |   10 | 0.00771 | stanli  |
| pmf_movielens         |       0.175 |         0.173 |  1.82 | 0.372 |      0.395 | 9.46 |    0.11 | stanli  |
| rugby                 |       0.223 |          0.22 |  1.91 | 0.491 |      0.529 | 10.9 | 0.00539 | stanli  |
| sde_euler_maruyama    |       0.179 |          0.19 |  2.39 | 0.482 |      0.506 | 9.49 | 0.00479 | stanli  |
| stochastic_volatility |       0.287 |         0.284 |  3.92 |   0.6 |      0.653 | 9.66 | 0.00714 | stanli  |
| survival_piecewise    |       0.162 |         0.162 |  4.98 | 0.484 |      0.543 | 11.4 |  0.0522 | stanli  |
| arK                   |       0.276 |         0.274 |  2.17 | 0.407 |      0.431 | 9.42 | 0.00494 | stanli  |
| diamonds              |       0.153 |         0.153 |  2.17 | 0.367 |      0.395 | 9.89 |   0.101 | stanli  |
| eight_schools_nc      |      0.0957 |        0.0931 | 0.846 | 0.316 |      0.315 | 9.63 | 0.00459 | stanli  |
| election88            |       0.373 |         0.375 |  3.44 | 0.933 |       1.01 | 12.1 |  0.0399 | stanli  |
| garch11               |       0.256 |         0.257 |   4.2 | 0.594 |      0.664 | 8.82 | 0.00733 | stanli  |
| gp_pois_regr          |       0.257 |         0.256 |  7.67 | 0.626 |      0.712 | 15.1 | 0.00501 | stanli  |
| hmm_example           |       0.417 |         0.431 |  14.1 | 0.726 |      0.829 | 12.1 | 0.00503 | stanli  |
| horseshoe_prostate    |       0.298 |         0.295 |  4.02 | 0.614 |      0.706 | 12.6 |   0.223 | stanli  |
| irt_2pl               |       0.236 |         0.229 |  2.26 | 0.676 |      0.739 | 11.3 | 0.00612 | stanli  |
| radon                 |       0.199 |         0.205 |  1.43 | 0.476 |      0.524 | 10.6 |  0.0241 | stanli  |

## Models and checks

*PyTensor*: largest relative difference of logp and gradient between LLVM serial and the
other PyTensor backends. *port*: difference between Stan's and PyMC's change of the log
density between two points (Jacobians left out). *stanli*: largest relative difference
of stanli's logp and gradient from BridgeStan's.

| model                 | source      | params | PyTensor |  port | stanli | notes                            |
|:----------------------|:------------|-------:|---------:|------:|-------:|:---------------------------------|
| births_hsgp           | catalogue   |     70 |    6e-14 | 9e-12 |  1e-14 | LLVM falls back to numba for Ive |
| bym2_nyc              | catalogue   |   3846 |    6e-15 | 9e-10 |  2e-15 |                                  |
| gmm_marginalized      | catalogue   |      8 |    6e-14 | 1e-12 |  6e-16 |                                  |
| irt_survey_zerosum    | catalogue   |   2013 |    1e-12 | 1e-10 |  3e-13 |                                  |
| negbin_glm            | catalogue   |      5 |    2e-14 | 3e-10 |      0 |                                  |
| pmf_movielens         | catalogue   |  26250 |    9e-14 | 6e-09 |  1e-11 |                                  |
| rugby                 | catalogue   |     16 |    2e-15 | 3e-13 |  3e-16 |                                  |
| sde_euler_maruyama    | catalogue   |    202 |    8e-15 | 1e-11 |  8e-14 |                                  |
| stochastic_volatility | catalogue   |   2907 |    1e-13 | 5e-12 |      0 |                                  |
| survival_piecewise    | catalogue   |     22 |    6e-15 | 3e-10 |  5e-15 |                                  |
| arK                   | posteriordb |      7 |    1e-15 | 6e-14 |      0 |                                  |
| diamonds              | posteriordb |     26 |    8e-15 | 5e-12 |  3e-14 |                                  |
| eight_schools_nc      | posteriordb |     10 |    2e-16 | 2e-15 |  3e-16 |                                  |
| election88            | posteriordb |     90 |    5e-15 | 2e-09 |  8e-15 |                                  |
| garch11               | posteriordb |      4 |    1e-14 | 6e-14 |  5e-15 |                                  |
| gp_pois_regr          | posteriordb |     13 |    1e-07 | 2e-10 |      0 |                                  |
| hmm_example           | posteriordb |      4 |    5e-16 | 2e-13 |  2e-16 |                                  |
| horseshoe_prostate    | posteriordb |  11935 |    8e-12 | 9e-10 |  2e-15 |                                  |
| irt_2pl               | posteriordb |    144 |    5e-15 | 7e-11 |  1e-15 |                                  |
| radon                 | posteriordb |    777 |    6e-14 | 3e-11 |  3e-14 |                                  |
