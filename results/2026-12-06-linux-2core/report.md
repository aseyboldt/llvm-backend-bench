# Benchmark results: 2026-12-06-linux-2core

Machine: Intel(R) Xeon(R) Processor @ 2.30GHz (2 cores),
Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39, Python 3.13.18, 2026-12-06.

Versions: pytensor 3.4.0+157.g3a6f3fe06, pytensor-llvm 0.1.0, pymc
0+untagged.1.g2175bce, numba 0.68.1, jax 0.12.1, jaxlib 0.12.1, tfp-nightly
0.26.0.dev20261206, bridgestan 2.9.0, stanli 0.34.0, numpy 2.5.5.

## Summary

Geometric means over the 20 models every backend ran. *vs LLVM serial*: how many times
longer the backend takes than LLVM serial (above 1x: LLVM serial is faster), the
geometric mean of the per-model ratios and their range. *fastest on*: the number of
models where the backend has the fastest call.

| backend     | µs per call | vs LLVM serial (range) | compile s | vs LLVM serial | fastest on |
|:------------|------------:|-----------------------:|----------:|---------------:|-----------:|
| LLVM serial |        26.5 |                      – |     0.455 |              – |         19 |
| numba       |        59.1 |       2.2x (0.99x–54x) |      6.67 |            15x |          1 |
| JAX         |         228 |       8.6x (1.7x–103x) |      1.05 |           2.3x |          0 |
| Stan        |         157 |        5.9x (1.7x–27x) |      20.7 |            46x |          0 |
| stanli      |        93.9 |        3.5x (1.1x–12x) |    0.0266 |         0.059x |          0 |

## Time per log density + gradient (µs)

| model                 | LLVM serial | numba |  JAX |  Stan | stanli | fastest     |
|:----------------------|------------:|------:|-----:|------:|-------:|:------------|
| births_hsgp           |         292 |   288 |  672 |   570 |    330 | numba       |
| bym2_nyc              |          18 |  22.5 |  120 |   181 |   79.5 | LLVM serial |
| gmm_marginalized      |        19.2 |  56.4 |  144 |   409 |    110 | LLVM serial |
| irt_survey_zerosum    |         371 |  1081 | 2186 | 10007 |   4480 | LLVM serial |
| negbin_glm            |         194 |   325 |  385 |   325 |    226 | LLVM serial |
| pmf_movielens         |        2507 |  2549 | 4374 |  8959 |   6195 | LLVM serial |
| rugby                 |        1.15 |  2.27 |  119 |  15.4 |   8.58 | LLVM serial |
| sde_euler_maruyama    |        1.06 |  1.55 | 51.2 |    16 |   8.99 | LLVM serial |
| stochastic_volatility |        30.1 |  52.3 |  213 |   131 |   63.8 | LLVM serial |
| survival_piecewise    |         255 |   395 |  636 |  1590 |    789 | LLVM serial |
| arK                   |        1.23 |  2.92 |   91 |  9.47 |   8.22 | LLVM serial |
| diamonds              |        30.4 |  62.5 |  152 |  56.6 |   56.3 | LLVM serial |
| eight_schools_nc      |       0.757 |  1.04 | 9.29 |  7.81 |   8.14 | LLVM serial |
| election88            |         328 |   332 |  593 |   570 |    624 | LLVM serial |
| garch11               |        2.64 |   142 |  100 |  20.6 |     16 | LLVM serial |
| gp_pois_regr          |         3.5 |  8.57 |  126 |  11.3 |   13.5 | LLVM serial |
| hmm_example           |          15 |   150 |  177 |  47.8 |   18.2 | LLVM serial |
| horseshoe_prostate    |         374 |   541 | 1212 |  1608 |    991 | LLVM serial |
| irt_2pl               |        19.1 |    63 | 94.8 |   100 |   49.3 | LLVM serial |
| radon                 |        18.9 |  28.6 |  204 |   309 |   89.1 | LLVM serial |

## Compile time (s)

| model                 | LLVM serial | numba |   JAX | Stan |  stanli | fastest |
|:----------------------|------------:|------:|------:|-----:|--------:|:--------|
| births_hsgp           |        1.44 |  10.6 |  2.73 | 26.8 |  0.0364 | stanli  |
| bym2_nyc              |       0.294 |  3.11 |  0.74 | 24.1 |  0.0231 | stanli  |
| gmm_marginalized      |       0.491 |  14.8 |  1.28 | 19.9 |  0.0401 | stanli  |
| irt_survey_zerosum    |        9.18 |  84.5 |  5.77 | 39.1 |   0.151 | stanli  |
| negbin_glm            |       0.276 |  3.85 | 0.759 | 18.5 | 0.00956 | stanli  |
| pmf_movielens         |       0.294 |  4.05 | 0.566 | 17.5 |   0.149 | stanli  |
| rugby                 |        0.41 |  3.42 | 0.889 | 18.8 | 0.00728 | stanli  |
| sde_euler_maruyama    |       0.355 |  4.09 | 0.734 | 17.6 | 0.00808 | stanli  |
| stochastic_volatility |       0.366 |  7.95 |     1 | 21.1 |  0.0138 | stanli  |
| survival_piecewise    |       0.259 |  8.55 | 0.732 | 20.1 |    0.15 | stanli  |
| arK                   |       0.514 |  4.34 | 0.554 |   18 | 0.00578 | stanli  |
| diamonds              |       0.223 |  4.48 | 0.785 | 17.6 |   0.191 | stanli  |
| eight_schools_nc      |       0.175 |  1.63 | 0.872 | 17.8 | 0.00663 | stanli  |
| election88            |       0.519 |  6.13 |  1.79 | 23.1 |  0.0702 | stanli  |
| garch11               |       0.395 |  8.35 |  1.06 | 15.2 | 0.00988 | stanli  |
| gp_pois_regr          |       0.368 |  12.8 | 0.836 | 28.3 | 0.00953 | stanli  |
| hmm_example           |       0.721 |  29.5 |  1.43 | 21.6 | 0.00935 | stanli  |
| horseshoe_prostate    |       0.442 |  7.62 | 0.872 |   22 |   0.314 | stanli  |
| irt_2pl               |       0.361 |  4.02 | 0.936 | 19.1 | 0.00789 | stanli  |
| radon                 |       0.393 |  2.66 |  1.14 | 18.3 |  0.0329 | stanli  |

## Models and checks

*PyTensor*: largest relative difference of logp and gradient between LLVM serial and the
other PyTensor backends. *port*: difference between Stan's and PyMC's change of the log
density between two points (Jacobians left out). *stanli*: largest relative difference
of stanli's logp and gradient from BridgeStan's.

| model                 | source      | params | PyTensor |  port | stanli | notes                            |
|:----------------------|:------------|-------:|---------:|------:|-------:|:---------------------------------|
| births_hsgp           | catalogue   |     70 |    5e-14 | 1e-11 |  1e-14 | LLVM falls back to numba for Ive |
| bym2_nyc              | catalogue   |   3846 |    6e-15 |     0 |  2e-15 |                                  |
| gmm_marginalized      | catalogue   |      8 |    4e-14 | 6e-12 |  6e-16 |                                  |
| irt_survey_zerosum    | catalogue   |   2013 |    2e-12 | 1e-10 |  3e-13 |                                  |
| negbin_glm            | catalogue   |      5 |    2e-14 | 3e-10 |      0 |                                  |
| pmf_movielens         | catalogue   |  26250 |    9e-14 | 1e-08 |  1e-11 |                                  |
| rugby                 | catalogue   |     16 |    2e-15 | 5e-13 |  3e-16 |                                  |
| sde_euler_maruyama    | catalogue   |    202 |    8e-15 | 1e-11 |  8e-14 |                                  |
| stochastic_volatility | catalogue   |   2907 |    1e-13 | 1e-11 |      0 |                                  |
| survival_piecewise    | catalogue   |     22 |    6e-15 | 3e-10 |  5e-15 |                                  |
| arK                   | posteriordb |      7 |    1e-15 | 6e-14 |      0 |                                  |
| diamonds              | posteriordb |     26 |    8e-15 | 4e-12 |  3e-14 |                                  |
| eight_schools_nc      | posteriordb |     10 |    2e-16 | 2e-15 |  3e-16 |                                  |
| election88            | posteriordb |     90 |    5e-15 | 2e-09 |  8e-15 |                                  |
| garch11               | posteriordb |      4 |    1e-14 | 6e-14 |  5e-15 |                                  |
| gp_pois_regr          | posteriordb |     13 |    3e-08 | 8e-10 |      0 |                                  |
| hmm_example           | posteriordb |      4 |    7e-16 | 2e-13 |  2e-16 |                                  |
| horseshoe_prostate    | posteriordb |  11935 |    8e-12 | 9e-10 |  2e-15 |                                  |
| irt_2pl               | posteriordb |    144 |    5e-15 | 7e-11 |  1e-15 |                                  |
| radon                 | posteriordb |    777 |    6e-14 | 5e-11 |  3e-14 |                                  |
