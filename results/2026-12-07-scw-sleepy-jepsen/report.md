# Benchmark results: 2026-12-07-scw-sleepy-jepsen

Machine: AMD EPYC 9555P 64-Core Processor (2 cores),
Linux-7.0.0-38-generic-x86_64-with-glibc2.43, Python 3.13.18, 2026-12-07.

Versions: pytensor 0+untagged.32500.g3a6f3fe, pytensor-llvm 0.1.0, pymc
6.4.0+37.g2175bce56, numba 0.68.1, jax 0.12.1, jaxlib 0.12.1, tfp-nightly
0.26.0.dev20261206, bridgestan 2.9.0, stanli 0.34.0, numpy 2.5.5.

## Summary

Geometric means over the 40 models every backend ran. *vs LLVM serial*: how many times
longer the backend takes than LLVM serial (above 1x: LLVM serial is faster), the
geometric mean of the per-model ratios and their range. *fastest on*: the number of
models where the backend has the fastest call.

| backend       | µs per call | vs LLVM serial (range) | compile s | vs LLVM serial | fastest on |
|:--------------|------------:|-----------------------:|----------:|---------------:|-----------:|
| LLVM serial   |        27.7 |                      – |     0.384 |              – |         22 |
| LLVM parallel |        31.6 |      1.1x (0.91x–2.6x) |     0.382 |             1x |         14 |
| numba         |        59.7 |       2.2x (0.86x–53x) |      5.52 |            14x |          1 |
| JAX           |         112 |       4.1x (0.93x–29x) |     0.786 |             2x |          0 |
| JAX serial    |        93.2 |       3.4x (0.91x–17x) |     0.867 |           2.3x |          2 |
| Stan          |         132 |        4.8x (1.2x–23x) |      12.9 |            33x |          0 |
| stanli        |        83.1 |         3x (0.87x–10x) |    0.0182 |         0.047x |          1 |

## Time per log density + gradient (µs)

| model                        | LLVM serial | LLVM parallel | numba |   JAX | JAX serial |  Stan | stanli | fastest       |
|:-----------------------------|------------:|--------------:|------:|------:|-----------:|------:|-------:|:--------------|
| births_hsgp                  |        76.1 |          79.8 |   106 |   159 |        128 |   250 |    138 | LLVM serial   |
| bym2_nyc                     |        12.7 |          12.5 |  16.9 |  40.9 |       34.6 |   116 |   42.8 | LLVM parallel |
| dependent_density_regression |         122 |           120 |   156 |   182 |        112 |   601 |    350 | JAX serial    |
| factor_analysis              |        1.65 |          4.23 |  3.56 |  19.6 |       17.8 |  23.9 |   11.6 | LLVM serial   |
| gmm_marginalized             |        8.17 |          8.23 |  35.8 |  28.5 |         25 |   190 |   84.6 | LLVM serial   |
| gp_log_gaussian_cox          |         229 |           249 |   436 |   594 |        372 |   555 |    229 | LLVM serial   |
| gp_mauna_loa                 |       16787 |         16750 | 49825 | 48752 |      43859 | 54013 |  34458 | LLVM parallel |
| hsgp_hierarchical            |        16.4 |          16.5 |  19.4 |   112 |       61.6 |   118 |   72.5 | LLVM serial   |
| irt_survey_zerosum           |         292 |           414 |   459 |   962 |        866 |  5054 |   1676 | LLVM serial   |
| item_response_nba            |         267 |           266 |   682 |   577 |        312 |   878 |    773 | LLVM parallel |
| malaria_hsgp                 |        17.8 |            18 |  23.7 |  78.4 |       62.9 |  84.1 |   50.7 | LLVM serial   |
| mixed_logit                  |        44.4 |          59.7 |   121 |   149 |        133 |   519 |    264 | LLVM serial   |
| negbin_glm                   |         157 |           156 |   177 |   146 |        146 |   189 |    188 | JAX serial    |
| pmf_movielens                |        1193 |          1215 |  1026 |  2050 |       2466 |  7408 |   5097 | numba         |
| rugby                        |        1.26 |          1.26 |  1.93 |  12.5 |       16.4 |  7.36 |   5.62 | LLVM serial   |
| sde_euler_maruyama           |       0.786 |         0.764 |  1.28 |  9.07 |       13.6 |  8.03 |   5.17 | LLVM parallel |
| social_network               |        4.67 |          4.72 |  11.2 |  64.4 |       36.8 |  24.9 |   14.1 | LLVM serial   |
| stochastic_volatility        |        17.2 |          26.8 |  32.4 |  80.2 |       65.9 |  68.1 |   46.8 | LLVM serial   |
| survival_piecewise           |         168 |           230 |   250 |   373 |        335 |   665 |    448 | LLVM serial   |
| var_hierarchical             |        9.75 |          9.89 |  76.6 |   287 |        156 |  49.7 |   30.6 | LLVM serial   |
| accel_gp                     |        2.06 |          2.08 |  4.25 |  16.7 |       18.1 |    13 |   8.47 | LLVM serial   |
| arK                          |        1.26 |          1.21 |  1.69 |  9.23 |       13.9 |  5.34 |   5.04 | LLVM parallel |
| covid19imperial              |         353 |           466 |   637 |   406 |        321 |   414 |    308 | stanli        |
| diamonds                     |        18.8 |          17.2 |  22.1 |  41.9 |       38.6 |  32.3 |   34.5 | LLVM parallel |
| eight_schools_nc             |       0.584 |         0.574 | 0.772 |  5.73 |       5.61 |  4.99 |   4.39 | LLVM parallel |
| election88                   |         139 |           138 |   246 |   223 |        174 |   310 |    228 | LLVM parallel |
| garch11                      |        2.28 |             5 |   120 |  50.8 |       26.6 |  13.5 |   13.1 | LLVM serial   |
| gp_pois_regr                 |        1.97 |          1.96 |  4.83 |  15.5 |       14.3 |  7.57 |   6.25 | LLVM parallel |
| grsm_irt                     |        24.5 |          36.4 |  87.5 |   160 |        109 |   115 |    101 | LLVM serial   |
| hier_2pl                     |         166 |           165 |   472 |   288 |        257 |   540 |    305 | LLVM parallel |
| hierarchical_gp              |        13.9 |          13.8 |  25.8 |    93 |       71.1 |  41.1 |   21.4 | LLVM parallel |
| hmm_example                  |        8.81 |          16.9 |   107 |  28.4 |       24.8 |  29.7 |   10.7 | LLVM serial   |
| horseshoe_prostate           |         127 |           130 |   224 |   539 |        488 |   483 |    277 | LLVM serial   |
| irt_2pl                      |          15 |          15.1 |    48 |  25.3 |       23.4 |  55.5 |   30.7 | LLVM serial   |
| kronecker_gp                 |         103 |           103 |   142 |   209 |        131 |   300 |    232 | LLVM parallel |
| lda_pride_prejudice          |        1196 |          1240 |  1912 |  2054 |       1474 |  2053 |   1202 | LLVM serial   |
| multi_occupancy              |         7.9 |          15.8 |  23.3 |  64.8 |       37.3 |  49.4 |   44.5 | LLVM serial   |
| nn_mnist100                  |        53.3 |          53.4 |  60.1 |   128 |        108 |   244 |    205 | LLVM serial   |
| prophet                      |         8.3 |          8.21 |  16.5 |  30.4 |         29 |  75.9 |   37.8 | LLVM parallel |
| radon                        |        13.6 |          13.6 |  29.7 |  87.4 |       79.4 |   152 |   56.9 | LLVM parallel |

## Compile time (s)

| model                        | LLVM serial | LLVM parallel | numba |   JAX | JAX serial | Stan |  stanli | fastest |
|:-----------------------------|------------:|--------------:|------:|------:|-----------:|-----:|--------:|:--------|
| births_hsgp                  |       0.779 |         0.776 |   5.3 |   2.8 |       2.41 | 13.9 |  0.0266 | stanli  |
| bym2_nyc                     |       0.211 |         0.207 |  1.69 | 0.508 |      0.574 | 10.7 |  0.0117 | stanli  |
| dependent_density_regression |       0.413 |         0.416 |  8.86 |  0.83 |       0.94 | 14.6 | 0.00868 | stanli  |
| factor_analysis              |       0.246 |         0.248 |   6.4 | 0.534 |      0.571 | 12.9 | 0.00628 | stanli  |
| gmm_marginalized             |       0.292 |         0.289 |  6.95 | 0.668 |      0.767 | 11.4 |  0.0252 | stanli  |
| gp_log_gaussian_cox          |       0.437 |         0.437 |  8.75 | 0.985 |       1.17 | 14.6 |  0.0063 | stanli  |
| gp_mauna_loa                 |       0.903 |         0.912 |  11.4 |     2 |       2.24 | 17.4 |   0.304 | stanli  |
| hsgp_hierarchical            |       0.492 |         0.495 |  8.57 |  1.03 |       1.15 | 16.4 |  0.0141 | stanli  |
| irt_survey_zerosum           |        6.04 |          6.03 |  41.5 |  3.67 |       4.15 | 20.2 |  0.0867 | stanli  |
| item_response_nba            |       0.225 |         0.227 |  1.73 | 0.605 |      0.658 |   10 |  0.0389 | stanli  |
| malaria_hsgp                 |       0.256 |         0.252 |  3.25 | 0.736 |      0.812 | 12.7 |  0.0209 | stanli  |
| mixed_logit                  |       0.429 |         0.433 |  9.53 | 0.722 |      0.816 | 11.3 |  0.0303 | stanli  |
| negbin_glm                   |       0.193 |         0.193 |   2.1 | 0.557 |      0.631 |   10 | 0.00771 | stanli  |
| pmf_movielens                |       0.179 |         0.175 |  1.82 | 0.373 |      0.379 | 9.51 |    0.11 | stanli  |
| rugby                        |       0.225 |         0.223 |  1.97 | 0.484 |      0.535 | 10.8 | 0.00547 | stanli  |
| sde_euler_maruyama           |       0.177 |         0.178 |  2.24 | 0.476 |      0.508 | 9.53 | 0.00494 | stanli  |
| social_network               |       0.404 |         0.404 |  8.19 | 0.744 |      0.834 | 14.8 | 0.00613 | stanli  |
| stochastic_volatility        |       0.288 |         0.284 |  3.85 | 0.591 |      0.639 | 9.63 | 0.00707 | stanli  |
| survival_piecewise           |       0.182 |         0.162 |  4.99 | 0.489 |      0.544 | 11.3 |  0.0527 | stanli  |
| var_hierarchical             |        5.63 |          5.64 |  39.2 |  4.85 |        5.4 | 18.9 |  0.0115 | stanli  |
| accel_gp                     |       0.286 |         0.282 |  3.23 | 0.681 |      0.768 | 11.3 |  0.0112 | stanli  |
| arK                          |       0.276 |         0.275 |  2.17 | 0.407 |      0.422 | 9.49 | 0.00489 | stanli  |
| covid19imperial              |        0.89 |         0.896 |  21.9 |  1.64 |       1.89 | 15.9 |   0.139 | stanli  |
| diamonds                     |       0.154 |         0.157 |  2.18 | 0.367 |      0.388 | 10.3 |   0.103 | stanli  |
| eight_schools_nc             |         0.1 |        0.0919 | 0.857 |  0.33 |      0.316 | 9.55 | 0.00465 | stanli  |
| election88                   |       0.376 |          0.37 |  3.46 | 0.944 |          1 | 12.1 |  0.0407 | stanli  |
| garch11                      |       0.245 |         0.254 |  4.24 | 0.581 |      0.656 | 8.83 | 0.00731 | stanli  |
| gp_pois_regr                 |       0.256 |         0.256 |  7.61 | 0.623 |      0.705 | 15.3 | 0.00485 | stanli  |
| grsm_irt                     |        0.36 |         0.368 |  6.29 | 0.682 |      0.785 | 15.9 |  0.0102 | stanli  |
| hier_2pl                     |       0.445 |         0.447 |  14.3 |  1.02 |       1.14 | 15.4 |  0.0273 | stanli  |
| hierarchical_gp              |       0.969 |         0.965 |  15.3 |  1.63 |       1.91 | 22.3 |  0.0125 | stanli  |
| hmm_example                  |       0.417 |          0.43 |    14 |  0.73 |      0.823 | 12.2 | 0.00499 | stanli  |
| horseshoe_prostate           |       0.296 |         0.299 |  4.01 | 0.616 |      0.695 | 12.6 |   0.221 | stanli  |
| irt_2pl                      |       0.228 |         0.229 |  2.21 | 0.661 |      0.725 | 11.3 | 0.00596 | stanli  |
| kronecker_gp                 |       0.807 |         0.815 |  13.3 |  1.03 |       1.16 |   22 |  0.0115 | stanli  |
| lda_pride_prejudice          |       0.987 |         0.971 |  11.9 | 0.907 |       1.07 |   11 |   0.055 | stanli  |
| multi_occupancy              |        0.73 |         0.734 |  16.9 |  1.48 |       1.73 |   15 |  0.0108 | stanli  |
| nn_mnist100                  |       0.358 |         0.358 |    13 | 0.653 |       0.73 | 14.9 |    0.04 | stanli  |
| prophet                      |       0.209 |         0.204 |  2.44 | 0.495 |      0.524 | 13.1 |  0.0258 | stanli  |
| radon                        |       0.203 |           0.2 |  1.45 |  0.47 |      0.504 | 10.6 |   0.021 | stanli  |

## Models and checks

*PyTensor*: largest relative difference of logp and gradient between LLVM serial and the
other PyTensor backends. *port*: difference between Stan's and PyMC's change of the log
density between two points (Jacobians left out), relative to the change where that is
above 1. *stanli*: largest relative difference of stanli's logp and gradient from
BridgeStan's.

| model                        | source      | params | PyTensor |  port | stanli | notes                            |
|:-----------------------------|:------------|-------:|---------:|------:|-------:|:---------------------------------|
| births_hsgp                  | catalogue   |     70 |    6e-14 | 2e-14 |  1e-14 | LLVM falls back to numba for Ive |
| bym2_nyc                     | catalogue   |   3846 |    6e-15 | 6e-16 |  2e-15 |                                  |
| dependent_density_regression | catalogue   |    100 |    2e-13 | 1e-13 |  3e-14 |                                  |
| factor_analysis              | catalogue   |    520 |    1e-14 | 4e-14 |  2e-16 |                                  |
| gmm_marginalized             | catalogue   |      8 |    6e-14 | 1e-14 |  6e-16 |                                  |
| gp_log_gaussian_cox          | catalogue   |    129 |    1e-10 | 3e-13 |  7e-11 |                                  |
| gp_mauna_loa                 | catalogue   |     12 |    3e-10 | 3e-12 |  7e-11 |                                  |
| hsgp_hierarchical            | catalogue   |   1116 |    4e-07 | 1e-14 |  2e-13 |                                  |
| irt_survey_zerosum           | catalogue   |   2013 |    1e-12 | 3e-12 |  3e-13 |                                  |
| item_response_nba            | catalogue   |   1562 |    1e-13 | 2e-14 |  1e-14 |                                  |
| malaria_hsgp                 | catalogue   |   1603 |    9e-15 | 3e-14 |  1e-14 |                                  |
| mixed_logit                  | catalogue   |    551 |    3e-14 | 9e-13 |  1e-13 |                                  |
| negbin_glm                   | catalogue   |      5 |    2e-14 | 5e-14 |      0 |                                  |
| pmf_movielens                | catalogue   |  26250 |    9e-14 | 3e-12 |  1e-11 |                                  |
| rugby                        | catalogue   |     16 |    2e-15 | 3e-15 |  3e-16 |                                  |
| sde_euler_maruyama           | catalogue   |    202 |    8e-15 | 4e-16 |  8e-14 |                                  |
| social_network               | catalogue   |    657 |    1e-13 | 2e-14 |  8e-15 |                                  |
| stochastic_volatility        | catalogue   |   2907 |    1e-13 | 2e-15 |      0 |                                  |
| survival_piecewise           | catalogue   |     22 |    6e-15 | 1e-14 |  5e-15 |                                  |
| var_hierarchical             | catalogue   |    243 |    1e-14 | 8e-16 |  2e-15 |                                  |
| accel_gp                     | posteriordb |     66 |    1e-14 | 3e-15 |  8e-16 |                                  |
| arK                          | posteriordb |      7 |    1e-15 | 8e-15 |      0 |                                  |
| covid19imperial              | posteriordb |     51 |    2e-15 | 2e-11 |  1e-15 |                                  |
| diamonds                     | posteriordb |     26 |    8e-15 | 1e-14 |  3e-14 |                                  |
| eight_schools_nc             | posteriordb |     10 |    2e-16 | 2e-15 |  3e-16 |                                  |
| election88                   | posteriordb |     90 |    5e-15 | 2e-10 |  8e-15 |                                  |
| garch11                      | posteriordb |      4 |    1e-14 | 6e-14 |  5e-15 |                                  |
| gp_pois_regr                 | posteriordb |     13 |    1e-07 | 4e-12 |      0 |                                  |
| grsm_irt                     | posteriordb |    408 |    1e-13 | 1e-13 |  3e-15 |                                  |
| hier_2pl                     | posteriordb |    669 |    3e-14 | 3e-14 |  3e-15 |                                  |
| hierarchical_gp              | posteriordb |    933 |    5e-09 | 3e-13 |  1e-15 |                                  |
| hmm_example                  | posteriordb |      4 |    5e-16 | 2e-15 |  2e-16 |                                  |
| horseshoe_prostate           | posteriordb |  11935 |    8e-12 | 2e-11 |  2e-15 |                                  |
| irt_2pl                      | posteriordb |    144 |    5e-15 | 3e-12 |  1e-15 |                                  |
| kronecker_gp                 | posteriordb |    438 |    8e-12 | 4e-15 |  1e-13 |                                  |
| lda_pride_prejudice          | posteriordb |  15570 |    1e-11 | 3e-12 |  9e-12 |                                  |
| multi_occupancy              | posteriordb |    106 |    2e-15 | 8e-14 |  4e-15 |                                  |
| nn_mnist100                  | posteriordb |   7951 |    5e-13 | 3e-15 |  6e-16 |                                  |
| prophet                      | posteriordb |     62 |    4e-15 | 3e-16 |  4e-16 |                                  |
| radon                        | posteriordb |    777 |    6e-14 | 2e-14 |  3e-14 |                                  |
