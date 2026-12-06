Machine: Intel(R) Xeon(R) Processor @ 2.30GHz (2 cores), Linux-6.18.44-fc-v1252-x86_64-with-glibc2.39, Python 3.13.18, 2026-12-06.
Versions: pytensor 3.4.0+157.g3a6f3fe06, pytensor-llvm 0.1.0, pymc 0+untagged.1.g2175bce, numba 0.68.1, jax 0.12.1, jaxlib 0.12.1, tfp-nightly 0.26.0.dev20261206, bridgestan 2.9.0, stanli 0.34.0, numpy 2.5.5.

| model | source | params | compile s (LLVM / numba / JAX / Stan / stanli) | µs per logp+grad (LLVM / numba / JAX / Stan / stanli) | checks |
|---|---|---|---|---|---|
| births_hsgp | catalogue | 70 | 1.4 / 11 / 2.7 / 27 / 0.036 | 292 / 288 / 672 / 570 / 330 | PyTensor 5e-14; port 1e-11; stanli 1e-14; numba fallback: Ive |
| bym2_nyc | catalogue | 3846 | 0.29 / 3.1 / 0.74 / 24 / 0.023 | 18 / 22.5 / 120 / 181 / 79.5 | PyTensor 6e-15; port 0e+00; stanli 2e-15 |
| gmm_marginalized | catalogue | 8 | 0.49 / 15 / 1.3 / 20 / 0.04 | 19.2 / 56.4 / 144 / 409 / 110 | PyTensor 4e-14; port 6e-12; stanli 6e-16 |
| irt_survey_zerosum | catalogue | 2013 | 9.2 / 85 / 5.8 / 39 / 0.15 | 371 / 1081 / 2186 / 10007 / 4480 | PyTensor 2e-12; port 1e-10; stanli 3e-13 |
| negbin_glm | catalogue | 5 | 0.28 / 3.9 / 0.76 / 19 / 0.0096 | 194 / 325 / 385 / 325 / 226 | PyTensor 2e-14; port 3e-10; stanli 0e+00 |
| pmf_movielens | catalogue | 26250 | 0.29 / 4.1 / 0.57 / 18 / 0.15 | 2507 / 2549 / 4374 / 8959 / 6195 | PyTensor 9e-14; port 1e-08; stanli 1e-11 |
| rugby | catalogue | 16 | 0.41 / 3.4 / 0.89 / 19 / 0.0073 | 1.15 / 2.27 / 119 / 15.4 / 8.58 | PyTensor 2e-15; port 5e-13; stanli 3e-16 |
| sde_euler_maruyama | catalogue | 202 | 0.35 / 4.1 / 0.73 / 18 / 0.0081 | 1.06 / 1.55 / 51.2 / 16 / 8.99 | PyTensor 8e-15; port 1e-11; stanli 8e-14 |
| stochastic_volatility | catalogue | 2907 | 0.37 / 7.9 / 1 / 21 / 0.014 | 30.1 / 52.3 / 213 / 131 / 63.8 | PyTensor 1e-13; port 1e-11; stanli 0e+00 |
| survival_piecewise | catalogue | 22 | 0.26 / 8.6 / 0.73 / 20 / 0.15 | 255 / 395 / 636 / 1590 / 789 | PyTensor 6e-15; port 3e-10; stanli 5e-15 |
| arK | posteriordb | 7 | 0.51 / 4.3 / 0.55 / 18 / 0.0058 | 1.23 / 2.92 / 91 / 9.47 / 8.22 | PyTensor 1e-15; port 6e-14; stanli 0e+00 |
| diamonds | posteriordb | 26 | 0.22 / 4.5 / 0.79 / 18 / 0.19 | 30.4 / 62.5 / 152 / 56.6 / 56.3 | PyTensor 8e-15; port 4e-12; stanli 3e-14 |
| eight_schools_nc | posteriordb | 10 | 0.17 / 1.6 / 0.87 / 18 / 0.0066 | 0.757 / 1.04 / 9.29 / 7.81 / 8.14 | PyTensor 2e-16; port 2e-15; stanli 3e-16 |
| election88 | posteriordb | 90 | 0.52 / 6.1 / 1.8 / 23 / 0.07 | 328 / 332 / 593 / 570 / 624 | PyTensor 5e-15; port 2e-09; stanli 8e-15 |
| garch11 | posteriordb | 4 | 0.4 / 8.3 / 1.1 / 15 / 0.0099 | 2.64 / 142 / 100 / 20.6 / 16 | PyTensor 1e-14; port 6e-14; stanli 5e-15 |
| gp_pois_regr | posteriordb | 13 | 0.37 / 13 / 0.84 / 28 / 0.0095 | 3.5 / 8.57 / 126 / 11.3 / 13.5 | PyTensor 3e-08; port 8e-10; stanli 0e+00 |
| hmm_example | posteriordb | 4 | 0.72 / 30 / 1.4 / 22 / 0.0093 | 15 / 150 / 177 / 47.8 / 18.2 | PyTensor 7e-16; port 2e-13; stanli 2e-16 |
| horseshoe_prostate | posteriordb | 11935 | 0.44 / 7.6 / 0.87 / 22 / 0.31 | 374 / 541 / 1212 / 1608 / 991 | PyTensor 8e-12; port 9e-10; stanli 2e-15 |
| irt_2pl | posteriordb | 144 | 0.36 / 4 / 0.94 / 19 / 0.0079 | 19.1 / 63 / 94.8 / 100 / 49.3 | PyTensor 5e-15; port 7e-11; stanli 1e-15 |
| radon | posteriordb | 777 | 0.39 / 2.7 / 1.1 / 18 / 0.033 | 18.9 / 28.6 / 204 / 309 / 89.1 | PyTensor 6e-14; port 5e-11; stanli 3e-14 |

Geometric means over the 20 models every backend ran:

| backend | µs per logp+grad | compile s | fastest on | LLVM speedup per call (range) | LLVM speedup compiling |
|---|---|---|---|---|---|
| LLVM | 26.5 | 0.455 | 19 | – | – |
| numba | 59.1 | 6.672 | 1 | 2.23x (0.99–53.9x) | 14.66x |
| JAX | 227.8 | 1.046 | 0 | 8.59x (1.74–103.4x) | 2.30x |
| Stan | 157.0 | 20.721 | 0 | 5.92x (1.67–27.0x) | 45.52x |
| stanli | 93.9 | 0.027 | 0 | 3.54x (1.13–12.1x) | 0.06x |

Checks: *PyTensor*: largest relative difference of logp and gradient between LLVM and numba/JAX. *port*: difference between Stan's and PyMC's change of the log density between two points (Jacobians left out). *stanli*: largest relative difference of stanli's logp and gradient from BridgeStan's.
