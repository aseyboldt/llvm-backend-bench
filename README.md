# Benchmarks for PyTensor's LLVM backend

[![benchmark](https://github.com/aseyboldt/llvm-backend-bench/actions/workflows/bench.yml/badge.svg)](https://github.com/aseyboldt/llvm-backend-bench/actions/workflows/bench.yml)

**Latest results from CI** (Linux and macOS, on every push to `main`): <https://aseyboldt.github.io/llvm-backend-bench/>

Compile time and log-density-gradient speed of the experimental LLVM backend of
PyTensor ([pymc-devs/pytensor#2626](https://github.com/pymc-devs/pytensor/pull/2626)),
compared with PyTensor's numba and JAX backends, Stan (through BridgeStan) and
[stanli](https://pypi.org/project/stanli/), on 40 real models:

* 20 from [posteriordb](https://github.com/stan-dev/posteriordb): the Stan program from
  posteriordb (rewritten in current Stan where the original loops over observations),
  the PyMC port from the [PyMC model catalogue](https://github.com/pymc-devs/pymc-model-catalogue);
* 20 from the PyMC model catalogue, with Stan programs written for this benchmark.

Each Stan program is meant to be what someone fluent in Stan would write for the model,
not a line-by-line translation, and each is checked against its PyMC model (below).

## Results

On a 2-core cloud VM (AMD EPYC 9555P, Zen 5), December 2026, geometric means over the
40 models; the full tables are in
[results/2026-12-07-scw-sleepy-jepsen/report.md](results/2026-12-07-scw-sleepy-jepsen/report.md),
with plots in `report.html` next to it:

| backend | µs per logp+grad | compile s | fastest on | LLVM serial speedup per call (range) | LLVM serial speedup compiling |
|---|---|---|---|---|---|
| LLVM serial | 27.7 | 0.384 | 22 | – | – |
| LLVM parallel | 31.6 | 0.382 | 14 | 1.1x (0.91–2.6x) | 1.0x |
| numba | 59.7 | 5.52 | 1 | 2.2x (0.86–53x) | 14x |
| JAX | 112 | 0.786 | 0 | 4.1x (0.93–29x) | 2.0x |
| JAX serial | 93.2 | 0.867 | 2 | 3.4x (0.91–17x) | 2.3x |
| Stan (BridgeStan) | 132 | 12.9 | 0 | 4.8x (1.2–23x) | 33x |
| stanli | 83.1 | 0.018 | 1 | 3.0x (0.87–10x) | 0.05x |

Things to know when reading them:

* Compile times are cold: every run is a fresh process with empty PyTensor and numba
  caches. Stan's leave out building BridgeStan itself, which happens once.
* LLVM parallel only runs a loop in parallel where it estimates there's enough work,
  so on many models the two LLVM backends are within noise of each other, and "fastest
  on" is split between them: one of the two is fastest on 36 of the 40 models. Where they
  differ on 2 cores, parallel is mostly slower (factor_analysis 2.6x, garch11 2.2x,
  multi_occupancy 2.0x, hmm_example 1.9x); it is at most 9% faster (diamonds).
* The other four models: numba is fastest on pmf_movielens, JAX serial on
  dependent_density_regression and negbin_glm, stanli on covid19imperial.
* JAX may use both cores, JAX serial is pinned to one. On 2 cores, one is better: JAX
  serial is 17% faster on average, up to 2x (garch11, item_response_nba,
  var_hierarchical), and up to 1.5x slower on the smallest models.
* births_hsgp is the one model where LLVM falls back to numba (for the Bessel function
  `ive`). The compile-time stress tests are irt_survey_zerosum and var_hierarchical,
  6.0 and 5.6 s for LLVM (on an earlier run about half of irt_survey_zerosum's was
  PyTensor's graph rewriting); every other model compiles in under a second.
* An earlier run on a 2-core Intel Xeon VM, with the first 20 models, a single LLVM
  backend (parallel loops off, `input_layout="any"`) and without JAX serial, is in
  [results/2026-12-06-linux-2core/report.md](results/2026-12-06-linux-2core/report.md);
  there LLVM was 2.2x faster than numba and 5.9x faster than Stan per call.

## The models

| model | source | what it exercises |
|---|---|---|
| arK | posteriordb | AR(5) as a regression on lags |
| diamonds | posteriordb | dense regression, 24 correlated predictors, 5000 observations |
| eight_schools_nc | posteriordb | tiny hierarchical model |
| election88 | posteriordb | multilevel logistic regression, 5 grouping factors, 11566 observations |
| garch11 | posteriordb | GARCH(1,1) recursion (scan in PyMC, loop in Stan) |
| gp_pois_regr | posteriordb | latent GP with a Cholesky factor |
| hmm_example | posteriordb | HMM forward algorithm (scan / `hmm_marginal`) |
| horseshoe_prostate | posteriordb | regularized horseshoe, 5966 predictors |
| irt_2pl | posteriordb | 2PL item response model |
| radon | posteriordb | varying intercepts and slopes, 12573 observations in 386 counties |
| accel_gp | posteriordb | basis-function GPs for the mean and the log scale |
| covid19imperial | posteriordb | renewal-equation epidemic model, 14 countries (loop in Stan, scan in PyMC) |
| grsm_irt | posteriordb | rating scale IRT with a latent regression |
| hier_2pl | posteriordb | 2PL item response model with correlated item parameters (LKJ) |
| hierarchical_gp | posteriordb | GPs over years for states and regions, Cholesky factors |
| kronecker_gp | posteriordb | GP on a grid through eigendecompositions of the Kronecker factors |
| lda_pride_prejudice | posteriordb | LDA topic model, 5 topics, 32,877 words in 2025 paragraphs |
| multi_occupancy | posteriordb | multi-species occupancy, species never seen marginalized |
| nn_mnist100 | posteriordb | neural network, 784 inputs, 10 hidden units, 10 classes |
| prophet | posteriordb | Prophet: piecewise-linear trend with changepoints, regressors |
| births_hsgp | catalogue | Hilbert-space GPs: squared exponential trend, periodic year |
| bym2_nyc | catalogue | BYM2 spatial model, 1921 areas |
| gmm_marginalized | catalogue | Gaussian mixture, labels summed out |
| irt_survey_zerosum | catalogue | 33 zero-sum effect tables, ordinal categorical likelihood |
| negbin_glm | catalogue | negative binomial regression |
| pmf_movielens | catalogue | matrix factorization, 100k ratings |
| rugby | catalogue | hierarchical Poisson model |
| sde_euler_maruyama | catalogue | Euler–Maruyama discretized SDE |
| stochastic_volatility | catalogue | random-walk volatility, Student-t returns |
| survival_piecewise | catalogue | piecewise-exponential survival as a Poisson model |
| dependent_density_regression | catalogue | mixture of 20 regressions, probit stick-breaking weights |
| factor_analysis | catalogue | factor analysis with identified loadings |
| gp_log_gaussian_cox | catalogue | latent 2-D GP (Matern 5/2), Poisson counts in 126 cells |
| gp_mauna_loa | catalogue | marginal GP, sum of five kernels, dense Cholesky of 545 points |
| hsgp_hierarchical | catalogue | ten HSGP curves around a shared mean HSGP |
| item_response_nba | catalogue | Rasch model, 46,861 foul calls |
| malaria_hsgp | catalogue | 2-D HSGP (40 x 40 basis functions), binomial regression |
| mixed_logit | catalogue | mixed multinomial logit, 3156 choices of 136 people |
| social_network | catalogue | dyadic Poisson model, two correlated effects (LKJ) |
| var_hierarchical | catalogue | hierarchical VAR(2) across 8 countries, LKJ innovation factors |

The Stan programs are in [stan/](stan/); comments at the top say where each comes from
and what was changed. `bench/models.py` says which catalogue module is the PyMC model
and how its data and parameter values map to the Stan program.

## What is measured

For every (model, backend) pair, in a fresh process (`bench/worker.py`):

* **PyTensor backends** compile the log density and its gradient as a function of one
  flat vector of unconstrained parameters, the way the catalogue's `build_logp_fn` (and
  so nutpie) does, from the model with data and dims frozen into constants
  (`freeze_dims_and_data`); the worker checks that the flat vector is the only input.
  The LLVM linker gets `input_layout="c"`, so its code may assume that vector is
  contiguous. LLVM runs twice: `LLVM_SERIAL` with parallel loops off (the linker's
  default) and `LLVM_PARALLEL` with `parallel=True`; speedups in the report are
  relative to LLVM serial. JAX also runs twice: `JAX` may use every core, `JAX_SERIAL`
  runs in a process pinned to one core (XLA ignores its thread-count flags, but sizes
  its thread pools from the cores it may use).
  `compile_s` covers compiling and the first call (JAX compiles on its first call);
  `call_us` is the median time of calling the compiled function directly
  (`fn.vm.jit_fn`; for JAX with device arrays, waiting for the result).
  `function_call_us` is the same through PyTensor's `Function`.
* **Stan** (BridgeStan): `compile_s` is stanc plus the C++ compile of the model;
  `call_us` is `log_density_gradient` with a preallocated output.
* **stanli**: `compile_s` is building the model; `call_us` is `log_prob_grad`.

All backends are evaluated at the same point: the model's initial point plus N(0, 0.1)
noise on the unconstrained scale (the Stan backends at the same constrained values).
Both Stan backends include the Jacobian and drop constants.

### Checks

`bench.report` prints three checks per model:

* **PyTensor**: LLVM serial, LLVM parallel, numba, JAX and JAX serial give the same log
  density and gradient (largest relative difference from LLVM serial).
* **port**: the Stan program computes the same model as the PyMC one. The change of the
  log density between two points, without the Jacobians of the constraining
  transforms, is the same in Stan and PyMC (relative to the change, where that is above
  1); constants cancel in the difference. This is how the catalogue validates its
  posteriordb ports. Where the programs parametrize a distribution differently (LKJ
  priors on a covariance's Cholesky factor in PyMC, on scales and a correlation
  Cholesky factor in Stan), PyMC's density is first changed to Stan's parameters with
  the Jacobian of that map (`log_jacobian` in `bench/models.py`).
* **stanli**: stanli's log density and gradient equal BridgeStan's on the same program.

In the latest results all three hold to within 4e-7, 2e-10 and 7e-11. The 4e-7 is JAX
serial on hsgp_hierarchical, a difference in the log density of 1e-5 that we haven't
explained: on that model, the same JAX program on both cores agrees with LLVM to 1e-13.
Apart from it, the largest PyTensor difference is 1e-7 (numba on gp_pois_regr).

## Running it

Needs [pixi](https://pixi.sh). Linux x86-64 is the tested platform; building the
LLVM backend needs a few GB of RAM and some minutes.

```bash
pixi install          # builds pytensor-llvm from the PR's sources
pixi run setup        # fetches the model catalogue and BridgeStan into vendor/, builds BridgeStan
pixi run bench        # all 40 models x 7 backends; see --help
pixi run report results/<date>-<host> --write   # report.md and report.html (plots)
```

Pick models and backends, or resume an interrupted run:

```bash
pixi run bench --models rugby radon --backends LLVM_SERIAL LLVM_PARALLEL JAX --out results/quick
pixi run bench --out results/<date>-<host> --resume
```

Each run writes `runs.jsonl` (one JSON object per model and backend, including logp
and the start of the gradient), `environment.json` (machine, versions, commits) and a
log per run.

To benchmark a local checkout of PyTensor instead of the pinned commit, replace the
`pytensor` and `pytensor-llvm` entries in `pixi.toml` with
`{ path = "../pytensor", editable = true }` and
`{ path = "../pytensor/rust/pytensor-llvm", editable = true }`.

`.github/workflows/bench.yml` runs the benchmark on GitHub's Linux and macOS runners
on every push and uploads the results directory; for `main` it also publishes
the reports to GitHub Pages (linked at the top).

`pixi.toml` covers linux-64 and osx-arm64. On macOS the C compiler is the system's
(Xcode command line tools) and Rust comes from [rustup](https://rustup.rs) (conda-forge's
Rust and LLVM 23 both install `lib/libLLVM.dylib` there, and rustc crashes on the wrong one), `bench.run` tells Stan's makefile it is clang, and
JAX_SERIAL is skipped (pinning a process to one core needs Linux). Windows would need more work in
`bench/run.py` (Stan's build) and isn't expected to run as is.

## Layout

```
stan/                 the 40 Stan programs
bench/models.py       the models: catalogue module, Stan program, data and parameter mapping
bench/worker.py       one model, one backend, one JSON line
bench/run.py          runs the workers, fresh caches and environment for each
bench/report.py       markdown summary of a results directory
bench/report_html.py  the same as HTML, with plots
bench/setup_vendor.py fetches the catalogue and BridgeStan at pinned commits
results/              results of past runs
```
