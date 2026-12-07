# Benchmarks for PyTensor's LLVM backend

Compile time and log-density-gradient speed of the experimental LLVM backend of
PyTensor ([pymc-devs/pytensor#2626](https://github.com/pymc-devs/pytensor/pull/2626)),
compared with PyTensor's numba and JAX backends, Stan (through BridgeStan) and
[stanli](https://pypi.org/project/stanli/), on 20 real models:

* 10 from [posteriordb](https://github.com/stan-dev/posteriordb): the Stan program from
  posteriordb (rewritten in current Stan where the original loops over observations),
  the PyMC port from the [PyMC model catalogue](https://github.com/pymc-devs/pymc-model-catalogue);
* 10 from the PyMC model catalogue, with Stan programs written for this benchmark.

Each Stan program is meant to be what someone fluent in Stan would write for the model,
not a line-by-line translation, and each is checked against its PyMC model (below).

## Results

On a 2-core cloud VM (Intel Xeon @ 2.3 GHz), December 2026, geometric means over the 20
models; the full table is in
[results/2026-12-06-linux-2core/report.md](results/2026-12-06-linux-2core/report.md):

| backend | µs per logp+grad | compile s | fastest on | LLVM speedup per call (range) | LLVM speedup compiling |
|---|---|---|---|---|---|
| LLVM | 26.5 | 0.455 | 19 | – | – |
| numba | 59.1 | 6.67 | 1 | 2.2x (1.0–54x) | 15x |
| JAX | 228 | 1.05 | 0 | 8.6x (1.7–103x) | 2.3x |
| Stan (BridgeStan) | 157 | 20.7 | 0 | 5.9x (1.7–27x) | 46x |
| stanli | 93.9 | 0.027 | 0 | 3.5x (1.1–12x) | 0.06x |

Things to know when reading them:

* Compile times are cold: every run is a fresh process with empty PyTensor and numba
  caches. Stan's leave out building BridgeStan itself, which happens once.
* LLVM ran with its defaults (parallel loops off; it's "LLVM serial" in newer
  reports, next to "LLVM parallel"); JAX uses both cores where XLA wants.
  These results predate `input_layout="c"`: LLVM ran with `input_layout="any"`. With
  one flat input vector the difference should be small, but it hasn't been rerun.
* On that machine, repeated runs of the large models vary by about ±40%; the geometric
  means are steadier than any single ratio.
* births_hsgp is the one model where LLVM falls back to numba (for the Bessel function
  `ive`); irt_survey_zerosum is the catalogue's compile-time stress test, where about
  half of LLVM's 9 s is PyTensor's graph rewriting.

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

* **PyTensor**: LLVM, numba and JAX give the same log density and gradient (largest
  relative difference).
* **port**: the Stan program computes the same model as the PyMC one. The change of the
  log density between two points, without the Jacobians of the constraining
  transforms, is the same in Stan and PyMC; constants cancel in the difference. This is
  how the catalogue validates its posteriordb ports.
* **stanli**: stanli's log density and gradient equal BridgeStan's on the same program.

In the included results all three hold to within 3e-8, 1e-8 and 1e-11.

## Running it

Needs [pixi](https://pixi.sh). Linux x86-64 is the tested platform; building the
LLVM backend needs a few GB of RAM and some minutes.

```bash
pixi install          # builds pytensor-llvm from the PR's sources
pixi run setup        # fetches the model catalogue and BridgeStan into vendor/, builds BridgeStan
pixi run bench        # all 20 models x 7 backends, ~1 h on 2 cores; see --help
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

Other platforms: add them to `platforms` in `pixi.toml`. On macOS `bench.run` tells
Stan's makefile the compiler is clang; Windows would need more work in
`bench/run.py` (Stan's build) and isn't expected to run as is.

## Layout

```
stan/                 the 20 Stan programs
bench/models.py       the models: catalogue module, Stan program, data and parameter mapping
bench/worker.py       one model, one backend, one JSON line
bench/run.py          runs the workers, fresh caches and environment for each
bench/report.py       markdown summary of a results directory
bench/report_html.py  the same as HTML, with plots
bench/setup_vendor.py fetches the catalogue and BridgeStan at pinned commits
results/              results of past runs
```
