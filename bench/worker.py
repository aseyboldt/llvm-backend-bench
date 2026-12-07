"""Benchmark one model with one backend and print the result as one JSON line.

    python -m bench.worker MODEL BACKEND

Run it in a fresh process with empty compile caches (`bench.run` does), so compile
times are cold.

Backends:

* LLVM_SERIAL, LLVM_PARALLEL, NUMBA, JAX, JAX_SERIAL: PyTensor modes. The log density and its
  gradient are compiled as a function of one flat vector, the way the catalogue's
  `build_logp_fn` does, from the frozen model (`freeze_dims_and_data`: data and dims
  are constants, so the flat vector is the function's only input, which is checked). Both LLVM backends run with
  `input_layout="c"`: generated code may assume that vector is contiguous.
  LLVM_SERIAL has parallel loops off (the linker's default), LLVM_PARALLEL on
  (`parallel=True`, which also turns on parallel linear algebra). JAX_SERIAL is JAX
  in a process pinned to one core (`bench.run` does that; checked here): XLA sizes
  its thread pools from the CPUs it may use, and ignores
  `--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1`.
* STAN: the Stan program compiled with BridgeStan (`log_density_gradient`).
* STANLI: the Stan program built with stanli (`log_prob_grad`).

Everything is evaluated at the same point B: the model's initial point plus N(0, 0.1)
noise on the unconstrained scale. The Stan backends use the same constrained values,
unconstrained by Stan's own transforms. Both Stan backends include the Jacobian and drop
constants (BridgeStan's defaults, stanli's only mode).

Measurements:

* compile_s: PyTensor: compiling the function plus its first call (JAX compiles on the
  first call). Stan: stanc and the C++ compile of the model library (BridgeStan's own
  objects and TBB are built once by `bench.setup_vendor`). stanli: building the model.
* call_us: median time of one log density + gradient evaluation, calling the compiled
  function directly: `fn.vm.jit_fn` (JAX: with device arrays, blocking on the result),
  `log_density_gradient` with a preallocated output, `log_prob_grad`.
* function_call_us (PyTensor only): the same through the PyTensor `Function`.

Checks recorded alongside:

* logp and the start of the gradient, to compare backends;
* STAN only: the change of the log density from the initial point A to B without the
  Jacobians of the constraining transforms, for Stan (`delta_stan`) and PyMC
  (`delta_pymc`). Constants cancel in the difference, so equal deltas validate the Stan
  port (the method of the catalogue's posteriordb ports). Where the two programs
  parametrize a distribution differently (e.g. LKJ priors on a covariance's Cholesky
  factor in PyMC, on scales and a correlation Cholesky factor in Stan), the model's
  `log_jacobian` turns PyMC's density into one over Stan's parameters first.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from bench.models import MODELS
from bench.paths import CATALOGUE_MODELS, STAN_DIR

BACKENDS = (
    "LLVM_SERIAL",
    "LLVM_PARALLEL",
    "NUMBA",
    "JAX",
    "JAX_SERIAL",
    "STAN",
    "STANLI",
)
#: backends that run in a process pinned to one core
PINNED = ("JAX_SERIAL",)
LLVM_BACKENDS = {"LLVM_SERIAL": False, "LLVM_PARALLEL": True}  # backend -> parallel
NOISE_SCALE = 0.1
N_GRAD_RECORDED = 3000


def median_time_us(call, batch_seconds=0.2, batches=7) -> float:
    """Median time of `call` in µs, over `batches` batches of about `batch_seconds`."""
    n = 1
    while True:
        start = time.perf_counter()
        for _ in range(n):
            call()
        if time.perf_counter() - start > batch_seconds or n > 1_000_000:
            break
        n *= 2
    times = []
    for _ in range(batches):
        start = time.perf_counter()
        for _ in range(n):
            call()
        times.append((time.perf_counter() - start) / n)
    return float(np.median(times)) * 1e6


def build_pymc_model(spec):
    from pymc.model.transform.optimization import freeze_dims_and_data

    sys.path.insert(0, str(CATALOGUE_MODELS))
    model, initial_point = importlib.import_module(spec.module).build_model()
    return freeze_dims_and_data(model), initial_point


def compile_mode(backend: str):
    """The PyTensor mode for `backend`. LLVM may assume C-contiguous inputs: the one
    input is the flat parameter vector, which the caller (here, or a sampler like
    nutpie) always passes contiguous."""
    from pytensor.compile.mode import get_mode

    if backend in LLVM_BACKENDS:
        return get_mode("LLVM").clone(
            link_kwargs={"input_layout": "c", "parallel": LLVM_BACKENDS[backend]}
        )
    if backend == "JAX_SERIAL":
        return "JAX"
    return backend


def run_pytensor(backend, model, point_a, x_b) -> dict:
    import pytensor.tensor as pt
    from pymc.pytensorf import compile as pymc_compile
    from pymc.pytensorf import join_nonshared_inputs, rewrite_pregrad

    value_vars = model.value_vars
    logp = rewrite_pregrad(model.logp())
    grads = pt.grad(logp, value_vars)
    dlogp = pt.join(0, *(g.ravel() for g in grads))
    outputs, flat = join_nonshared_inputs(
        point=point_a, outputs=[logp, dlogp], inputs=value_vars
    )

    start = time.perf_counter()
    fn = pymc_compile([flat], outputs, mode=compile_mode(backend))
    fn.trust_input = True
    compiled = time.perf_counter()
    out = fn(x_b)
    first_call = time.perf_counter()

    # the model is frozen: data are constants, so the flat vector is the only input
    n_inputs = len(fn.maker.fgraph.inputs)
    assert n_inputs == 1, f"expected the flat vector as the only input, got {n_inputs}"
    if backend in LLVM_BACKENDS:
        linker = fn.maker.linker
        assert linker.input_layout == "c"
        assert linker.parallel == LLVM_BACKENDS[backend]
    jit_fn = fn.vm.jit_fn
    args = [np.ascontiguousarray(x_b)]
    if backend in ("JAX", "JAX_SERIAL"):
        import jax

        args = [jax.device_put(a) for a in args]

        def call():
            return jax.block_until_ready(jit_fn(*args))
    else:

        def call():
            return jit_fn(*args)

    call()
    result = {
        "compile_s": first_call - start,
        "function_s": compiled - start,
        "first_call_s": first_call - compiled,
        "call_us": median_time_us(call),
        "function_call_us": median_time_us(lambda: fn(x_b)),
        "logp": float(out[0]),
        "grad": np.asarray(out[1], dtype=float)[:N_GRAD_RECORDED].tolist(),
    }
    stats = getattr(fn.maker.linker, "stats", None)
    if backend in LLVM_BACKENDS and stats is not None:
        result["n_numba_fallbacks"] = stats.n_numba
        result["numba_fallback_ops"] = sorted(set(map(str, stats.numba or [])))
    return result


def pymc_values_fn(model):
    """point (unconstrained PyMC values) -> PyMC's constrained values and
    deterministics, by name."""
    value_vars = model.value_vars
    constrain = model.compile_fn(
        model.unobserved_value_vars,
        inputs=value_vars,
        point_fn=False,
        mode="FAST_COMPILE",
    )
    names = [v.name for v in model.unobserved_value_vars]

    def values(point):
        constrained = constrain(*[point[v.name] for v in value_vars])
        return dict(zip(names, constrained, strict=True))

    return values


def run_bridgestan(spec, model, pymc_values, point_a, point_b) -> dict:
    import bridgestan as bs

    bs.set_bridgestan_path(os.environ["BRIDGESTAN"])
    source = Path(os.environ["BENCH_WORKDIR"]) / spec.stan_file
    source.write_text((STAN_DIR / spec.stan_file).read_text())
    data = json.dumps(spec.stan_data(model))
    start = time.perf_counter()
    sm = bs.StanModel(str(source), data=data)
    compile_s = time.perf_counter() - start

    def unconstrained(point):
        values = spec.stan_values(pymc_values(point))
        theta = []
        for param in sm.param_names():
            base, *index = param.split(".")
            v = np.asarray(values[base])
            theta.append(float(v[tuple(int(i) - 1 for i in index)] if index else v))
        return sm.param_unconstrain(np.array(theta))

    ua, ub = unconstrained(point_a), unconstrained(point_b)
    logp_nojac = model.compile_logp(jacobian=False, mode="NUMBA")
    delta_stan = sm.log_density(ub, jacobian=False) - sm.log_density(ua, jacobian=False)
    delta_pymc = float(logp_nojac(point_b)) - float(logp_nojac(point_a))
    if spec.log_jacobian is not None:
        # PyMC's density as a density over Stan's parameters
        delta_pymc += spec.log_jacobian(pymc_values(point_b)) - spec.log_jacobian(
            pymc_values(point_a)
        )

    grad = np.empty(sm.param_unc_num())
    lp, _ = sm.log_density_gradient(ub, out=grad)
    return {
        "compile_s": compile_s,
        "call_us": median_time_us(lambda: sm.log_density_gradient(ub, out=grad)),
        "n_params_stan": int(sm.param_unc_num()),
        "delta_stan": float(delta_stan),
        "delta_pymc": delta_pymc,
        "logp": float(lp),
        "grad": grad[:N_GRAD_RECORDED].tolist(),
    }


def run_stanli(spec, model, stan_values, point_b) -> dict:
    import stanli

    code = (STAN_DIR / spec.stan_file).read_text()
    data = spec.stan_data(model)
    start = time.perf_counter()
    sl = stanli.Model(stan_code=code, data=data)
    compile_s = time.perf_counter() - start

    declared = {n.split(".")[0].split("[")[0] for n in sl.constrained_names}
    values = {
        k: float(v) if np.ndim(v) == 0 else np.asarray(v)
        for k, v in stan_values(point_b).items()
        if k in declared
    }
    q = sl.unconstrain(values)
    lp, grad = sl.log_prob_grad(q)
    return {
        "compile_s": compile_s,
        "call_us": median_time_us(lambda: sl.log_prob_grad(q)),
        "n_params_stan": int(sl.n_unconstrained),
        "logp": float(lp),
        "grad": np.asarray(grad, dtype=float)[:N_GRAD_RECORDED].tolist(),
    }


def main(name: str, backend: str) -> dict:
    if backend not in BACKENDS:
        raise SystemExit(f"unknown backend {backend!r}, one of {BACKENDS}")
    if backend in PINNED:
        cpus = os.sched_getaffinity(0)
        assert len(cpus) == 1, f"{backend} must run pinned to one core, may use {cpus}"
    spec = MODELS[name]
    warnings.filterwarnings("ignore")
    from pymc.blocking import DictToArrayBijection

    model, initial_point = build_pymc_model(spec)
    rng = np.random.default_rng(42)
    point_a = {
        v.name: np.asarray(initial_point[v.name], dtype="float64")
        for v in model.value_vars
    }
    point_b = {
        k: v + NOISE_SCALE * rng.standard_normal(v.shape) for k, v in point_a.items()
    }
    x_b = DictToArrayBijection.map(point_b).data

    result = {
        "model": name,
        "backend": backend,
        "source": spec.source,
        "n_params": int(x_b.size),
    }
    if backend in ("STAN", "STANLI"):
        pymc_values = pymc_values_fn(model)
        if backend == "STAN":
            result |= run_bridgestan(spec, model, pymc_values, point_a, point_b)
        else:
            result |= run_stanli(
                spec, model, lambda p: spec.stan_values(pymc_values(p)), point_b
            )
    else:
        result |= run_pytensor(backend, model, point_a, x_b)
    return result


if __name__ == "__main__":
    print("RESULT " + json.dumps(main(sys.argv[1], sys.argv[2])))
