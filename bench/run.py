"""Run the benchmark: every (model, backend) pair in a fresh process with empty
compile caches, one JSON line per run.

    python -m bench.run                                  # everything
    python -m bench.run --models rugby radon --backends LLVM JAX
    python -m bench.run --out results/mine --resume      # continue an interrupted run

Writes OUT/runs.jsonl, OUT/environment.json and a log per run in OUT/logs/.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import date
from importlib import metadata
from pathlib import Path

from bench.models import MODELS
from bench.paths import BRIDGESTAN, RESULTS, ROOT
from bench.worker import BACKENDS, PINNED

# conda's compiler flags put its own oneTBB headers before the TBB 2020 that Stan
# bundles (and needs); the Stan build doesn't want them
COMPILER_FLAGS = ("CPPFLAGS", "CXXFLAGS", "CFLAGS", "DEBUG_CPPFLAGS", "DEBUG_CXXFLAGS")


def worker_env(workdir: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in COMPILER_FLAGS}
    flags = f"base_compiledir={workdir / 'pytensor'}"
    if env.get("PYTENSOR_FLAGS"):
        flags = f"{env['PYTENSOR_FLAGS']},{flags}"
    env.update(
        PYTENSOR_FLAGS=flags,
        NUMBA_CACHE_DIR=str(workdir / "numba"),
        BENCH_WORKDIR=str(workdir),
        BRIDGESTAN=str(BRIDGESTAN),
        # Stan's makefile can't tell what conda's x86_64-conda-linux-gnu-c++ is
        TBB_CXX_TYPE="clang" if sys.platform == "darwin" else "gcc",
    )
    return env


def _text(s) -> str:
    return s.decode(errors="replace") if isinstance(s, bytes) else (s or "")


def pin_to_one_core():
    """Restrict the (child) process to one of the cores it may use; threads it
    starts later inherit that."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def run_one(model: str, backend: str, logs: Path, timeout: float) -> dict:
    with tempfile.TemporaryDirectory(prefix="bench-") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "bench.worker", model, backend],
                cwd=ROOT,
                env=worker_env(Path(tmp)),
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=pin_to_one_core if backend in PINNED else None,
            )
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            stdout, stderr = _text(e.stdout), f"{_text(e.stderr)}\nTIMEOUT after {timeout} s"
    (logs / f"{model}.{backend}.log").write_text(stderr)
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    last = [line for line in stderr.splitlines() if line.strip()][-1:] or ["no output"]
    return {"model": model, "backend": backend, "failed": True, "error": last[0][:300]}


def environment() -> dict:
    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    def git_commit(path):
        try:
            return (
                subprocess.run(
                    ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True
                ).stdout.strip()
                or None
            )
        except OSError:
            return None

    cpu = platform.processor()
    try:
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        )
    except (OSError, StopIteration):
        pass
    return {
        "date": date.today().isoformat(),
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "pytensor",
                "pytensor-llvm",
                "pymc",
                "numba",
                "jax",
                "jaxlib",
                "tfp-nightly",
                "bridgestan",
                "stanli",
                "numpy",
            )
        },
        "commits": {
            "pymc-model-catalogue": git_commit(ROOT / "vendor" / "pymc-model-catalogue"),
            "bridgestan": git_commit(BRIDGESTAN),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    # pinning a process to one core needs sched_setaffinity, which only Linux has
    can_pin = hasattr(os, "sched_setaffinity")
    default_backends = [b for b in BACKENDS if can_pin or b not in PINNED]
    parser.add_argument("--backends", nargs="+", default=default_backends, choices=BACKENDS)
    parser.add_argument("--out", type=Path, default=RESULTS / f"{date.today()}-{platform.node()}")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per run")
    parser.add_argument("--resume", action="store_true", help="skip runs already in OUT/runs.jsonl")
    args = parser.parse_args(argv)

    if not can_pin and (pinned := sorted(set(args.backends) & set(PINNED))):
        raise SystemExit(f"{', '.join(pinned)} need a process pinned to one core: Linux only")
    if not (ROOT / "vendor" / "pymc-model-catalogue").exists():
        raise SystemExit("the model catalogue isn't there: run `pixi run setup` first")
    if "STAN" in args.backends and not (BRIDGESTAN / "bin" / "stanc").exists():
        raise SystemExit("BridgeStan isn't set up: run `pixi run setup` first")
    out = args.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    runs = out / "runs.jsonl"
    done = set()
    if args.resume and runs.exists():
        for line in runs.read_text().splitlines():
            r = json.loads(line)
            if not r.get("failed"):
                done.add((r["model"], r["backend"]))
    elif runs.exists():
        runs.unlink()
    (out / "environment.json").write_text(json.dumps(environment(), indent=2) + "\n")

    todo = [(m, b) for m in args.models for b in args.backends if (m, b) not in done]
    for k, (model, backend) in enumerate(todo, 1):
        start = time.perf_counter()
        result = run_one(model, backend, out / "logs", args.timeout)
        with runs.open("a") as f:
            f.write(json.dumps(result) + "\n")
        status = (
            "FAILED: " + result["error"]
            if result.get("failed")
            else (f"compile {result['compile_s']:.2f} s, {result['call_us']:.1f} µs/call")
        )
        print(
            f"[{k}/{len(todo)}] {model} {backend}: {status} ({time.perf_counter() - start:.0f} s)",
            flush=True,
        )
    print(f"results in {runs}")


if __name__ == "__main__":
    main()
