"""Summarize benchmark runs as markdown.

python -m bench.report results/2026-12-06-linux-2core          # print
python -m bench.report results/2026-12-06-linux-2core --write  # also write report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BACKENDS = ("LLVM_SERIAL", "LLVM_PARALLEL", "NUMBA", "JAX", "JAX_SERIAL", "STAN", "STANLI")
LABELS = {
    "LLVM_SERIAL": "LLVM serial",
    "LLVM_PARALLEL": "LLVM parallel",
    "NUMBA": "numba",
    "JAX": "JAX",
    "JAX_SERIAL": "JAX serial",
    "STAN": "Stan",
    "STANLI": "stanli",
}
#: the backend speedups are relative to
REFERENCE = "LLVM_SERIAL"
#: older results have one LLVM backend, which ran with parallel loops off
RENAMED = {"LLVM": "LLVM_SERIAL"}


def load(directory: Path) -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = {}
    for line in (directory / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        r["backend"] = RENAMED.get(r["backend"], r["backend"])
        previous = runs.get(r["model"], {}).get(r["backend"])
        if r.get("failed") and previous and not previous.get("failed"):
            continue  # keep a successful run over a later failure
        runs.setdefault(r["model"], {})[r["backend"]] = r
    return runs


def ok(r) -> bool:
    return r is not None and not r.get("failed")


def max_rel_diff(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return None
    return float(np.max(np.abs(a - b) / (np.abs(b) + 1e-8)))


def fmt_us(x: float) -> str:
    return f"{x:.3g}" if x < 1000 else f"{x:.0f}"


def checks(runs: dict) -> str:
    out = []
    llvm = runs.get(REFERENCE)
    diffs = [
        max_rel_diff([runs[b]["logp"], *runs[b]["grad"]], [llvm["logp"], *llvm["grad"]])
        for b in ("LLVM_PARALLEL", "NUMBA", "JAX", "JAX_SERIAL")
        if ok(runs.get(b)) and ok(llvm)
    ]
    diffs = [d for d in diffs if d is not None]
    if diffs:
        out.append(f"PyTensor {max(diffs):.0e}")
    stan, stanli = runs.get("STAN"), runs.get("STANLI")
    if ok(stan):
        out.append(f"port {abs(stan['delta_stan'] - stan['delta_pymc']):.0e}")
    if ok(stan) and ok(stanli):
        d = max_rel_diff(stanli["grad"], stan["grad"])
        d_lp = abs(stanli["logp"] - stan["logp"]) / max(1.0, abs(stan["logp"]))
        out.append("stanli n/a" if d is None else f"stanli {max(d, d_lp):.0e}")
    if ok(llvm) and llvm.get("n_numba_fallbacks"):
        out.append("numba fallback: " + ", ".join(llvm["numba_fallback_ops"]))
    return "; ".join(out)


def report(runs: dict[str, dict[str, dict]], env: dict | None) -> str:
    lines = []
    if env:
        pk = env.get("packages", {})
        lines += [
            f"Machine: {env.get('cpu')} ({env.get('cpu_count')} cores), {env.get('platform')}, "
            f"Python {env.get('python')}, {env.get('date')}.",
            "Versions: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v) + ".",
            "",
        ]
    # the backends in these results (older ones have no LLVM_PARALLEL)
    backends = [b for b in BACKENDS if any(b in rs for rs in runs.values())]
    names = " / ".join(LABELS[b] for b in backends)
    lines += [
        f"| model | source | params | compile s ({names}) | µs per logp+grad ({names}) | checks |",
        "|---|---|---|---|---|---|",
    ]
    log_call = {b: [] for b in backends}
    log_compile = {b: [] for b in backends}
    fastest = {b: 0 for b in backends}

    def source(model):
        return next((r["source"] for r in runs[model].values() if "source" in r), "?")

    for model in sorted(runs, key=lambda m: (source(m), m.lower())):
        rs = runs[model]
        compile_ = " / ".join(
            f"{rs[b]['compile_s']:.2g}" if ok(rs.get(b)) else "–" for b in backends
        )
        call = " / ".join(fmt_us(rs[b]["call_us"]) if ok(rs.get(b)) else "–" for b in backends)
        params = next((r["n_params"] for r in rs.values() if ok(r)), "?")
        row = [model, source(model), params, compile_, call, checks(rs)]
        lines.append("| " + " | ".join(map(str, row)) + " |")
        if REFERENCE in backends and all(ok(rs.get(b)) for b in backends):
            for b in backends:
                log_call[b].append(np.log(rs[b]["call_us"]))
                log_compile[b].append(np.log(rs[b]["compile_s"]))
            fastest[min(backends, key=lambda b: rs[b]["call_us"])] += 1

    n = len(log_call.get(REFERENCE, []))
    if n:
        lines += [
            "",
            f"Geometric means over the {n} models every backend ran:",
            "",
            "| backend | µs per logp+grad | compile s | fastest on "
            "| LLVM serial speedup per call (range) | LLVM serial speedup compiling |",
            "|---|---|---|---|---|---|",
        ]
        for b in backends:
            call_ratio = np.array(log_call[b]) - np.array(log_call[REFERENCE])
            compile_ratio = np.array(log_compile[b]) - np.array(log_compile[REFERENCE])
            if b == REFERENCE:
                speedup = compile_speedup = "–"
            else:
                lo, mid, hi = np.exp([call_ratio.min(), call_ratio.mean(), call_ratio.max()])
                speedup = f"{mid:.2f}x ({lo:.2f}–{hi:.1f}x)"
                compile_speedup = f"{np.exp(compile_ratio.mean()):.2f}x"
            row = [
                LABELS[b],
                f"{np.exp(np.mean(log_call[b])):.1f}",
                f"{np.exp(np.mean(log_compile[b])):.3f}",
                fastest[b],
                speedup,
                compile_speedup,
            ]
            lines.append("| " + " | ".join(map(str, row)) + " |")
    lines += [
        "",
        "Checks: *PyTensor*: largest relative difference of logp and gradient between LLVM "
        "serial and LLVM parallel/numba/JAX/JAX serial. *port*: difference between Stan's and PyMC's change of the log density "
        "between two points (Jacobians left out). *stanli*: largest relative difference of "
        "stanli's logp and gradient from BridgeStan's.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--write", action="store_true", help="write DIRECTORY/report.md")
    args = parser.parse_args(argv)
    for directory in args.directory:
        env_file = directory / "environment.json"
        env = json.loads(env_file.read_text()) if env_file.exists() else None
        text = report(load(directory), env)
        print(text)
        if args.write:
            (directory / "report.md").write_text(text)


if __name__ == "__main__":
    main()
