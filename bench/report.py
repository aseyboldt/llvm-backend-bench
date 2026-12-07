"""Summarize benchmark runs: a markdown report (readable as plain text too) and an
HTML report with plots.

python -m bench.report results/2026-12-06-linux-2core          # print the markdown
python -m bench.report results/2026-12-06-linux-2core --write  # also write report.md
                                                               # and report.html
"""

from __future__ import annotations

import argparse
import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BACKENDS = (
    "LLVM_SERIAL",
    "LLVM_PARALLEL",
    "NUMBA",
    "JAX",
    "JAX_SERIAL",
    "STAN",
    "STANLI",
)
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
#: the two timings, as (key in the runs, title, unit)
METRICS = {
    "call_us": ("Time per log density + gradient", "µs"),
    "compile_s": ("Compile time", "s"),
}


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


def fmt_value(x: float, metric: str) -> str:
    if metric == "call_us":
        return f"{x:.3g}" if x < 1000 else f"{x:.0f}"
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def fmt_diff(x: float) -> str:
    return "0" if x == 0 else f"{x:.0e}"


def fmt_ratio(x: float) -> str:
    return f"{x:.2g}x" if x < 10 else f"{x:.0f}x"


# -- the numbers ----------------------------------------------------------------


@dataclass
class Summary:
    runs: dict[str, dict[str, dict]]
    env: dict | None
    #: the backends in these results (older ones have no LLVM_PARALLEL, JAX_SERIAL)
    backends: list[str]
    #: by source, then name
    models: list[str]
    #: the models every backend ran; the geometric means are over these
    complete: list[str] = field(default_factory=list)
    #: metric -> backend -> geometric mean
    geomean: dict[str, dict[str, float]] = field(default_factory=dict)
    #: metric -> backend -> per complete model, backend / reference
    ratios: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    #: backend -> number of complete models it has the fastest call on
    fastest: dict[str, int] = field(default_factory=dict)

    def source(self, model: str) -> str:
        return next(
            (r["source"] for r in self.runs[model].values() if "source" in r), "?"
        )

    def value(self, model: str, backend: str, metric: str) -> float | None:
        r = self.runs[model].get(backend)
        return r[metric] if ok(r) else None

    def cell(self, model: str, backend: str, metric: str) -> str:
        r = self.runs[model].get(backend)
        if r is None:
            return "–"
        return fmt_value(r[metric], metric) if ok(r) else "failed"

    def fastest_on(self, model: str, metric: str) -> str | None:
        values = {b: self.value(model, b, metric) for b in self.backends}
        values = {b: v for b, v in values.items() if v is not None}
        return min(values, key=values.get) if values else None


def summarize(runs: dict[str, dict[str, dict]], env: dict | None) -> Summary:
    backends = [b for b in BACKENDS if any(b in rs for rs in runs.values())]
    s = Summary(runs, env, backends, [])
    s.models = sorted(runs, key=lambda m: (s.source(m), m.lower()))
    if REFERENCE not in backends:
        return s
    s.complete = [m for m in s.models if all(ok(runs[m].get(b)) for b in backends)]
    if not s.complete:
        return s
    for metric in METRICS:
        logs = {b: np.log([runs[m][b][metric] for m in s.complete]) for b in backends}
        s.geomean[metric] = {b: float(np.exp(v.mean())) for b, v in logs.items()}
        s.ratios[metric] = {b: np.exp(v - logs[REFERENCE]) for b, v in logs.items()}
    s.fastest = {b: 0 for b in backends}
    for m in s.complete:
        s.fastest[min(backends, key=lambda b: runs[m][b]["call_us"])] += 1
    return s


def checks(runs: dict) -> dict[str, str]:
    """Model -> the checks of `bench.report` for one model's runs, as text."""
    out = {}
    llvm = runs.get(REFERENCE)
    diffs = [
        max_rel_diff([runs[b]["logp"], *runs[b]["grad"]], [llvm["logp"], *llvm["grad"]])
        for b in BACKENDS
        if b != REFERENCE
        and b not in ("STAN", "STANLI")
        and ok(runs.get(b))
        and ok(llvm)
    ]
    diffs = [d for d in diffs if d is not None]
    out["PyTensor"] = fmt_diff(max(diffs)) if diffs else "–"
    stan, stanli = runs.get("STAN"), runs.get("STANLI")
    out["port"] = "–"
    if ok(stan):
        d = abs(stan["delta_stan"] - stan["delta_pymc"]) / max(
            1.0, abs(stan["delta_pymc"])
        )
        out["port"] = fmt_diff(d)
    out["stanli"] = "–"
    if ok(stan) and ok(stanli):
        d = max_rel_diff(stanli["grad"], stan["grad"])
        d_lp = abs(stanli["logp"] - stan["logp"]) / max(1.0, abs(stan["logp"]))
        out["stanli"] = "n/a" if d is None else fmt_diff(max(d, d_lp))
    notes = []
    if ok(llvm) and llvm.get("n_numba_fallbacks"):
        notes.append(
            "LLVM falls back to numba for " + ", ".join(llvm["numba_fallback_ops"])
        )
    failed = [LABELS.get(b, b) for b, r in runs.items() if r.get("failed")]
    if failed:
        notes.append("failed: " + ", ".join(failed))
    out["notes"] = "; ".join(notes)
    return out


# -- tables ---------------------------------------------------------------------


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    #: per column, "l" or "r"
    align: str


def machine(env: dict | None) -> list[str]:
    if not env:
        return []
    pk = env.get("packages", {})
    return [
        (
            f"Machine: {env.get('cpu')} ({env.get('cpu_count')} cores), {env.get('platform')}, "
            f"Python {env.get('python')}, {env.get('date')}."
        ),
        "Versions: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v) + ".",
    ]


def summary_table(s: Summary) -> Table:
    rows = []
    for b in s.backends:
        row = [LABELS[b]]
        for metric in METRICS:
            r = s.ratios[metric][b]
            row.append(fmt_value(s.geomean[metric][b], metric))
            if b == REFERENCE:
                row.append("–")
            elif metric == "call_us":
                row.append(
                    f"{fmt_ratio(np.exp(np.log(r).mean()))} ({fmt_ratio(r.min())}–{fmt_ratio(r.max())})"
                )
            else:
                row.append(fmt_ratio(np.exp(np.log(r).mean())))
        row.append(str(s.fastest[b]))
        rows.append(row)
    ref = LABELS[REFERENCE]
    headers = [
        "backend",
        "µs per call",
        f"vs {ref} (range)",
        "compile s",
        f"vs {ref}",
        "fastest on",
    ]
    return Table(headers, rows, "lrrrrr")


def metric_table(s: Summary, metric: str) -> Table:
    rows = []
    for m in s.models:
        fastest = s.fastest_on(m, metric)
        cells = [s.cell(m, b, metric) for b in s.backends]
        rows.append([m, *cells, LABELS[fastest] if fastest else "–"])
    headers = ["model", *(LABELS[b] for b in s.backends), "fastest"]
    return Table(headers, rows, "l" + "r" * len(s.backends) + "l")


def checks_table(s: Summary) -> Table:
    rows = []
    for m in s.models:
        c = checks(s.runs[m])
        params = next((r["n_params"] for r in s.runs[m].values() if ok(r)), "?")
        rows.append(
            [
                m,
                s.source(m),
                str(params),
                c["PyTensor"],
                c["port"],
                c["stanli"],
                c["notes"],
            ]
        )
    return Table(
        ["model", "source", "params", "PyTensor", "port", "stanli", "notes"],
        rows,
        "llrrrrl",
    )


CHECKS_TEXT = (
    "*PyTensor*: largest relative difference of logp and gradient between "
    f"{LABELS[REFERENCE]} and the other PyTensor backends. *port*: difference between "
    "Stan's and PyMC's change of the log density between two points (Jacobians left out), "
    "relative to the change where that is above 1. "
    "*stanli*: largest relative difference of stanli's logp and gradient from BridgeStan's."
)


def ratio_text(s: Summary) -> str:
    return (
        f"Geometric means over the {len(s.complete)} models every backend ran. "
        f"*vs {LABELS[REFERENCE]}*: how many times longer the backend takes than "
        f"{LABELS[REFERENCE]} (above 1x: {LABELS[REFERENCE]} is faster), the geometric mean "
        "of the per-model ratios and their range. *fastest on*: the number of models where "
        "the backend has the fastest call."
    )


def markdown_table(t: Table) -> list[str]:
    """A markdown table with padded columns, so it reads as plain text too."""
    widths = [max(len(c) for c in col) for col in zip(t.headers, *t.rows, strict=True)]

    def line(cells):
        padded = [
            c.ljust(w) if a == "l" else c.rjust(w)
            for c, w, a in zip(cells, widths, t.align, strict=True)
        ]
        return "| " + " | ".join(padded) + " |"

    rule = (
        "|"
        + "|".join(
            ("-" * (w + 1) + ":") if a == "r" else (":" + "-" * (w + 1))
            for w, a in zip(widths, t.align, strict=True)
        )
        + "|"
    )
    return [line(t.headers), rule, *map(line, t.rows)]


def wrap(text: str) -> str:
    return textwrap.fill(text, 88, break_on_hyphens=False)


def report(s: Summary, title: str = "Benchmark results") -> str:
    lines = [f"# {title}", ""]
    if s.env:
        lines += [f"{wrap(line)}\n" for line in machine(s.env)]
    if s.complete:
        lines += [
            "## Summary",
            "",
            wrap(ratio_text(s)),
            "",
            *markdown_table(summary_table(s)),
            "",
        ]
    for metric, (name, unit) in METRICS.items():
        lines += [
            f"## {name} ({unit})",
            "",
            *markdown_table(metric_table(s, metric)),
            "",
        ]
    lines += [
        "## Models and checks",
        "",
        wrap(CHECKS_TEXT),
        "",
        *markdown_table(checks_table(s)),
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument(
        "--write",
        action="store_true",
        help="write DIRECTORY/report.md and DIRECTORY/report.html",
    )
    args = parser.parse_args(argv)
    for directory in args.directory:
        env_file = directory / "environment.json"
        env = json.loads(env_file.read_text()) if env_file.exists() else None
        s = summarize(load(directory), env)
        title = f"Benchmark results: {directory.resolve().name}"
        text = report(s, title)
        print(text)
        if args.write:
            from bench.report_html import html_report

            (directory / "report.md").write_text(text)
            (directory / "report.html").write_text(html_report(s, title))


if __name__ == "__main__":
    main()
