"""The HTML report: one self-contained file with inline SVG plots, no dependencies.

* Summary: the geometric means of the call and compile times as ranked bars, the
  LLVM backends highlighted.
* Per model: heatmaps of every backend's time relative to LLVM serial, on a
  diverging scale (blue: faster than LLVM serial, red: slower).
* The tables of the markdown report.

Hovering a bar or a cell shows its numbers. Follows the OS light/dark setting.
"""

from __future__ import annotations

import html
import math
import re

import numpy as np

from bench.report import (
    CHECKS_TEXT,
    LABELS,
    METRICS,
    REFERENCE,
    Summary,
    Table,
    checks_table,
    fmt_ratio,
    fmt_value,
    machine,
    metric_table,
    ratio_text,
    summary_table,
)

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
#: the LLVM backends are the subject; the others are context
EMPHASIS = ("LLVM_SERIAL", "LLVM_PARALLEL")
#: diverging scale: (pole faster, neutral, pole slower) per mode
DIVERGING = {
    "light": ("#0f4a96", "#efefef", "#940216"),
    "dark": ("#519ced", "#383838", "#eb6263"),
}
#: ratios beyond this get the full pole color
RATIO_LIMIT = 30.0


# -- color ----------------------------------------------------------------------


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _unlin(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * abs(c) ** (1 / 2.4) - 0.055


_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


def oklab(hex_: str) -> np.ndarray:
    rgb = [_lin(int(hex_[i : i + 2], 16) / 255) for i in (1, 3, 5)]
    return _M2 @ np.cbrt(_M1 @ rgb)


def to_hex(lab: np.ndarray) -> str:
    rgb = np.linalg.inv(_M1) @ (np.linalg.inv(_M2) @ lab) ** 3
    return "#" + "".join(f"{round(min(max(_unlin(c), 0), 1) * 255):02x}" for c in rgb)


def diverging(ratio: float, mode: str) -> tuple[str, str]:
    """Fill and text color of a cell for `ratio` (backend / LLVM serial)."""
    fast, mid, slow = DIVERGING[mode]
    t = max(-1.0, min(1.0, math.log(ratio) / math.log(RATIO_LIMIT)))
    a, b = oklab(mid), oklab(slow if t > 0 else fast)
    lab = a + abs(t) * (b - a)
    if mode == "light":
        ink = "#191919" if lab[0] > 0.62 else "#ffffff"
    else:
        ink = "#efefef" if lab[0] < 0.62 else "#0b0b0b"
    return to_hex(lab), ink


# -- plots ----------------------------------------------------------------------


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def prose(text: str) -> str:
    """Markdown prose, `*emphasis*` only, as HTML."""
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc(text))


def nice_ticks(vmax: float, n: int = 5) -> list[float]:
    step = 10 ** math.floor(math.log10(vmax / n))
    for m in (1, 2, 2.5, 5, 10):
        if vmax / (m * step) <= n:
            step *= m
            break
    return [
        i * step
        for i in range(int(vmax / step) + 2)
        if i * step <= vmax * 1.0001 + step
    ]


def bar_chart(s: Summary, metric: str) -> str:
    """Ranked horizontal bars of the geometric means, LLVM highlighted."""
    name, unit = METRICS[metric]
    values = sorted((s.geomean[metric][b], b) for b in s.backends)
    label_w, plot_w, bar_h, gap, top = 110, 300, 18, 8, 8
    ticks = nice_ticks(max(v for v, _ in values))
    xmax = ticks[-1]
    height = top + len(values) * (bar_h + gap) + 24
    out = [
        (
            f'<svg class="chart" viewBox="0 0 {label_w + plot_w + 60} {height}" role="img" '
            f'aria-label="{esc(name)}, geometric mean per backend">'
        )
    ]
    for t in ticks:
        x = label_w + plot_w * t / xmax
        out.append(
            f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 4}" y2="{height - 20}"/>'
        )
        out.append(
            f'<text class="tick" x="{x:.1f}" y="{height - 6}" text-anchor="middle">{t:g}</text>'
        )
    for i, (v, b) in enumerate(values):
        y = top + i * (bar_h + gap)
        x0, x1 = label_w, label_w + max(plot_w * v / xmax, 1)
        r = min(4, x1 - x0)
        cls = "bar emph" if b in EMPHASIS else "bar"
        tip = f"{LABELS[b]}: {fmt_value(v, metric)} {unit} (geometric mean)"
        if b != REFERENCE:
            tip += f", {fmt_ratio(v / s.geomean[metric][REFERENCE])} the time of {LABELS[REFERENCE]}"
        out.append(f'<g class="mark" data-tip="{esc(tip)}">')
        out.append(
            f'<rect class="hit" x="0" y="{y - gap / 2}" width="{label_w + plot_w + 60}" '
            f'height="{bar_h + gap}"/>'
        )
        out.append(
            f'<path class="{cls}" d="M{x0},{y} H{x1 - r:.1f} Q{x1:.1f},{y} {x1:.1f},{y + r} '
            f'V{y + bar_h - r} Q{x1:.1f},{y + bar_h} {x1 - r:.1f},{y + bar_h} H{x0} Z"/>'
        )
        out.append(
            f'<text class="label" x="{label_w - 8}" y="{y + bar_h / 2}" text-anchor="end" '
            f'dominant-baseline="central">{esc(LABELS[b])}</text>'
        )
        out.append(
            f'<text class="value" x="{x1 + 6:.1f}" y="{y + bar_h / 2}" '
            f'dominant-baseline="central">{fmt_value(v, metric)}</text>'
        )
        out.append("</g>")
    out.append(
        f'<line class="axis" x1="{label_w}" x2="{label_w}" y1="{top - 4}" y2="{height - 20}"/>'
    )
    out.append("</svg>")
    return "\n".join(out)


def heatmap(s: Summary, metric: str) -> str:
    """Models x backends, each cell the backend's time relative to LLVM serial."""
    _, unit = METRICS[metric]
    others = [b for b in s.backends if b != REFERENCE]
    label_w, cell_w, cell_h, gap, top = 160, 78, 24, 2, 34
    width = label_w + len(others) * cell_w
    height = top + len(s.models) * cell_h
    out = [
        (
            f'<svg class="chart heat" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{esc(METRICS[metric][0])} relative to {LABELS[REFERENCE]}, per model">'
        )
    ]
    for j, b in enumerate(others):
        x = label_w + j * cell_w + cell_w / 2
        out.append(
            f'<text class="label" x="{x}" y="{top - 10}" text-anchor="middle">{esc(LABELS[b])}</text>'
        )
    for i, m in enumerate(s.models):
        y = top + i * cell_h
        out.append(
            f'<text class="label" x="{label_w - 8}" y="{y + cell_h / 2}" text-anchor="end" '
            f'dominant-baseline="central">{esc(m)}</text>'
        )
        ref = s.value(m, REFERENCE, metric)
        for j, b in enumerate(others):
            x = label_w + j * cell_w
            v = s.value(m, b, metric)
            box = (
                f'x="{x + gap / 2}" y="{y + gap / 2}" width="{cell_w - gap}" '
                f'height="{cell_h - gap}" rx="3"'
            )
            if v is None or ref is None:
                out.append(f'<rect class="empty" {box}/>')
                out.append(
                    f'<text class="tick" x="{x + cell_w / 2}" y="{y + cell_h / 2}" '
                    f'text-anchor="middle" dominant-baseline="central">{esc(s.cell(m, b, metric))}</text>'
                )
                continue
            ratio = v / ref
            (fl, tl), (fd, td) = diverging(ratio, "light"), diverging(ratio, "dark")
            tip = (
                f"{m}, {LABELS[b]}: {fmt_value(v, metric)} {unit}, "
                f"{LABELS[REFERENCE]}: {fmt_value(ref, metric)} {unit} ({fmt_ratio(ratio)})"
            )
            out.append(
                f'<g class="mark cell" style="--f:{fl};--t:{tl};--fd:{fd};--td:{td}" '
                f'data-tip="{esc(tip)}">'
            )
            out.append(f"<rect {box}/>")
            out.append(
                f'<text x="{x + cell_w / 2}" y="{y + cell_h / 2}" text-anchor="middle" '
                f'dominant-baseline="central">{fmt_ratio(ratio)}</text>'
            )
            out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def legend() -> str:
    """The diverging scale as a strip, with ratio ticks."""
    stops = [1 / RATIO_LIMIT, 1 / 10, 1 / 3, 1, 3, 10, RATIO_LIMIT]
    width, strip_w, x0, n = 420, 360, 30, 48
    out = [
        (
            f'<svg class="chart legend" viewBox="0 0 {width} 58" role="img" '
            f'aria-label="color scale: blue faster than {LABELS[REFERENCE]}, red slower">'
        )
    ]
    for k in range(n):
        ratio = RATIO_LIMIT ** (2 * (k + 0.5) / n - 1)
        (fl, _), (fd, _) = diverging(ratio, "light"), diverging(ratio, "dark")
        out.append(
            f'<rect class="swatch" style="--f:{fl};--fd:{fd}" x="{x0 + k * strip_w / n:.2f}" '
            f'y="18" width="{strip_w / n + 0.5:.2f}" height="12"/>'
        )
    for r in stops:
        x = x0 + strip_w * (math.log(r) / math.log(RATIO_LIMIT) + 1) / 2
        out.append(
            f'<text class="tick" x="{x:.1f}" y="44" text-anchor="middle">{fmt_ratio(r)}</text>'
        )
    out.append(
        f'<text class="tick" x="{x0}" y="10">← faster than {esc(LABELS[REFERENCE])}</text>'
    )
    out.append(
        f'<text class="tick" x="{x0 + strip_w}" y="10" text-anchor="end">slower →</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


# -- page -----------------------------------------------------------------------


def html_table(t: Table) -> str:
    def cells(row, tag):
        return "".join(
            f'<{tag} class="{"num" if a == "r" else ""}">{esc(c)}</{tag}>'
            for c, a in zip(row, t.align, strict=True)
        )

    body = "".join(f"<tr>{cells(r, 'td')}</tr>" for r in t.rows)
    return f"<table><thead><tr>{cells(t.headers, 'th')}</tr></thead><tbody>{body}</tbody></table>"


CSS = """
.viz-root {
  color-scheme: light;
  --surface-1: #ffffff; --page: #f9f9f9;
  --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --accent: #257de0; --muted: #b5b5b5;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-1: #191919; --page: #0b0b0b;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --accent: #338ced; --muted: #5e5e5e;
  }
  :root:where(:not([data-theme="light"])) .cell rect,
  :root:where(:not([data-theme="light"])) .swatch { fill: var(--fd); }
  :root:where(:not([data-theme="light"])) .cell text { fill: var(--td); }
}
body { margin: 0; background: var(--page); }
.viz-root { background: var(--page); color: var(--text-primary); font-family: FONT;
  font-size: 14px; line-height: 1.45; padding: 24px; max-width: 1120px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 6px; }
h2 { font-size: 17px; margin: 32px 0 4px; }
h3 { font-size: 14px; margin: 0 0 2px; }
p { margin: 4px 0 12px; }
.meta, .note { color: var(--text-secondary); font-size: 12.5px; }
.cards { display: flex; flex-wrap: wrap; gap: 16px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 8px;
  padding: 14px 16px; flex: 1 1 420px; min-width: 0; }
.card .note { margin: 0 0 8px; }
svg.chart { width: 100%; height: auto; display: block; font-family: FONT; }
svg.heat { max-width: 720px; }
svg.legend { max-width: 420px; margin-top: 8px; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.tick { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
.label { fill: var(--text-primary); font-size: 12px; }
.value { fill: var(--text-primary); font-size: 12px; font-variant-numeric: tabular-nums; }
.bar { fill: var(--muted); }
.bar.emph { fill: var(--accent); }
.hit { fill: transparent; }
.mark:hover .bar { opacity: 0.8; }
.cell rect, .swatch { fill: var(--f); }
.cell text { fill: var(--t); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.cell:hover rect { stroke: var(--text-primary); stroke-width: 1.5; }
.empty { fill: var(--surface-1); stroke: var(--border); }
table { border-collapse: collapse; background: var(--surface-1); font-size: 12.5px;
  border: 1px solid var(--border); border-radius: 8px; margin: 8px 0 4px; }
th, td { padding: 4px 10px; text-align: left; border-bottom: 1px solid var(--grid); }
th { color: var(--text-secondary); font-weight: 600; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
tbody tr:hover { background: var(--grid); }
.scroll { overflow-x: auto; }
#tip { position: fixed; pointer-events: none; display: none; background: var(--surface-1);
  color: var(--text-primary); border: 1px solid var(--border); border-radius: 6px;
  padding: 6px 9px; font-size: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.15); max-width: 360px; }
""".replace("FONT", FONT)

JS = """
const tip = document.getElementById("tip");
document.querySelectorAll("[data-tip]").forEach(el => {
  el.addEventListener("mousemove", e => {
    tip.textContent = el.dataset.tip;
    tip.style.display = "block";
    const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + "px";
    tip.style.top = (e.clientY + 14) + "px";
  });
  el.addEventListener("mouseleave", () => { tip.style.display = "none"; });
});
"""


def html_report(s: Summary, title: str) -> str:
    ref = LABELS[REFERENCE]
    parts = [f"<h1>{esc(title)}</h1>"]
    parts += [f'<p class="meta">{esc(line)}</p>' for line in machine(s.env)]
    if s.complete:
        parts += [
            "<h2>Summary</h2>",
            f'<p class="note">{prose(ratio_text(s))}</p>',
            '<div class="cards">',
        ]
        for metric, (name, unit) in METRICS.items():
            parts += [
                '<div class="card">',
                f"<h3>{esc(name)}</h3>",
                (
                    f'<p class="note">geometric mean over {len(s.complete)} models, {unit}; '
                    "shorter is better, LLVM highlighted</p>"
                ),
                bar_chart(s, metric),
                "</div>",
            ]
        parts += ["</div>", f'<div class="scroll">{html_table(summary_table(s))}</div>']
        parts += [
            f"<h2>Per model, relative to {esc(ref)}</h2>",
            (
                f"<p class=\"note\">Each cell: the backend's time divided by {esc(ref)}'s on the "
                f"same model. Blue: faster than {esc(ref)}, red: slower; the color saturates at "
                f"{fmt_ratio(RATIO_LIMIT)}. Hover for the times.</p>"
            ),
            legend(),
            '<div class="cards">',
        ]
        for metric, (name, _) in METRICS.items():
            parts += [
                '<div class="card">',
                f"<h3>{esc(name)}</h3>",
                heatmap(s, metric),
                "</div>",
            ]
        parts += ["</div>"]
    for metric, (name, unit) in METRICS.items():
        parts += [
            f"<h2>{esc(name)} ({unit})</h2>",
            f'<div class="scroll">{html_table(metric_table(s, metric))}</div>',
        ]
    parts += [
        "<h2>Models and checks</h2>",
        f'<p class="note">{prose(CHECKS_TEXT)}</p>',
        f'<div class="scroll">{html_table(checks_table(s))}</div>',
    ]
    body = "\n".join(parts)
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{esc(title)}</title><style>{CSS}</style></head>\n"
        f'<body><div class="viz-root">\n{body}\n<div id="tip"></div></div>'
        f"<script>{JS}</script></body></html>\n"
    )
