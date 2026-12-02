"""Charts for the lenpred benchmark.

Reads ONLY ``results/benchmark_dolly15k.json``; every number drawn comes from it.
After layout, a guard measures every text artist in display space: figures are
widened until nothing crosses the canvas edge, and overlapping text is reported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.text import Text  # noqa: E402

DPI = 240
INK = "#191919"
INK_2 = "#666666"
GRID = "#e4e4e4"
SURFACE = "#ffffff"
# Categorical slots in fixed order (validated reference palette), one per entity.
COLORS = {
    "lenpred_aged": "#257de0",  # blue   - the proposed policy
    "fcfs": "#f47230",          # orange - baseline
    "oracle_sjf": "#00b894",    # aqua   - omniscient reference
    "sjf_pred": "#6a4ce2",      # violet - ablation (no aging)
}
STYLES = {"lenpred_aged": "-", "fcfs": "-", "oracle_sjf": (0, (4, 2)), "sjf_pred": (0, (1.5, 1.5))}
ORDER = ("fcfs", "sjf_pred", "lenpred_aged", "oracle_sjf")


def _labels(d: dict) -> dict:
    a = d["simulator"]["aging_tokens_per_sec"]
    return {
        "fcfs": "FCFS (vLLM default)",
        "sjf_pred": "lenpred (pure SJF)",
        "lenpred_aged": f"lenpred (aged, {a:g} tok/s)",
        "oracle_sjf": "Oracle SJF (true lengths)",
    }


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )


def _fmt_s(v: float) -> str:
    if v < 1:
        return f"{v * 1000:.0f} ms"
    if v < 10:
        return f"{v:.1f} s"
    return f"{v:.0f} s"


# ------------------------------------------------------------------ guards
def _hidden_tick_labels(fig) -> set:
    """Tick labels matplotlib keeps for ticks outside the view limits (never drawn)."""
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = (hi - lo) * 1e-9
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tick.get_loc()
                if loc is None or not (lo - tol <= loc <= hi + tol):
                    hidden.update((tick.label1, tick.label2))
                elif not tick.label2.get_visible():
                    hidden.add(tick.label2)
    return hidden


def _text_boxes(fig):
    r = fig.canvas.get_renderer()
    hidden = _hidden_tick_labels(fig)
    out = []
    for t in fig.findobj(Text):
        if t in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        out.append((t, Text.get_window_extent(t, renderer=r)))
    return out


def _repel_vertical(ax, texts, min_gap_px: float = 2.0) -> None:
    """Push same-column direct labels apart vertically (display space)."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = sorted(texts, key=lambda t: t.get_window_extent(r).y0)
    inv = ax.transData.inverted()
    for lo, hi in zip(items, items[1:]):
        b_lo, b_hi = lo.get_window_extent(r), hi.get_window_extent(r)
        overlap = b_lo.y1 + min_gap_px - b_hi.y0
        if overlap > 0:
            x_disp, y_disp = ax.transData.transform(hi.get_position())
            hi.set_position(inv.transform((x_disp, y_disp + overlap)))


def _place_annotations(ax, anns, obstacles=()) -> None:
    """Greedy label placement: for each point label try candidate offsets (growing
    radius, 8 directions) and keep the first whose box hits no placed label, no
    data marker and no obstacle artist (legend, callout). Leader lines keep each
    label tied to its point. Annotations are excluded from the layout engine."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    taken = [o.get_window_extent(r) for o in obstacles]
    pts = [ax.transData.transform(a.xy) for a in anns]
    marker_r = 5.0 * fig.dpi / 72.0
    dirs = [(-1, 1), (1, 1), (1, -1), (-1, -1), (0, 1.3), (0, -1.3), (1.3, 0), (-1.3, 0),
            (-0.5, 1.2), (0.5, 1.2), (0.5, -1.2), (-0.5, -1.2)]
    ax_box = ax.get_window_extent(r)
    for a in anns:
        a.set_in_layout(False)
        best = None
        for radius in (7, 12, 18, 26, 36, 48, 62, 80, 100):
            for ux, uy in dirs:
                dx, dy = ux * radius, uy * radius
                a.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
                a.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")
                a.xyann = (dx, dy)
                b = Text.get_window_extent(a, r)  # text only, not the leader line
                inside = (b.x0 >= ax_box.x0 and b.x1 <= ax_box.x1
                          and b.y0 >= ax_box.y0 and b.y1 <= ax_box.y1)
                hits_marker = any(
                    b.x0 - marker_r < px < b.x1 + marker_r and b.y0 - marker_r < py < b.y1 + marker_r
                    for px, py in pts
                )
                if inside and not hits_marker and not any(b.overlaps(t) for t in taken):
                    best = b
                    break
            if best is not None:
                break
        if best is None:  # fall back to the default offset; the guard will report it
            a.xyann = (-7, 7)
            best = Text.get_window_extent(a, r)
        taken.append(best)


def guard_and_save(fig, path: Path, max_iter: int = 6) -> list[str]:
    """Widen the figure until no text crosses the canvas; save; return overlaps."""
    for _ in range(max_iter):
        fig.canvas.draw()
        W, H = fig.canvas.get_width_height()
        boxes = _text_boxes(fig)
        over_r = max((b.x1 - W for _, b in boxes), default=0.0)
        over_l = max((-b.x0 for _, b in boxes), default=0.0)
        over = max(over_r, over_l)
        if over <= 0.5:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * (1.0 + over / W) + 0.15, h)
    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()
    boxes = _text_boxes(fig)
    problems = []
    for t, b in boxes:
        if b.x0 < -0.5 or b.x1 > W + 0.5 or b.y0 < -0.5 or b.y1 > H + 0.5:
            problems.append(f"clipped: {t.get_text()!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ti, bi), (tj, bj) = boxes[i], boxes[j]
            if bi.overlaps(bj) and bi.width > 0 and bj.width > 0:
                # ignore ticks sharing an axis with themselves (identical text objects)
                problems.append(f"overlap: {ti.get_text()!r} x {tj.get_text()!r}")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return problems


# ------------------------------------------------------------------ figure 1
def plot_ttft_overload(d: dict, path: Path) -> list[str]:
    _style()
    lab = _labels(d)
    sweep = d["load_sweep"]
    loads = [float(x) for x in sweep["load_factors"]]
    res = sweep["results"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.0), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25]}
    )
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.08, wspace=0.06)

    # Left: p50 TTFT vs load
    end_labels = []
    for pol in ORDER:
        ys = [res[f"{lf:.1f}"][pol]["ttft_p50_s"] for lf in loads]
        ax1.plot(loads, ys, color=COLORS[pol], ls=STYLES[pol], lw=2, marker="o", ms=5,
                 mec=SURFACE, mew=1.2, label=lab[pol], zorder=3)
        end_labels.append(
            ax1.text(loads[-1] + 0.03, ys[-1], _fmt_s(ys[-1]), color=INK, fontsize=8,
                     va="center", ha="left")
        )
    ax1.set_yscale("log")
    ax1.axvline(1.0, color=INK_2, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax1.text(1.0, 1.0, " capacity (1.0×)", transform=ax1.get_xaxis_transform(),
             fontsize=7.5, color=INK_2, va="top", ha="left")
    ax1.set_xticks(loads, [f"{x:.1f}×" for x in loads])
    ax1.set_xlim(loads[0] - 0.05, loads[-1] + 0.2)
    ax1.set_xlabel("Offered load (× sustainable request rate)")
    ax1.set_ylabel("Median time-to-first-token (s, log scale)")
    ax1.set_title(f"Median TTFT vs load  ·  n={sweep['n_requests']:,} requests per point")
    ax1.grid(True, axis="y", which="major")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))
    _repel_vertical(ax1, end_labels)

    # Right: tail breakdown under heavy overload
    b = d["overload_burst"]
    br = b["results"]
    cats = [
        ("ttft_p50_s", "p50"),
        ("ttft_p95_s", "p95"),
        ("ttft_p99_s", "p99"),
        ("short_ttft_p50_s", f"short p50\n(≤{d['simulator']['config']['short_max_tokens']} tok, "
                             f"n={br['fcfs']['n_short']})"),
        ("long_ttft_p95_s", f"long p95\n(≥{d['simulator']['config']['long_min_tokens']} tok, "
                            f"n={br['fcfs']['n_long']})"),
    ]
    x = np.arange(len(cats))
    w = 0.2
    for k, pol in enumerate(ORDER):
        vals = [br[pol][key] for key, _ in cats]
        xs = x + (k - 1.5) * w
        ax2.bar(xs, vals, width=w * 0.88, color=COLORS[pol], label=lab[pol], zorder=3)
        for xi, v in zip(xs, vals):
            ax2.text(xi, v * 1.12, _fmt_s(v), rotation=90, ha="center", va="bottom",
                     fontsize=6.6, color=INK)
    ax2.set_yscale("log")
    lo = min(br[p][k] for p in ORDER for k, _ in cats)
    hi = max(br[p][k] for p in ORDER for k, _ in cats)
    ax2.set_ylim(lo / 2.0, hi * 9.0)
    ax2.set_xticks(x, [c for _, c in cats])
    ax2.set_ylabel("Time-to-first-token (s, log scale)")
    ax2.set_title(
        f"Heavy overload ({b['load_factor']:.1f}× load, n={b['n_requests']:,}): TTFT tail breakdown"
    )
    ax2.grid(True, axis="y", which="major")
    ax2.legend(loc="upper left", ncol=2)

    fig.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))
    fig.text(
        0.006, 0.008,
        "databricks-dolly-15k held-out test prompts · identical Poisson arrivals per policy · "
        "vLLM-style continuous-batching replay model (not GPU wall-clock)",
        fontsize=7.2, color=INK_2, ha="left", va="bottom",
    )
    return guard_and_save(fig, path)


# ------------------------------------------------------------------ figure 2
def plot_predictor_and_cdf(d: dict, path: Path) -> list[str]:
    _style()
    lab = _labels(d)
    b = d["overload_burst"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.08, wspace=0.06)

    # Left: empirical CDF of TTFT
    for pol in ("fcfs", "lenpred_aged", "oracle_sjf"):
        v = np.sort(np.asarray(b["ttft_per_request_s"][pol]))
        y = np.arange(1, len(v) + 1) / len(v)
        ax1.step(v, y, where="post", color=COLORS[pol], ls=STYLES[pol], lw=2, label=lab[pol])
    ax1.set_xscale("log")
    ax1.set_ylim(0, 1.0)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 0.9, 1.0], ["0", "25%", "50%", "75%", "90%", "100%"])
    ax1.grid(True, which="major")
    ax1.set_xlabel("Time-to-first-token (s, log scale)")
    ax1.set_ylabel("Share of requests with TTFT ≤ x")
    ax1.set_title(
        f"TTFT empirical CDF · {b['load_factor']:.1f}× load · n={b['n_requests']:,} per policy"
    )
    ax1.legend(loc="upper left")

    # Right: aging trade-off
    ag = d["aging_sweep"]
    sel = d["simulator"]["aging_tokens_per_sec"]
    rates = ag["aging_tokens_per_sec"]
    p50 = [ag["results"][f"{a:g}"]["ttft_p50_s"] for a in rates]
    p99 = [ag["results"][f"{a:g}"]["ttft_p99_s"] for a in rates]
    ax2.plot(p50, p99, color=COLORS["lenpred_aged"], lw=2, marker="o", ms=6, mec=SURFACE,
             mew=1.2, zorder=3, label="lenpred (aged), aging-rate sweep")
    anns = []
    for a, xv, yv in zip(rates, p50, p99):
        is_sel = a == sel
        anns.append(ax2.annotate(
            f"{a:g}", (xv, yv), xytext=(-7, 6), textcoords="offset points", fontsize=7.8,
            ha="right", va="bottom", color=INK, fontweight="bold" if is_sel else "normal",
            arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.5, shrinkA=0, shrinkB=3),
        ))
        if is_sel:
            ax2.scatter([xv], [yv], s=150, facecolor="none", edgecolor=INK, lw=1.2, zorder=4,
                        label=f"selected on val split ({a:g} tok/s)")
    ref = ag["reference"]
    for pol, mk in (("fcfs", "s"), ("oracle_sjf", "D")):
        ax2.scatter([ref[pol]["ttft_p50_s"]], [ref[pol]["ttft_p99_s"]], marker=mk, s=60,
                    color=COLORS[pol], edgecolor=SURFACE, lw=1.0, zorder=4, label=lab[pol])
    ax2.set_xscale("log")
    xs_all = p50 + [ref[p]["ttft_p50_s"] for p in ("fcfs", "oracle_sjf")]
    ys_all = p99 + [ref[p]["ttft_p99_s"] for p in ("fcfs", "oracle_sjf")]
    ax2.set_xlim(min(xs_all) / 1.6, max(xs_all) * 3.2)
    ax2.set_ylim(0, max(ys_all) * 1.18)
    ax2.grid(True, which="major")
    ax2.set_xlabel("Median TTFT, p50 (s, log scale)  ← better")
    ax2.set_ylabel("Tail TTFT, p99 (s)  ↓ better")
    ax2.set_title("Aging trade-off: p50 vs p99 TTFT (label = aging tok/s)")
    leg = ax2.legend(loc="upper right")

    pt = d["predictor"]["test"]
    lat = d["predictor"]["latency_single_request_ms"]
    callout = (
        f"Length predictor (test n={pt['n']:,})\n"
        f"Spearman ρ = {pt['spearman_rho']:.3f} · Kendall τ = {pt['kendall_tau']:.3f}\n"
        f"within 2× = {pt['within_2x']:.0%} · median AE = {pt['median_ae_tokens']:.0f} tok\n"
        f"CPU latency p50 = {lat['p50_ms']:.3f} ms · p95 = {lat['p95_ms']:.3f} ms"
    )
    callout_artist = ax2.text(0.98, 0.04, callout, transform=ax2.transAxes, ha="right", va="bottom",
             fontsize=7.6, color=INK, linespacing=1.45,
             bbox=dict(boxstyle="round,pad=0.5", fc="#f5f5f5", ec=GRID, lw=0.8))
    fig.get_layout_engine().set(rect=(0, 0.045, 1, 0.955))
    fig.canvas.draw()  # settle the layout before measuring label positions
    fig.set_layout_engine("none")  # freeze it so label placement stays valid
    _place_annotations(ax2, anns, obstacles=(leg, callout_artist))
    fig.text(
        0.006, 0.008,
        "Aging sweep and CDF use the same held-out burst workload; the aging rate was selected on a "
        "validation-split workload (" + d["aging_tuning_val"]["rule"] + ").",
        fontsize=7.2, color=INK_2, ha="left", va="bottom",
    )
    return guard_and_save(fig, path)


def render_all(json_path: Path | str, out_dir: Path | str | None = None) -> list[Path]:
    json_path = Path(json_path)
    out_dir = Path(out_dir) if out_dir else json_path.parent
    d = json.loads(json_path.read_text())
    outs = []
    for fn, name in (
        (plot_ttft_overload, "ttft_overload_comparison.png"),
        (plot_predictor_and_cdf, "predictor_and_cdf.png"),
    ):
        p = out_dir / name
        problems = fn(d, p)
        for msg in problems:
            print(f"      [layout warning] {name}: {msg}", file=sys.stderr)
        outs.append(p)
    return outs


if __name__ == "__main__":
    render_all(sys.argv[1] if len(sys.argv) > 1 else "results/benchmark_dolly15k.json")
