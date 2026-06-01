"""Render the demo evaluation results into a paper-quality figure set.

Inputs:
    outputs/logs/demo/eval_table.csv   (5 methods × 7 metrics)
    outputs/logs/demo/history.json     (loss / val_sum_rate per epoch)

Outputs (all written to outputs/figures/):
    fig_sum_rate_bar.png
    fig_rel_to_ls_bar.png
    fig_sic_fail_bar.png
    fig_latency_bar.png
    fig_training_curve.png
    fig_radar_overview.png
    fig_summary_panel.png   (a single 2x3 panel containing the above)

Run:
    python scripts/visualize_results.py
    python scripts/visualize_results.py --logs outputs/logs/demo \
        --figures outputs/figures
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Method-specific colors / order (consistent across all figures).
METHOD_ORDER = [
    "Random",
    "Channel-Gap",
    "Local-Search",
    "Transformer (ours, no NTN side-info)",
    "Transformer (ours, with NTN tokens)",
]
METHOD_SHORT = {
    "Random": "Random",
    "Channel-Gap": "Ch-Gap",
    "Local-Search": "Local-Srch",
    "Transformer (ours, no NTN side-info)": "Trans\n(no NTN)",
    "Transformer (ours, with NTN tokens)": "Trans\n+NTN",
}
METHOD_COLOR = {
    "Random": "#9aa0a6",
    "Channel-Gap": "#5b8def",
    "Local-Search": "#1f8a4d",
    "Transformer (ours, no NTN side-info)": "#f4a261",
    "Transformer (ours, with NTN tokens)": "#d62728",
}


# ---------------------------------------------------------------------------
@dataclass
class Row:
    method: str
    n_samples: int
    sum_rate_mean: float
    sum_rate_std: float
    feasibility_rate: float
    sic_fail_rate: float
    duplicate_rate: float
    inference_ms_per_sample: float
    rel_to_local_search: float


def _load_rows(csv_path: Path) -> list[Row]:
    rows: list[Row] = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            def _f(k):
                v = r[k]
                return float("nan") if v in ("", "nan") else float(v)
            rows.append(Row(
                method=r["method"],
                n_samples=int(_f("n_samples")),
                sum_rate_mean=_f("sum_rate_mean"),
                sum_rate_std=_f("sum_rate_std"),
                feasibility_rate=_f("feasibility_rate"),
                sic_fail_rate=_f("sic_fail_rate"),
                duplicate_rate=_f("duplicate_rate"),
                inference_ms_per_sample=_f("inference_ms_per_sample"),
                rel_to_local_search=_f("rel_to_local_search"),
            ))
    # sort according to METHOD_ORDER (unknown methods appended)
    rows.sort(key=lambda r: METHOD_ORDER.index(r.method) if r.method in METHOD_ORDER else 999)
    return rows


# ---------------------------------------------------------------------------
# Individual plots
# ---------------------------------------------------------------------------

def _bar_with_value(ax, xs, ys, colors, fmt="{:.2f}", err=None):
    bars = ax.bar(xs, ys, color=colors, edgecolor="white", linewidth=1.2,
                  yerr=err, capsize=4, error_kw=dict(ecolor="#444", lw=1, alpha=0.7))
    finite = [v for v in ys if math.isfinite(v)]
    span = max(finite) - min(finite) if finite else 1.0
    pad = max(span, max(finite) if finite else 1.0) * 0.04
    for bar, v in zip(bars, ys):
        if not math.isfinite(v):
            continue
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + pad,
                fmt.format(v), ha="center", va="bottom", fontsize=9)
    return bars


def plot_sum_rate(ax, rows: list[Row]):
    xs = [METHOD_SHORT[r.method] for r in rows]
    ys = [r.sum_rate_mean for r in rows]
    err = [r.sum_rate_std for r in rows]
    colors = [METHOD_COLOR[r.method] for r in rows]
    _bar_with_value(ax, xs, ys, colors, fmt="{:.2f}", err=err)
    ax.set_ylabel("sum-rate (per channel)")
    ax.set_title("(a) Sum-rate comparison (mean ± std)")
    ax.set_ylim(0, max(ys) * 1.25)


def plot_rel_to_ls(ax, rows: list[Row]):
    xs = [METHOD_SHORT[r.method] for r in rows]
    ys = [r.rel_to_local_search * 100 for r in rows]
    colors = [METHOD_COLOR[r.method] for r in rows]
    _bar_with_value(ax, xs, ys, colors, fmt="{:.1f}%")
    ax.axhline(100, color="#1f8a4d", linestyle=":", linewidth=1, alpha=0.8)
    ax.text(len(xs) - 0.5, 101, "Local-Search baseline = 100%",
            color="#1f8a4d", fontsize=8, ha="right")
    ax.set_ylabel("rel. Local-Search (%)")
    ax.set_title("(b) Performance relative to Local-Search")
    ax.set_ylim(0, max(ys) * 1.18)


def plot_sic_fail(ax, rows: list[Row]):
    xs = [METHOD_SHORT[r.method] for r in rows]
    ys = [r.sic_fail_rate if math.isfinite(r.sic_fail_rate) else 0.0 for r in rows]
    colors = [METHOD_COLOR[r.method] for r in rows]
    _bar_with_value(ax, xs, ys, colors, fmt="{:.3f}")
    ax.set_ylabel("SIC failure rate")
    ax.set_title("(c) SIC feasibility failure (lower is better)")
    ax.set_ylim(0, max(ys) * 1.25 if ys else 1)


def plot_latency(ax, rows: list[Row]):
    xs = [METHOD_SHORT[r.method] for r in rows]
    ys = [r.inference_ms_per_sample if math.isfinite(r.inference_ms_per_sample) else np.nan
          for r in rows]
    colors = [METHOD_COLOR[r.method] for r in rows]
    bars = ax.bar(xs, ys, color=colors, edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, ys):
        if not math.isfinite(v):
            continue
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.06,
                f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("inference (ms / sample, log)")
    ax.set_title("(d) Inference latency (log scale)")


def plot_training_curve(ax, history: dict):
    epochs = np.array(history["epoch"])
    loss = np.array(history["train_loss"])
    val = np.array(history["val_sum_rate"])
    mask = np.isfinite(val)

    color_loss = "#1f77b4"
    color_val = "#d62728"
    ax.plot(epochs, loss, color=color_loss, lw=1.6, label="train loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss", color=color_loss)
    ax.tick_params(axis="y", labelcolor=color_loss)

    ax2 = ax.twinx()
    ax2.plot(epochs[mask], val[mask], color=color_val, marker="o",
             markersize=4, lw=1.6, label="val sum-rate")
    ax2.set_ylabel("validation sum-rate", color=color_val)
    ax2.tick_params(axis="y", labelcolor=color_val)
    ax2.grid(False)
    # Annotate the final val sum-rate value.
    if mask.any():
        last_e = epochs[mask][-1]
        last_v = val[mask][-1]
        ax2.annotate(f"{last_v:.2f}",
                     xy=(last_e, last_v), xytext=(-22, 8),
                     textcoords="offset points",
                     fontsize=9, color=color_val,
                     arrowprops=dict(arrowstyle="-", color=color_val, alpha=0.5))
    ax.set_title("(e) Training dynamics  (val evaluated every 5 epochs)")


def plot_radar(ax, rows: list[Row]):
    """Normalised radar over 5 metrics (all in [0, 1], higher = better)."""
    target_methods = [
        "Channel-Gap",
        "Local-Search",
        "Transformer (ours, with NTN tokens)",
    ]
    rows_sel = [r for r in rows if r.method in target_methods]

    # Build [0,1] features. For "lower is better" metrics we invert.
    sum_rates = np.array([r.sum_rate_mean for r in rows])
    sic = np.array([r.sic_fail_rate for r in rows if math.isfinite(r.sic_fail_rate)])
    lat = np.array([r.inference_ms_per_sample for r in rows if math.isfinite(r.inference_ms_per_sample)])
    rate_max = sum_rates.max()
    sic_max = max(sic.max(), 1e-6)
    lat_max = max(lat.max(), 1e-6)

    metric_names = ["sum-rate", "rel. LS", "feasibility", "1 - SIC fail", "speed (1/lat)"]

    def _features(r: Row) -> list[float]:
        sic_v = 0.0 if not math.isfinite(r.sic_fail_rate) else r.sic_fail_rate
        lat_v = lat_max if not math.isfinite(r.inference_ms_per_sample) else r.inference_ms_per_sample
        return [
            r.sum_rate_mean / rate_max,
            min(max(r.rel_to_local_search, 0.0), 1.5),     # cap > 100% if any
            r.feasibility_rate,
            1.0 - sic_v / sic_max,
            1.0 - lat_v / lat_max,
        ]

    angles = np.linspace(0, 2 * math.pi, len(metric_names), endpoint=False).tolist()
    angles += angles[:1]
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(0)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=8)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_names, fontsize=9)
    ax.grid(alpha=0.4)

    for r in rows_sel:
        feats = _features(r)
        feats += feats[:1]
        color = METHOD_COLOR[r.method]
        ax.plot(angles, feats, color=color, lw=1.8,
                label=METHOD_SHORT[r.method].replace("\n", " "))
        ax.fill(angles, feats, color=color, alpha=0.12)

    ax.set_title("(f) Multi-metric radar (higher is better in all axes)", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.30, 1.13), fontsize=8, frameon=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default="outputs/logs/demo")
    p.add_argument("--figures", default="outputs/figures")
    args = p.parse_args()

    logs_dir = Path(args.logs)
    figs_dir = Path(args.figures)
    figs_dir.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(logs_dir / "eval_table.csv")
    history = json.loads((logs_dir / "history.json").read_text())

    # ---- 6 individual figures -----------------------------------------
    individual_specs = [
        ("fig_sum_rate_bar", plot_sum_rate, (6.6, 4.0), False),
        ("fig_rel_to_ls_bar", plot_rel_to_ls, (6.6, 4.0), False),
        ("fig_sic_fail_bar", plot_sic_fail, (6.6, 4.0), False),
        ("fig_latency_bar", plot_latency, (6.6, 4.0), False),
        ("fig_training_curve", plot_training_curve, (7.2, 4.0), False),
        ("fig_radar_overview", plot_radar, (6.4, 5.6), True),
    ]
    for name, fn, size, polar in individual_specs:
        fig = plt.figure(figsize=size)
        if polar:
            ax = fig.add_subplot(111, projection="polar")
        else:
            ax = fig.add_subplot(111)
        if name == "fig_training_curve":
            fn(ax, history)
        else:
            fn(ax, rows)
        plt.tight_layout()
        out = figs_dir / f"{name}.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"saved -> {out}")

    # ---- combined 2x3 panel -------------------------------------------
    fig = plt.figure(figsize=(15.5, 9.5))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.32, top=0.92, bottom=0.08)
    plot_sum_rate(fig.add_subplot(gs[0, 0]), rows)
    plot_rel_to_ls(fig.add_subplot(gs[0, 1]), rows)
    plot_sic_fail(fig.add_subplot(gs[0, 2]), rows)
    plot_latency(fig.add_subplot(gs[1, 0]), rows)
    plot_training_curve(fig.add_subplot(gs[1, 1]), history)
    plot_radar(fig.add_subplot(gs[1, 2], projection="polar"), rows)
    fig.suptitle(
        "topic1_NTN — Direction 1 demo: Transformer NOMA pairing under NTN-Mix channel  "
        "(K=12, N=6, 20k train / 2k test)",
        fontsize=12, y=0.985,
    )
    out = figs_dir / "fig_summary_panel.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
