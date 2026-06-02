"""Plot a 3-panel bar chart (SIC / sum-rate / latency) for all methods,
matching the style of outputs/overnight/figures/fig_sic_compare_all.png.

Combines:
  - Random / Channel-Gap / Local-Search (α=0.25 baselines from overnight)
  - Transformer (NTN)                   (from overnight/step1)
  - Transformer + LS (1 sweep)          (from overnight/step1)
  - Transformer + LS (2 sweeps)         (from overnight/step1)
  - Transformer+α (model)               (from overnight_C2/C1p|C2p|C3p)
  - Transformer+α+LS(1)                 (from overnight_C2/C1p|C2p|C3p, best)
  - Transformer+α+LS(2)                 (from overnight_C2/C1p|C2p|C3p, best)
  - LS pairs + learned α                (from overnight_C2/C1p|C2p|C3p, best)
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

OUT_DIR = Path("outputs/overnight_C2")
FIG = OUT_DIR / "figures" / "fig_C2_compare_all.png"


def _read(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def main():
    rows = []  # list of (name, sum_rate, std, sic, ms, color)

    # ------- baselines + warm-start (no power) from previous overnight -------
    s1 = _read(Path("outputs/overnight/logs/step1_warmstart_eval.csv"))
    name_color = {
        "Random": "#9E9E9E",
        "Channel-Gap": "#BDBDBD",
        "Local-Search": "#2E7D32",
        "Transformer (NTN)": "#C62828",
        "Transformer + LS (1 sweep)": "#1565C0",
        "Transformer + LS (2 sweeps)": "#0D47A1",
    }
    for r in s1:
        if r["method"] in name_color:
            rows.append((
                r["method"],
                float(r["sum_rate_mean"]),
                float(r["sum_rate_std"]),
                float(r["sic_fail_rate"]),
                float(r["inference_ms_per_sample"]),
                name_color[r["method"]],
            ))

    # ------- C2 variants -----------------------------------------------------
    variant_colors = {
        "C1p": "#FB8C00",   # orange
        "C2p": "#F4511E",   # deep orange
        "C3p": "#8E24AA",   # purple (with SIC)
    }
    for var, color in variant_colors.items():
        for r in _read(OUT_DIR / "logs" / f"{var}_eval.csv"):
            m = r["method"]
            if any(k in m for k in ("Transformer+α (model", "Transformer+α+LS(1)",
                                     "Transformer+α+LS(2)", "LS pairs + learned α")):
                # Short label for plot
                short = m.replace(f" ({var})", "")
                rows.append((
                    f"{short}\n[{var}]",
                    float(r["sum_rate_mean"]),
                    float(r["sum_rate_std"]),
                    float(r["sic_fail_rate"]),
                    float(r["inference_ms_per_sample"]),
                    color,
                ))

    if not rows:
        print("No data to plot."); return

    names = [r[0] for r in rows]
    sums = [r[1] for r in rows]
    stds = [r[2] for r in rows]
    sics = [r[3] for r in rows]
    mss = [r[4] for r in rows]
    colors = [r[5] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # SIC failure rate
    ax = axes[0]
    bars = ax.bar(range(len(names)), sics, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("SIC failure rate (lower = better)")
    ax.set_title("SIC failure rate")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, sics):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    # LS reference line
    if "Local-Search" in names:
        ls_v = sics[names.index("Local-Search")]
        ax.axhline(ls_v, color="#2E7D32", linestyle="--", lw=0.8, alpha=0.5)

    # sum-rate
    ax = axes[1]
    bars = ax.bar(range(len(names)), sums, yerr=stds, color=colors, capsize=3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("sum-rate (mean ± std)")
    ax.set_title("Sum-rate")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, sums):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    if "Local-Search" in names:
        ls_v = sums[names.index("Local-Search")]
        ax.axhline(ls_v, color="#2E7D32", linestyle="--", lw=0.8, alpha=0.5)

    # latency
    ax = axes[2]
    bars = ax.bar(range(len(names)), mss, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("latency ms/sample (log)")
    ax.set_yscale("log")
    ax.set_title("Inference latency")
    ax.grid(axis="y", alpha=0.3, which="both")
    for b, v in zip(bars, mss):
        ax.text(b.get_x() + b.get_width() / 2, max(v * 1.1, 0.01),
                f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    if "Local-Search" in names:
        ls_v = mss[names.index("Local-Search")]
        ax.axhline(ls_v, color="#2E7D32", linestyle="--", lw=0.8, alpha=0.5)

    fig.suptitle("All methods incl. PowerHead variants (K=12 NTN-Mix, 2000 samples)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    OUT_DIR.joinpath("figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=140, bbox_inches="tight")
    print(f"saved -> {FIG}")


if __name__ == "__main__":
    main()
