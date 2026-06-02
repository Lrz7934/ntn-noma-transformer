"""Replot SIC figure: combine all methods from Step 1 + Step 2 in one panel."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("outputs/overnight")
STEP1 = OUT_DIR / "logs" / "step1_warmstart_eval.csv"
STEP2 = OUT_DIR / "logs" / "step2_sic_eval.csv"
FIG = OUT_DIR / "figures" / "fig_sic_compare_all.png"


def _read(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def main() -> None:
    s1 = _read(STEP1)
    s2 = _read(STEP2)

    # Pick methods we want, in a sensible order (worst -> best on SIC).
    rows = []
    # From Step 1
    for r in s1:
        if r["method"] in ("Random", "Channel-Gap", "Local-Search",
                           "Transformer (NTN)",
                           "Transformer + LS (1 sweep)",
                           "Transformer + LS (2 sweeps)"):
            rows.append({
                "name": r["method"],
                "sum_rate": float(r["sum_rate_mean"]),
                "sum_rate_std": float(r["sum_rate_std"]),
                "sic": float(r["sic_fail_rate"]),
                "ms": float(r["inference_ms_per_sample"]),
            })
    # From Step 2: only the SIC-loss model (others duplicate Step 1)
    for r in s2:
        if r["method"] == "Transformer + SIC loss (ours)":
            rows.append({
                "name": "Transformer + SIC loss",
                "sum_rate": float(r["sum_rate_mean"]),
                "sum_rate_std": float(r["sum_rate_std"]),
                "sic": float(r["sic_fail_rate"]),
                "ms": float(r["inference_ms_per_sample"]),
            })

    # Order: keep baselines together, then Transformer family.
    desired_order = [
        "Random",
        "Channel-Gap",
        "Local-Search",
        "Transformer (NTN)",
        "Transformer + SIC loss",
        "Transformer + LS (1 sweep)",
        "Transformer + LS (2 sweeps)",
    ]
    rows.sort(key=lambda r: desired_order.index(r["name"]))

    names = [r["name"] for r in rows]
    sics = [r["sic"] for r in rows]
    sums = [r["sum_rate"] for r in rows]
    stds = [r["sum_rate_std"] for r in rows]
    mss = [r["ms"] for r in rows]

    # Distinct colours: greys for baselines, green for LS, red for vanilla
    # Transformer, orange for SIC variant, blues for warm-start variants.
    colors = [
        "#9E9E9E",  # Random
        "#BDBDBD",  # Channel-Gap
        "#2E7D32",  # Local-Search
        "#C62828",  # Transformer (NTN) — vanilla
        "#EF6C00",  # Transformer + SIC loss
        "#1565C0",  # Transformer + LS (1 sweep)
        "#0D47A1",  # Transformer + LS (2 sweeps)
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ---- SIC failure rate -------------------------------------------------
    ax = axes[0]
    bars = ax.bar(range(len(names)), sics, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("SIC failure rate (lower = better)")
    ax.set_title("SIC failure rate (all methods)")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, sics):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    # annotate the LS reference line
    ls_sic = sics[names.index("Local-Search")]
    ax.axhline(ls_sic, color="#2E7D32", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(len(names) - 0.5, ls_sic + 0.003, f"LS = {ls_sic:.3f}",
            color="#2E7D32", fontsize=8, ha="right")

    # ---- sum-rate ---------------------------------------------------------
    ax = axes[1]
    bars = ax.bar(range(len(names)), sums, yerr=stds, color=colors, capsize=4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("sum-rate (mean ± std)")
    ax.set_title("Sum-rate (all methods)")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, sums):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    ls_sr = sums[names.index("Local-Search")]
    ax.axhline(ls_sr, color="#2E7D32", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(len(names) - 0.5, ls_sr + 0.05, f"LS = {ls_sr:.3f}",
            color="#2E7D32", fontsize=8, ha="right")

    # ---- latency ----------------------------------------------------------
    ax = axes[2]
    bars = ax.bar(range(len(names)), mss, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("inference latency (ms / sample, log)")
    ax.set_yscale("log")
    ax.set_title("Inference latency (all methods)")
    ax.grid(axis="y", alpha=0.3, which="both")
    for b, v in zip(bars, mss):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.1, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)
    ls_ms = mss[names.index("Local-Search")]
    ax.axhline(ls_ms, color="#2E7D32", linestyle="--", linewidth=0.8, alpha=0.6)

    fig.suptitle("All methods on K=12 NTN-Mix test set (2000 samples)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG, dpi=140, bbox_inches="tight")
    print(f"saved -> {FIG}")

    # Also print a compact summary table.
    print()
    print(f"{'method':30s} {'sum-rate':>10s} {'sic_fail':>10s} {'ms/sample':>12s}")
    print("-" * 65)
    for n, sr, si, m in zip(names, sums, sics, mss):
        print(f"{n:30s} {sr:>10.3f} {si:>10.3f} {m:>12.3f}")


if __name__ == "__main__":
    main()
