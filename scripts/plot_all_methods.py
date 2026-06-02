"""Plot all methods (across v0..v4) on one comparison figure.

Aggregates evaluation results from:
  - outputs/logs/demo/eval_table.csv               (Random / Channel-Gap / LS / Transformer)
  - outputs/overnight/logs/step1_warmstart_eval.csv (+ Transformer+LS variants)
  - outputs/overnight/logs/step2_sic_eval.csv      (Transformer + SIC loss)
  - outputs/sic_repair/eval.csv                    (Transformer + SIC repair)

Produces a 3-panel bar chart (SIC fail / sum-rate / latency) with the
project's target windows shaded in green. SIC repair is highlighted as
the main contribution.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs/sic_repair"
FIG_PATH = OUT_DIR / "fig_all_methods.png"


# ---------------------------------------------------------------------------
# Sources -- each (path, method_filter, display_name_map)
# ---------------------------------------------------------------------------

SOURCES = [
    # PRIMARY source: v4 sic_repair/eval.csv — this run measured Random
    # baselines aren't in it, so we pull those from v0 only. The key methods
    # (LS, Transformer, Transformer+LS(1), Transformer+SIC repair) all come
    # from the same eval pass for FAIR latency comparison.
    (
        ROOT / "outputs/sic_repair/eval.csv",
        {
            "Local-Search": "Local-Search",
            "Transformer (NTN)": "Transformer (NTN)",
            "Transformer + LS (1 sweep)": "Transformer + LS(1)",
            "Transformer + SIC repair (drop ok)": "Transformer + SIC repair (drop ok)",
            "Transformer + SIC repair (no drop)": "Transformer + SIC repair (no drop)",
        },
    ),
    # v0 baseline: only used for Random / Channel-Gap (very fast methods,
    # latency under 0.1 ms — measurement noise dominant either way).
    (
        ROOT / "outputs/logs/demo/eval_table.csv",
        {
            "Random": "Random",
            "Channel-Gap": "Channel-Gap",
        },
    ),
    # v1 overnight Step 2: SIC soft loss variant (only place where this exists)
    (
        ROOT / "outputs/overnight/logs/step2_sic_eval.csv",
        {
            "Transformer + SIC loss (ours)": "Transformer + SIC loss",
        },
    ),
    # v1 overnight Step 1: LS(2 sweeps) — only place this is measured
    (
        ROOT / "outputs/overnight/logs/step1_warmstart_eval.csv",
        {
            "Transformer + LS (2 sweeps)": "Transformer + LS(2)",
        },
    ),
]

# Display order on the x-axis -- baselines first, then variants by SIC quality.
ORDER = [
    "Random",
    "Channel-Gap",
    "Local-Search",
    "Transformer (NTN)",
    "Transformer + SIC loss",
    "Transformer + LS(1)",
    "Transformer + LS(2)",
    "Transformer + SIC repair (drop ok)",
    "Transformer + SIC repair (no drop)",
]

# Colours: baselines greys/greens; Transformer family reds/oranges; ours blue.
COLORS = {
    "Random":                              "#9E9E9E",
    "Channel-Gap":                         "#BDBDBD",
    "Local-Search":                        "#2E7D32",
    "Transformer (NTN)":                   "#C62828",
    "Transformer + SIC loss":              "#EF6C00",
    "Transformer + LS(1)":                 "#1565C0",
    "Transformer + LS(2)":                 "#0D47A1",
    "Transformer + SIC repair (drop ok)":  "#6A1B9A",  # purple = ours new
    "Transformer + SIC repair (no drop)":  "#8E24AA",
}

TARGETS = {
    "sum_rate": (4.65, 4.80),
    "sic_fail": 0.01,
    "latency": (4.8, 5.5),
}


def _load_csv(path: Path, name_map: dict[str, str]) -> dict[str, dict]:
    """Return {display_name: {sum_rate, sic, ms}}."""
    out: dict[str, dict] = {}
    if not path.exists():
        print(f"[warn] missing: {path}")
        return out
    with path.open() as f:
        for row in csv.DictReader(f):
            raw = row.get("method") or row.get("Method") or row.get("name")
            if raw not in name_map:
                continue
            display = name_map[raw]
            # different files use slightly different column names
            sr = float(row.get("sum_rate_mean") or row.get("sum_rate") or 0.0)
            sic = float(row.get("sic_fail_rate") or row.get("sic_fail") or 0.0)
            ms = float(
                row.get("inference_ms_per_sample")
                or row.get("ms_per_sample")
                or row.get("latency_ms_per_sample")
                or 0.0
            )
            out[display] = {"sum_rate": sr, "sic": sic, "ms": ms}
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: dict[str, dict] = {}
    for path, name_map in SOURCES:
        all_rows.update(_load_csv(path, name_map))

    # Keep only methods we have data for, in the desired order.
    rows = [(n, all_rows[n]) for n in ORDER if n in all_rows]
    missing = [n for n in ORDER if n not in all_rows]
    if missing:
        print(f"[warn] missing methods (no data found): {missing}")
    if len(rows) < 4:
        print("[error] too few methods loaded; aborting.")
        return 1

    names = [n for n, _ in rows]
    sics = [r["sic"] for _, r in rows]
    sums = [r["sum_rate"] for _, r in rows]
    lats = [r["ms"] for _, r in rows]
    colors = [COLORS.get(n, "#666666") for n in names]

    # Short labels for x-axis: wrap "Transformer + " for readability.
    def _short(n: str) -> str:
        return n.replace("Transformer + ", "T +\n").replace("Transformer ", "Trans\n")

    short_names = [_short(n) for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(17, 6))

    # ----- SIC failure rate (lower better) -----
    ax = axes[0]
    bars = ax.bar(range(len(names)), sics, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(TARGETS["sic_fail"], color="red", linestyle="--", linewidth=1.2,
               label=f"target ≤ {TARGETS['sic_fail']}")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short_names, fontsize=8, ha="center")
    ax.set_ylabel("SIC failure rate  (lower = better)")
    ax.set_title("(a) SIC failure rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    for b, v in zip(bars, sics):
        ax.text(b.get_x() + b.get_width() / 2, v + max(sics) * 0.015, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)

    # ----- sum-rate (target window) -----
    ax = axes[1]
    bars = ax.bar(range(len(names)), sums, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhspan(TARGETS["sum_rate"][0], TARGETS["sum_rate"][1],
               color="green", alpha=0.15,
               label=f"target {TARGETS['sum_rate']}")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short_names, fontsize=8, ha="center")
    ax.set_ylabel("sum-rate  (higher = better)")
    ax.set_title("(b) Sum-rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    for b, v in zip(bars, sums):
        ax.text(b.get_x() + b.get_width() / 2, v + max(sums) * 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)

    # ----- latency (target window) -----
    ax = axes[2]
    bars = ax.bar(range(len(names)), lats, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhspan(TARGETS["latency"][0], TARGETS["latency"][1],
               color="green", alpha=0.15,
               label=f"target {TARGETS['latency']} ms")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short_names, fontsize=8, ha="center")
    ax.set_ylabel("latency  ms/sample  (lower = better)")
    ax.set_title("(c) Inference latency")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    for b, v in zip(bars, lats):
        ax.text(b.get_x() + b.get_width() / 2, v + max(lats) * 0.012, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)

    fig.suptitle(
        "All methods compared on K=12, N=6, NTN-Mix (2000 test samples)\n"
        "Project targets: SIC≤0.01, sum-rate 4.65-4.80, latency 4.8-5.5 ms",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
    print(f"saved -> {FIG_PATH}")

    # Also print a compact summary table to stdout.
    print()
    print(f"{'method':45s} {'SIC':>8s} {'sum-rate':>10s} {'ms':>7s}")
    print("-" * 75)
    for n, r in rows:
        print(f"{n:45s} {r['sic']:>8.4f} {r['sum_rate']:>10.3f} {r['ms']:>7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
