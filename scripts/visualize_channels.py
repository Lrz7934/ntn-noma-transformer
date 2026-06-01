"""Sanity-check the channel models by sampling and plotting CNR distributions.

Run from repo root:

    python scripts/visualize_channels.py

Outputs go to ``outputs/figures/channels_overview.png`` and a console summary.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.channels import (
    NTNChannelMix,
    RicianChannel,
    SGChannel,
    SUChannel,
    UGChannel,
)
from src.channels.base import linear_to_db


def _summary(name: str, G: torch.Tensor) -> dict:
    g = G.flatten().numpy()
    g_db = linear_to_db(g)
    return {
        "channel": name,
        "mean_dB": float(np.mean(g_db)),
        "std_dB": float(np.std(g_db)),
        "p10_dB": float(np.percentile(g_db, 10)),
        "p90_dB": float(np.percentile(g_db, 90)),
        "min_dB": float(np.min(g_db)),
        "max_dB": float(np.max(g_db)),
    }


def main() -> None:
    rng = np.random.default_rng(2026)
    B, K, N = 64, 16, 8

    samples = {
        "Rician (baseline)": RicianChannel().sample(B, K, N, rng=rng),
        "S-G (LEO->Ground)": SGChannel().sample(B, K, N, rng=rng),
        "S-U (LEO->UAV)": SUChannel().sample(B, K, N, rng=rng),
        "U-G (UAV->Ground)": UGChannel().sample(B, K, N, rng=rng),
        "NTN-Mix (40/30/30)": NTNChannelMix().sample(B, K, N, rng=rng),
    }

    print("\n=== CNR distribution summary (dB) ===")
    print(f"{'channel':<22}{'mean':>8}{'std':>8}{'p10':>8}{'p90':>8}{'min':>8}{'max':>8}")
    for name, batch in samples.items():
        s = _summary(name, batch.G)
        print(
            f"{name:<22}"
            f"{s['mean_dB']:>8.2f}{s['std_dB']:>8.2f}"
            f"{s['p10_dB']:>8.2f}{s['p90_dB']:>8.2f}"
            f"{s['min_dB']:>8.2f}{s['max_dB']:>8.2f}"
        )

    # Plot CNR histograms.
    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.2), sharey=True)
    for ax, (name, batch) in zip(axes, samples.items()):
        g_db = linear_to_db(batch.G.flatten().numpy())
        ax.hist(g_db, bins=60, color="#3a76c4", alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("CNR (dB)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("count")
    plt.tight_layout()

    out = Path("outputs/figures") / "channels_overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"\nsaved -> {out.resolve()}")

    # Extra: U-G LoS ratio over many draws.
    los_ratios = []
    ug = UGChannel()
    for _ in range(20):
        los_ratios.append(ug.sample(32, 32, 1, rng=rng).meta["los_ratio"])
    print(f"\nU-G empirical LoS ratio over 20 batches: "
          f"mean={np.mean(los_ratios):.3f}, std={np.std(los_ratios):.3f}")


if __name__ == "__main__":
    main()
