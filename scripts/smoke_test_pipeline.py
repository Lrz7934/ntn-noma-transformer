"""End-to-end smoke test of the data pipeline.

Walks through every channel model, builds a small NomaDataset, runs a
DataLoader, and reports baseline sum-rates so we can sanity-check both:

1. The full pipeline (channel -> generator -> dataset -> dataloader) works.
2. The numerical scale of sum-rate is consistent across channels.

Run from repo root:

    python scripts/smoke_test_pipeline.py
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines import (
    channel_gap_pairing,
    local_search_pairing,
    random_pairing,
)
from src.channels import (
    NTNChannelMix,
    RicianChannel,
    SGChannel,
    SUChannel,
    UGChannel,
)
from src.data import (
    GenConfig,
    NomaDataset,
    NomaSampleGenerator,
    collate_samples,
)
from src.utils.metrics import NomaConfig
from src.utils.seed import get_device


def _baseline_sweep(channel, K=12, N=6, n_eval=64, seed=0):
    """Compare three baselines on `n_eval` samples drawn from `channel`."""
    rng = np.random.default_rng(seed)
    cfg = NomaConfig()
    rates = {"random": [], "channel_gap": [], "local_search": []}
    for _ in range(n_eval):
        batch = channel.sample(1, K, N, rng=rng)
        G_np = batch.G[0].numpy().astype(np.float64)
        _, r_rand = random_pairing(G_np, cfg, rng=rng)
        _, r_cg = channel_gap_pairing(G_np, cfg)
        _, r_ls = local_search_pairing(G_np, cfg)
        rates["random"].append(r_rand)
        rates["channel_gap"].append(r_cg)
        rates["local_search"].append(r_ls)
    return {k: float(np.mean(v)) for k, v in rates.items()}


def main() -> None:
    print(f"device available: {get_device()}")
    print()

    K, N = 12, 6
    print(f"=== Baseline comparison (K={K}, N={N}, 64 samples each) ===")
    print(f"{'channel':<22}{'random':>10}{'channel_gap':>14}{'local_search':>14}{'gap_LS-CG':>12}")
    channels = {
        "Rician (baseline)": RicianChannel(),
        "S-G (LEO->Ground)": SGChannel(),
        "S-U (LEO->UAV)": SUChannel(),
        "U-G (UAV->Ground)": UGChannel(),
        "NTN-Mix (40/30/30)": NTNChannelMix(),
    }
    for name, ch in channels.items():
        rates = _baseline_sweep(ch, K=K, N=N, n_eval=64, seed=42)
        print(
            f"{name:<22}"
            f"{rates['random']:>10.3f}"
            f"{rates['channel_gap']:>14.3f}"
            f"{rates['local_search']:>14.3f}"
            f"{rates['local_search'] - rates['channel_gap']:>12.3f}"
        )
    print()

    # ---- DataLoader smoke test on NTN-Mix ----
    n_samples = 256
    print(f"=== DataLoader smoke test (NTN-Mix, {n_samples} samples) ===")
    t0 = time.time()
    gen = NomaSampleGenerator(
        channel=NTNChannelMix(),
        cfg=GenConfig(K=K, N=N, label_max_passes=4),
    )
    ds = NomaDataset(gen, n_samples=n_samples, seed=0)
    t_build = time.time() - t0

    loader = DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate_samples)
    t0 = time.time()
    n_batches = 0
    label_rates = []
    for batch in loader:
        for k in ("G", "target", "link_type", "elev_angle", "doppler"):
            assert batch[k].shape[0] == batch["G"].shape[0]
        # Check binary target invariants on every batch.
        assert torch.all(batch["target"].sum(dim=1) == 2)
        assert torch.all(batch["target"].sum(dim=2) == 1)
        label_rates.append(batch["label_rate"])
        n_batches += 1
    t_loader = time.time() - t0
    label_rates = torch.cat(label_rates)

    print(f"build dataset ({n_samples} samples)  : {t_build:6.2f} s "
          f"({n_samples/t_build:.0f} samples/s)")
    print(f"DataLoader walk ({n_batches} batches): {t_loader:6.2f} s")
    print(f"label sum-rate  mean = {label_rates.mean().item():.3f}, "
          f"std = {label_rates.std().item():.3f}, "
          f"min = {label_rates.min().item():.3f}, "
          f"max = {label_rates.max().item():.3f}")
    print()
    print("pipeline OK; ready for model training.")


if __name__ == "__main__":
    main()
