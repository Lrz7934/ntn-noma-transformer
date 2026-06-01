"""Unit tests for `src.data.generator`."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.channels import NTNChannelMix, RicianChannel
from src.data import (
    GenConfig,
    NomaDataset,
    NomaSampleGenerator,
    S_to_pairs,
    collate_samples,
    pairs_to_S,
)


def test_pairs_to_S_round_trip():
    K, N = 12, 6
    pairs = np.array([
        [0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11],
    ], dtype=np.int64)
    S = pairs_to_S(pairs, K, N)
    assert S.shape == (K, N)
    assert int(S.sum(axis=0).sum()) == 2 * N            # column sums all 2
    assert (S.sum(axis=0) == 2).all()
    assert (S.sum(axis=1) == 1).all()                   # row sums all 1
    pairs2 = S_to_pairs(S)
    # Check same set of users in each column (order irrelevant in S).
    for n in range(N):
        assert set(pairs[n].tolist()) == set(pairs2[n].tolist())


def test_generator_one_sample_with_rician():
    gen = NomaSampleGenerator(
        channel=RicianChannel(),
        cfg=GenConfig(K=10, N=5),
    )
    s = gen.sample_one(np.random.default_rng(42))
    assert s.features["G"].shape == (10, 5)
    assert s.features["link_type"].dtype == torch.long
    assert s.target.shape == (10, 5)
    assert s.target.sum().item() == 2 * 5               # K = 2N coverage
    assert (s.target.sum(dim=0) == 2).all()
    assert (s.target.sum(dim=1) == 1).all()
    assert s.info["label_rate"] >= 0.0


def test_dataset_with_ntn_mix_and_dataloader():
    gen = NomaSampleGenerator(
        channel=NTNChannelMix(),
        cfg=GenConfig(K=8, N=4),
    )
    ds = NomaDataset(gen, n_samples=32, seed=0)
    assert len(ds) == 32
    item = ds[0]
    assert item.features["G"].shape == (8, 4)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_samples)
    batch = next(iter(loader))
    assert batch["G"].shape == (8, 8, 4)
    assert batch["target"].shape == (8, 8, 4)
    assert batch["link_type"].shape == (8, 8, 4)
    assert batch["elev_angle"].shape == (8, 8, 4)
    assert batch["doppler"].shape == (8, 8, 4)
    assert batch["label_rate"].shape == (8,)
    # Each item's target should respect K=2N constraints.
    assert torch.all(batch["target"].sum(dim=1) == 2)   # column sums
    assert torch.all(batch["target"].sum(dim=2) == 1)   # row sums
