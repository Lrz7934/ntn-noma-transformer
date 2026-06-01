"""Unit tests for model / loss / postproc."""
from __future__ import annotations

import numpy as np
import torch

from src.channels import NTNChannelMix
from src.losses import LossConfig, pairing_loss
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one
from src.utils.metrics import feasibility_violation


def test_model_forward_shape_and_backward():
    cfg = TransformerFixedConfig(K=12, N=6, d_model=32, n_layers=2, n_heads=2)
    model = TransformerFixed(cfg)
    ch = NTNChannelMix()
    batch = ch.sample(4, 12, 6, rng=np.random.default_rng(0))
    logits = model(batch.G, batch.link_type, batch.elev_angle, batch.doppler)
    assert logits.shape == (4, 12, 6)
    target = torch.zeros_like(logits)
    target[..., 0] = 1.0  # dummy
    loss = pairing_loss(logits, target)["loss"]
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad, "no parameter received gradient."


def test_loss_components_non_negative():
    logits = torch.randn(2, 8, 4) * 5
    target = torch.zeros_like(logits)
    target[0, :2, 0] = 1.0
    out = pairing_loss(logits, target, LossConfig())
    for k in ("loss", "bce", "mse_col", "mse_row"):
        assert torch.isfinite(out[k]).all()
        assert out[k] >= 0


def test_greedy_project_feasibility_under_random_logits():
    K, N = 12, 6
    rng = np.random.default_rng(1)
    P = rng.uniform(size=(K, N))
    G = rng.uniform(0.1, 10.0, size=(K, N))
    pairs = greedy_project_one(P, G)
    fv = feasibility_violation(pairs, K)
    assert fv["duplicate_users"] == 0
    assert fv["missing_users"] == 0
    # Each subcarrier should have 2 users.
    for n in range(N):
        assert pairs[n, 0] >= 0 and pairs[n, 1] >= 0


def test_greedy_strong_weak_ordering():
    K, N = 8, 4
    rng = np.random.default_rng(2)
    P = rng.uniform(size=(K, N))
    G = rng.uniform(0.1, 10.0, size=(K, N))
    pairs = greedy_project_one(P, G)
    for n in range(N):
        i, j = pairs[n]
        assert G[i, n] >= G[j, n]
