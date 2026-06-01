"""Unit tests for `src.channels` — sanity checks before training.

Run from repo root:
    pytest tests/test_channels.py -v
"""
from __future__ import annotations

import math

import numpy as np
import torch

from src.channels import (
    LINK_TYPE_TO_ID,
    ChannelBatch,
    NTNChannelMix,
    NTNMixConfig,
    RicianChannel,
    RicianConfig,
    SGChannel,
    SUChannel,
    UGChannel,
    UGConfig,
)
from src.channels.base import _rician_amplitude
from src.channels.ntn import _los_probability_3gpp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_batch_contract(batch: ChannelBatch, B: int, K: int, N: int) -> None:
    """Common shape/dtype contract for any ChannelBatch."""
    assert batch.G.shape == (B, K, N)
    assert batch.link_type.shape == (B, K, N)
    assert batch.elev_angle.shape == (B, K, N)
    assert batch.doppler.shape == (B, K, N)
    assert batch.G.dtype == torch.float32
    assert batch.link_type.dtype == torch.long
    assert batch.elev_angle.dtype == torch.float32
    assert batch.doppler.dtype == torch.float32
    assert torch.all(batch.G >= 0), "CNR must be non-negative."
    assert torch.isfinite(batch.G).all(), "CNR has non-finite values."


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def test_rician_amplitude_unit_mean_power():
    """E[|h|^2] should be ~1 for any K factor."""
    rng = np.random.default_rng(0)
    for K_lin in [0.0, 1.0, 5.0, 30.0]:
        h = _rician_amplitude(K_lin, (200_000,), rng)
        mean_pow = float(np.mean(h ** 2))
        assert abs(mean_pow - 1.0) < 0.02, f"K={K_lin}: mean power={mean_pow:.3f}"


def test_los_probability_monotone():
    """Higher elevation -> higher LoS probability."""
    elev = np.array([5.0, 15.0, 30.0, 60.0, 89.0])
    p = _los_probability_3gpp(elev, a=4.88, b=0.43)
    assert np.all(np.diff(p) > 0), f"non-monotone P_LoS: {p}"
    # bounds
    assert 0.0 < p[0] < 1.0 and 0.0 < p[-1] <= 1.0


# ---------------------------------------------------------------------------
# Rician baseline
# ---------------------------------------------------------------------------

def test_rician_channel_shape_and_finite():
    ch = RicianChannel()
    rng = np.random.default_rng(42)
    batch = ch.sample(batch_size=4, K=12, N=6, rng=rng)
    _check_batch_contract(batch, 4, 12, 6)
    # link_type filled with RICIAN id
    assert torch.all(batch.link_type == LINK_TYPE_TO_ID["RICIAN"])
    # NTN side-info zero-filled
    assert torch.all(batch.elev_angle == 0)
    assert torch.all(batch.doppler == 0)


def test_rician_distance_monotonicity():
    """A larger cell radius -> on average lower CNR (more path loss)."""
    rng = np.random.default_rng(0)
    near = RicianChannel(RicianConfig(cell_radius_m=200.0, shadow_sigma_db=0.0))
    far = RicianChannel(RicianConfig(cell_radius_m=2000.0, shadow_sigma_db=0.0))
    g_near = near.sample(64, 8, 4, rng=rng).G.mean().item()
    g_far = far.sample(64, 8, 4, rng=rng).G.mean().item()
    assert g_near > g_far, f"expected near > far, got {g_near:.3e} vs {g_far:.3e}"


# ---------------------------------------------------------------------------
# NTN per-link tests
# ---------------------------------------------------------------------------

def test_sg_channel_basic():
    ch = SGChannel()
    rng = np.random.default_rng(1)
    b = ch.sample(2, 6, 3, rng=rng)
    _check_batch_contract(b, 2, 6, 3)
    assert torch.all(b.link_type == LINK_TYPE_TO_ID["SG"])
    # Elevation in [elev_min, elev_max] (radians).
    elev_min = math.radians(ch.cfg.elev_min_deg)
    elev_max = math.radians(ch.cfg.elev_max_deg)
    assert torch.all(b.elev_angle >= elev_min - 1e-5)
    assert torch.all(b.elev_angle <= elev_max + 1e-5)
    # Doppler bounded.
    assert torch.all(b.doppler.abs() <= 1.0 + 1e-5)


def test_su_channel_basic():
    ch = SUChannel()
    rng = np.random.default_rng(2)
    b = ch.sample(2, 6, 3, rng=rng)
    _check_batch_contract(b, 2, 6, 3)
    assert torch.all(b.link_type == LINK_TYPE_TO_ID["SU"])


def test_ug_channel_basic_and_los_ratio():
    """LoS ratio should sit roughly in (0,1) for default config."""
    ch = UGChannel(UGConfig())
    rng = np.random.default_rng(3)
    b = ch.sample(8, 32, 4, rng=rng)         # large enough for stable ratio
    _check_batch_contract(b, 8, 32, 4)
    assert torch.all(b.link_type == LINK_TYPE_TO_ID["UG"])
    los_ratio = b.meta["los_ratio"]
    assert 0.05 < los_ratio < 0.95, f"unrealistic LoS ratio: {los_ratio}"


# ---------------------------------------------------------------------------
# NTN mix
# ---------------------------------------------------------------------------

def test_ntn_mix_proportions_roughly_match():
    """Empirical link proportions should approach configured probabilities."""
    cfg = NTNMixConfig(proportions={"SG": 0.5, "SU": 0.2, "UG": 0.3})
    ch = NTNChannelMix(cfg)
    rng = np.random.default_rng(123)
    b = ch.sample(64, 32, 1, rng=rng)        # B*K = 2048 row-level draws
    _check_batch_contract(b, 64, 32, 1)
    # Use first subcarrier as representative (link_type is constant along N).
    flat = b.link_type[..., 0].flatten().numpy()
    counts = {
        "SG": float((flat == LINK_TYPE_TO_ID["SG"]).mean()),
        "SU": float((flat == LINK_TYPE_TO_ID["SU"]).mean()),
        "UG": float((flat == LINK_TYPE_TO_ID["UG"]).mean()),
    }
    for name, target in cfg.proportions.items():
        assert abs(counts[name] - target) < 0.05, f"{name}: got {counts[name]:.3f}, want {target}"


def test_ntn_mix_seeded_reproducibility():
    """Same seed -> identical CNR tensor."""
    ch = NTNChannelMix()
    g1 = ch.sample(4, 8, 4, rng=np.random.default_rng(7)).G
    g2 = ch.sample(4, 8, 4, rng=np.random.default_rng(7)).G
    assert torch.allclose(g1, g2)


def test_ntn_mix_link_consistency_along_subcarriers():
    """For a given user, all N subcarriers must share the same link type."""
    ch = NTNChannelMix()
    b = ch.sample(8, 16, 5, rng=np.random.default_rng(0))
    # link_type[b, k, :] should be constant along last dim
    diff = (b.link_type[..., 1:] - b.link_type[..., :-1]).abs().sum().item()
    assert diff == 0, "link_type varies across subcarriers for a single user."
