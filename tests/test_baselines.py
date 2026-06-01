"""Unit tests for `src.baselines` and `src.utils.metrics`."""
from __future__ import annotations

import numpy as np
import pytest

from src.baselines import channel_gap_pairing, local_search_pairing, random_pairing
from src.channels import RicianChannel
from src.utils.metrics import (
    NomaConfig,
    assignment_sum_rate,
    feasibility_violation,
    is_sic_safe,
    pair_rate,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_pair_rate_monotone_in_strong_gain():
    """Higher strong-user gain -> higher pair rate (with weak gain fixed)."""
    cfg = NomaConfig()
    g_w = np.full(5, 0.1)
    g_s = np.array([0.2, 0.5, 1.0, 5.0, 50.0])
    rates = pair_rate(g_s, g_w, cfg)
    assert np.all(np.diff(rates) > 0), f"non-monotone: {rates}"


def test_pair_rate_invalid_ordering_returns_zero():
    cfg = NomaConfig()
    r = pair_rate(np.array([0.1]), np.array([1.0]), cfg)
    assert float(r[0]) == 0.0


def test_sic_safety_threshold():
    cfg = NomaConfig(min_gain_gap=2.0)
    a = np.array([1.0, 1.0, 1.0])
    b = np.array([0.4, 0.5, 0.6])
    expected = np.array([True, True, False])    # 1.0/0.6 ≈ 1.67 < 2
    assert (is_sic_safe(a, b, cfg) == expected).all()


def test_assignment_sum_rate_handles_invalid_pairs():
    cfg = NomaConfig()
    G = np.array([[1.0, 0.5], [0.6, 0.2], [0.05, 0.7], [0.8, 0.3]])  # K=4, N=2
    pairs = np.array([[0, 1], [-1, -1]])
    rate, info = assignment_sum_rate(G, pairs, cfg)
    assert info["empty_channels"] == 1
    assert rate >= 0.0


# ---------------------------------------------------------------------------
# Pairing baselines
# ---------------------------------------------------------------------------

def _sample_G(K: int, N: int, seed: int = 0) -> np.ndarray:
    ch = RicianChannel()
    rng = np.random.default_rng(seed)
    return ch.sample(1, K, N, rng=rng).G[0].numpy().astype(np.float64)


def test_random_pairing_feasible_when_K_eq_2N():
    K, N = 12, 6
    G = _sample_G(K, N)
    pairs, _rate = random_pairing(G, rng=np.random.default_rng(7))
    fv = feasibility_violation(pairs, K)
    assert fv["duplicate_users"] == 0
    assert fv["missing_users"] == 0


def test_channel_gap_feasible_and_better_than_random():
    K, N = 12, 6
    G = _sample_G(K, N)
    _, rate_random = random_pairing(G, rng=np.random.default_rng(7))
    pairs_cg, rate_cg = channel_gap_pairing(G)
    fv = feasibility_violation(pairs_cg, K)
    assert fv["duplicate_users"] == 0
    # On most seeds CG should beat random; allow rare ties via avg over seeds.
    avgs = []
    for s in range(8):
        Gs = _sample_G(K, N, seed=s)
        _, rr = random_pairing(Gs, rng=np.random.default_rng(s))
        _, rg = channel_gap_pairing(Gs)
        avgs.append(rg - rr)
    assert np.mean(avgs) > 0, f"CG no better than random on average: {np.mean(avgs):.3f}"
    assert rate_cg >= 0


def test_local_search_better_or_equal_channel_gap():
    """LS starts from CG and only accepts improving swaps -> rate(LS) >= rate(CG)."""
    K, N = 12, 6
    for s in range(5):
        G = _sample_G(K, N, seed=s)
        _, rate_cg = channel_gap_pairing(G)
        pairs_ls, rate_ls = local_search_pairing(G)
        fv = feasibility_violation(pairs_ls, K)
        assert fv["duplicate_users"] == 0, f"LS produced duplicates: {fv}"
        assert rate_ls + 1e-9 >= rate_cg, (
            f"LS regression: LS={rate_ls:.4f} < CG={rate_cg:.4f}"
        )


def test_local_search_strong_then_weak_ordering():
    """For every assigned pair, the first slot must hold the higher-CNR user."""
    K, N = 8, 4
    G = _sample_G(K, N, seed=42)
    pairs, _ = local_search_pairing(G)
    for n, (i, j) in enumerate(pairs):
        if i < 0 or j < 0:
            continue
        assert G[i, n] >= G[j, n], (
            f"slot order violated at n={n}: g[i]={G[i,n]:.3f} g[j]={G[j,n]:.3f}"
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_local_search_deterministic_given_init(seed):
    """LS with channel_gap init is fully deterministic."""
    K, N = 10, 5
    G = _sample_G(K, N, seed=seed)
    p1, r1 = local_search_pairing(G)
    p2, r2 = local_search_pairing(G)
    assert np.array_equal(p1, p2)
    assert r1 == r2
