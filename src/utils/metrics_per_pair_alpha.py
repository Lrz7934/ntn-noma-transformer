"""Sum-rate evaluation with per-subcarrier learned alpha_strong.

Companion to metrics.py — kept in a separate file to avoid touching the
existing pipeline. Same semantics as `assignment_sum_rate` but takes a
per-subcarrier alpha_strong vector instead of a global constant.
"""
from __future__ import annotations

import numpy as np

from src.utils.metrics import NomaConfig, is_sic_safe


def assignment_sum_rate_per_alpha(
    G: np.ndarray,                    # (K, N)
    pairs: np.ndarray,                # (N, 2)
    alpha_strong_per_sub: np.ndarray, # (N,) in (0, 1)
    cfg: NomaConfig,
) -> tuple[float, dict]:
    """Like assignment_sum_rate, but uses a per-subcarrier alpha_strong.

    alpha_weak_n = 1 - alpha_strong_n.
    Returns (sum_rate, info).
    """
    G = np.asarray(G, dtype=np.float64)
    K, N = G.shape
    pairs = np.asarray(pairs, dtype=np.int64)
    alpha_s = np.asarray(alpha_strong_per_sub, dtype=np.float64).reshape(-1)
    assert pairs.shape == (N, 2), f"expected (N,2), got {pairs.shape}"
    assert alpha_s.shape == (N,), f"expected ({N},), got {alpha_s.shape}"
    # Clamp alpha to a safe range
    alpha_s = np.clip(alpha_s, 1e-3, 0.5)

    rates = np.zeros(N, dtype=np.float64)
    sic_fail = 0
    empty = 0
    Pt = cfg.PT
    for n in range(N):
        i, j = pairs[n]
        if i < 0 or j < 0 or i == j:
            empty += 1
            continue
        g_i, g_j = G[i, n], G[j, n]
        if g_i < g_j:
            i, j = j, i
            g_i, g_j = g_j, g_i
        if not is_sic_safe(g_i, g_j, cfg):
            sic_fail += 1
            rates[n] = 0.0
            continue
        a_s = float(alpha_s[n])
        a_w = 1.0 - a_s
        r_strong = np.log2(1.0 + a_s * Pt * g_i)
        denom = 1.0 + a_s * Pt * g_j
        r_weak = np.log2(1.0 + (a_w * Pt * g_j) / max(denom, 1e-30))
        rates[n] = r_strong + r_weak
    return float(rates.sum() / max(N, 1)), {
        "rates_per_channel": rates,
        "sic_fail": sic_fail,
        "empty_channels": empty,
        "alpha_strong_per_sub": alpha_s,
    }
