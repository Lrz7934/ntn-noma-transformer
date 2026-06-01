"""Metrics shared by baselines, data generators, and trainers.

All functions are vectorised over a leading "batch" dim B (and broadcast over
items in a sample-by-sample loop where unavoidable, e.g. SIC feasibility).

NOMA model recap
----------------
For each subcarrier n, two users (i, j) are paired with i denoting the
*strong* user (higher CNR) and j the *weak* user. A fixed power split
``(alpha_strong, alpha_weak)`` is applied with ``alpha_weak >= alpha_strong``,
so SIC at the strong user can decode (and cancel) the weak user's signal.

Per-pair achievable rate (normalised by per-channel power budget P, bandwidth
folded into log scale; consistent across the project so we can compare numbers
across experiments):

    R_strong = log2( 1 + alpha_strong * P * g_i )
    R_weak   = log2( 1 + (alpha_weak * P * g_j) /
                          (1 + alpha_strong * P * g_j) )

We treat (P, B) as constants of the simulation and report the dimensionless
"sum-rate per channel" averaged over the K subcarriers, since absolute units
are immaterial for the ML comparisons.

A SIC feasibility check guards the pair: the strong user must be able to
decode the weak user's signal, i.e.
    log2(1 + alpha_weak * P * g_i / (1 + alpha_strong * P * g_i))
        >= log2(1 + alpha_weak * P * g_j / (1 + alpha_strong * P * g_j))
which simplifies (since alpha_weak/alpha_strong > 1 and log is monotone) to
``g_i >= g_j``.  We additionally require a configurable *gain gap*
``g_i / g_j >= min_gap`` to mark the pair as numerically safe (mirrors the
``min_gain_gap`` knob from the previous topic1 repo).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Constants used as defaults across the project.
# Total per-channel power (linear) and bandwidth folded into log:
DEFAULT_PT = 1.0           # power per subcarrier (already absorbed into CNR units)
DEFAULT_ALPHA_WEAK = 0.75  # power fraction to weak user
DEFAULT_ALPHA_STRONG = 0.25
DEFAULT_MIN_GAIN_GAP = 1.5  # require g_strong / g_weak >= 1.5 for SIC safety


@dataclass
class NomaConfig:
    """Tunable NOMA parameters (kept separate from channel models)."""

    PT: float = DEFAULT_PT
    alpha_weak: float = DEFAULT_ALPHA_WEAK
    alpha_strong: float = DEFAULT_ALPHA_STRONG
    min_gain_gap: float = DEFAULT_MIN_GAIN_GAP

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha_strong < self.alpha_weak < 1.0):
            raise ValueError(
                f"Need 0 < alpha_strong < alpha_weak < 1, "
                f"got strong={self.alpha_strong}, weak={self.alpha_weak}"
            )
        if abs(self.alpha_strong + self.alpha_weak - 1.0) > 1e-6:
            raise ValueError("alpha_strong + alpha_weak must equal 1.")
        if self.min_gain_gap < 1.0:
            raise ValueError("min_gain_gap must be >= 1.")


# ---------------------------------------------------------------------------
# Pair-level rate (NumPy, scalar / vectorised)
# ---------------------------------------------------------------------------

def pair_rate(g_strong: np.ndarray, g_weak: np.ndarray, cfg: NomaConfig) -> np.ndarray:
    """Sum data rate of a single (strong, weak) pair on one subcarrier.

    Inputs may be arrays of any shape (broadcast); returns same shape.
    Returns 0.0 wherever g_strong < g_weak (invalid ordering).
    """
    g_s = np.asarray(g_strong, dtype=np.float64)
    g_w = np.asarray(g_weak, dtype=np.float64)
    valid = g_s >= g_w

    P = cfg.PT
    aw, as_ = cfg.alpha_weak, cfg.alpha_strong
    # Strong user's own rate (decodes after SIC):
    r_strong = np.log2(1.0 + as_ * P * g_s)
    # Weak user's rate (treats strong as interference):
    denom = 1.0 + as_ * P * g_w
    r_weak = np.log2(1.0 + (aw * P * g_w) / np.maximum(denom, 1e-30))
    rate = r_strong + r_weak
    return np.where(valid, rate, 0.0)


def is_sic_safe(g_a: np.ndarray, g_b: np.ndarray, cfg: NomaConfig) -> np.ndarray:
    """Return True where ``max(g_a, g_b) / min(g_a, g_b) >= min_gain_gap``."""
    g_a = np.asarray(g_a, dtype=np.float64)
    g_b = np.asarray(g_b, dtype=np.float64)
    hi = np.maximum(g_a, g_b)
    lo = np.maximum(np.minimum(g_a, g_b), 1e-30)
    return (hi / lo) >= cfg.min_gain_gap


# ---------------------------------------------------------------------------
# Assignment-level metrics
# ---------------------------------------------------------------------------

def assignment_sum_rate(
    G: np.ndarray,                    # (K, N)
    pairs: np.ndarray,                # (N, 2): pair[n] = (user_strong_idx, user_weak_idx) or (-1,-1)
    cfg: NomaConfig,
) -> tuple[float, dict]:
    """Compute the sum data rate for a complete assignment of N subcarriers.

    `pairs[n] = (i, j)` with i,j in [0, K-1] meaning user i (strong) and user j
    (weak) share subcarrier n. Use ``(-1, -1)`` to mark an empty subcarrier.
    Returns (sum_rate, info) where info records SIC failures, empty subcarriers,
    and per-subcarrier rates.
    """
    G = np.asarray(G, dtype=np.float64)
    K, N = G.shape
    pairs = np.asarray(pairs, dtype=np.int64)
    assert pairs.shape == (N, 2), f"expected (N,2), got {pairs.shape}"

    rates = np.zeros(N, dtype=np.float64)
    sic_fail = 0
    empty = 0
    for n in range(N):
        i, j = pairs[n]
        if i < 0 or j < 0 or i == j:
            empty += 1
            continue
        g_i, g_j = G[i, n], G[j, n]
        # ensure (strong, weak) ordering
        if g_i < g_j:
            i, j = j, i
            g_i, g_j = g_j, g_i
        if not is_sic_safe(g_i, g_j, cfg):
            sic_fail += 1
            rates[n] = 0.0  # treat as failure -> 0 rate
            continue
        rates[n] = pair_rate(g_i, g_j, cfg)
    return float(rates.sum() / max(N, 1)), {
        "rates_per_channel": rates,
        "sic_fail": sic_fail,
        "empty_channels": empty,
    }


def feasibility_violation(pairs: np.ndarray, K: int) -> dict:
    """Check assignment feasibility constraints.

    Hard constraints (each user assigned to exactly one channel, each channel
    has exactly two users):
        - every k in [0, K) appears in `pairs` (flatten) at most once;
        - K must equal 2N for full coverage (we just *report*, don't enforce).
    """
    flat = pairs[pairs >= 0].ravel()
    used, counts = np.unique(flat, return_counts=True)
    duplicates = int((counts > 1).sum())
    return {
        "n_used_users": int(used.size),
        "duplicate_users": duplicates,
        "missing_users": int(K - used.size),
    }
