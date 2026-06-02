"""SIC-aware light repair for NOMA pair lists.

Goal
----
Given an initial pair list (typically from a fast model like the Transformer),
fix only the subcarriers whose pair violates the SIC safety condition
``g_strong / g_weak >= min_gain_gap`` (default 1.5), without doing a full
local-search sweep.

Why a separate module
---------------------
Full ``local_search_pairing`` / ``local_search_from_warmstart`` optimises
sum-rate globally and touches every subcarrier; its cost is O(N^3) per pass
and dominates inference latency. In the NTN-Mix setting the SIC failure rate
of the raw Transformer is ~13.5%, meaning only ~1 dangerous subcarrier per
sample (N=6) actually needs fixing. SIC-aware repair targets exactly those.

Algorithm
---------
1. Identify the set D = { n : pair n is SIC-unsafe } from the initial pairs.
2. For each n in D, try all single-user swaps (u_a in pair_n, u_b in pair_m
   for m != n, slot in {strong, weak}):
   * compute the candidate pairs after swap (re-order strong/weak by CNR);
   * accept only if both touched subcarriers (n and m) are SIC-safe AFTER
     the swap (i.e. SIC failure count cannot increase);
   * among all accepted swaps pick the one maximising the global sum-rate.
3. Apply the best swap, update D (n may have left, m may have entered), and
   repeat until D is empty or no improving swap is found.

Complexity
----------
At most ``|D| * N * 2 * 2`` swap evaluations per pass, with ``|D|`` typically
small (<= 2 for K=12, N=6). One pass is O(N^2); we cap the number of passes
at ``max_passes`` (default 2) to bound worst-case latency.

Public API
----------
- ``sic_aware_repair(G, init_pairs, noma_cfg=None, max_passes=2,
                     allow_rate_drop=True) -> (pairs, rate)``

If ``allow_rate_drop=False``, the repair only accepts swaps that also do not
strictly decrease global sum-rate; this trades some SIC reduction for
guaranteed rate preservation.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.utils.metrics import (
    NomaConfig,
    assignment_sum_rate,
    is_sic_safe,
)


def _sic_unsafe_subcarriers(
    G: np.ndarray, pairs: np.ndarray, cfg: NomaConfig,
) -> list[int]:
    """Return indices of subcarriers whose current pair violates SIC."""
    N = pairs.shape[0]
    bad = []
    for n in range(N):
        i, j = int(pairs[n, 0]), int(pairs[n, 1])
        if i < 0 or j < 0 or i == j:
            # empty slot; not "SIC unsafe", repair pass leaves it alone
            continue
        g_i, g_j = float(G[i, n]), float(G[j, n])
        if not bool(is_sic_safe(g_i, g_j, cfg)):
            bad.append(n)
    return bad


def _reorder_strong_weak(pairs: np.ndarray, G: np.ndarray, n: int) -> None:
    """Ensure pairs[n] = (strong, weak) according to G[*, n]. In-place."""
    i, j = int(pairs[n, 0]), int(pairs[n, 1])
    if i >= 0 and j >= 0 and G[i, n] < G[j, n]:
        pairs[n, 0], pairs[n, 1] = j, i


def _pair_sic_ok(G: np.ndarray, pairs: np.ndarray, n: int, cfg: NomaConfig) -> bool:
    """SIC safety of a single subcarrier (after re-ordering)."""
    i, j = int(pairs[n, 0]), int(pairs[n, 1])
    if i < 0 or j < 0 or i == j:
        return True  # empty / partial slot — don't penalise
    g_i, g_j = float(G[i, n]), float(G[j, n])
    return bool(is_sic_safe(g_i, g_j, cfg))


def sic_aware_repair(
    G: np.ndarray,
    init_pairs: np.ndarray,
    noma_cfg: Optional[NomaConfig] = None,
    max_passes: int = 2,
    allow_rate_drop: bool = True,
) -> tuple[np.ndarray, float]:
    """Repair SIC-unsafe pairs by minimal user swaps.

    Parameters
    ----------
    G : (K, N) ndarray
        CNR matrix.
    init_pairs : (N, 2) ndarray
        Initial pair list (e.g. from a Transformer + greedy projection).
    noma_cfg : NomaConfig
        Defines `min_gain_gap` and power split. Default `NomaConfig()`.
    max_passes : int
        Maximum number of repair sweeps. A pass scans every currently-bad
        subcarrier once. Typically 1-2 passes suffice.
    allow_rate_drop : bool
        If True (default), the swap is accepted as long as both touched
        subcarriers become SIC-safe — even if global sum-rate decreases.
        If False, the swap must also keep global sum-rate non-decreasing.

    Returns
    -------
    pairs : (N, 2) ndarray of int64
        Repaired pair list with strong-then-weak ordering.
    rate : float
        Sum-rate after repair (same convention as `assignment_sum_rate`).
    """
    cfg = noma_cfg or NomaConfig()
    G = np.asarray(G, dtype=np.float64)
    K, N = G.shape
    pairs = np.asarray(init_pairs, dtype=np.int64).copy()

    # Normalise input ordering first.
    for n in range(N):
        _reorder_strong_weak(pairs, G, n)

    cur_rate, _ = assignment_sum_rate(G, pairs, cfg)

    for _pass in range(max_passes):
        bad = _sic_unsafe_subcarriers(G, pairs, cfg)
        if not bad:
            break
        any_improved = False

        for n in bad:
            # If a previous swap in this pass already fixed n, skip.
            if _pair_sic_ok(G, pairs, n, cfg):
                continue

            best_swap = None  # (m, slot_n, slot_m, new_pairs, new_rate)

            for m in range(N):
                if m == n:
                    continue
                for slot_n in (0, 1):
                    for slot_m in (0, 1):
                        u_n = int(pairs[n, slot_n])
                        u_m = int(pairs[m, slot_m])
                        if u_n < 0 or u_m < 0 or u_n == u_m:
                            continue
                        # Try the swap.
                        cand = pairs.copy()
                        cand[n, slot_n], cand[m, slot_m] = u_m, u_n
                        _reorder_strong_weak(cand, G, n)
                        _reorder_strong_weak(cand, G, m)

                        # Mandatory: n must become SIC-safe AND m must stay
                        # SIC-safe (never make things worse).
                        if not _pair_sic_ok(G, cand, n, cfg):
                            continue
                        if not _pair_sic_ok(G, cand, m, cfg):
                            continue

                        new_rate, _ = assignment_sum_rate(G, cand, cfg)

                        # Optional: forbid sum-rate decrease.
                        if not allow_rate_drop and new_rate < cur_rate - 1e-12:
                            continue

                        if best_swap is None or new_rate > best_swap[4]:
                            best_swap = (m, slot_n, slot_m, cand, new_rate)

            if best_swap is not None:
                _m, _sn, _sm, new_pairs, new_rate = best_swap
                pairs = new_pairs
                cur_rate = new_rate
                any_improved = True
            # else: subcarrier n has no feasible safe swap → leave it.

        if not any_improved:
            break

    return pairs, float(cur_rate)
