"""Local-search NOMA pairing.

Two roles in this project (mirroring the previous topic1):
1. **Strong baseline** (D1-A and D2-A) for evaluation.
2. **Pseudo-label generator** for training when K=2N is too large for exhaustive
   search (here, anything beyond K=10 already takes seconds per sample).

Algorithm
---------
For a given (K, N) CNR matrix G with K = 2N (or K < 2N — we'll handle the
variable-size case in Direction 2; the function below also supports
``K = 2N`` with leftovers gracefully):

1. **Initial pairing** via the channel-gap heuristic:
   For each subcarrier independently, pick the user with the highest CNR as
   the *strong* user, then among the remaining users pick the one giving
   the largest pair rate (subject to SIC safety) as *weak*. Each user can be
   used at most once across all subcarriers.

2. **Local refinement**: repeatedly try swap moves of the form
        swap(user_at_(n1, slot1), user_at_(n2, slot2))
   over all pairs of (subcarrier, slot) and accept any swap that strictly
   increases the sum data rate. Stop when no improving swap exists, or after
   ``max_passes`` full sweeps.

This is intentionally simple and fast (O(N^2) per pass), and matches the
``Local-Search`` baseline used in the previous topic1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.utils.metrics import (
    NomaConfig,
    assignment_sum_rate,
    is_sic_safe,
    pair_rate,
)


@dataclass
class LocalSearchConfig:
    max_passes: int = 4               # full sweeps over all swap candidates
    init: str = "channel_gap"         # "channel_gap" | "random"
    seed: Optional[int] = None        # for "random" init


# ---------------------------------------------------------------------------
# Initial pairings
# ---------------------------------------------------------------------------

def _init_channel_gap(G: np.ndarray, cfg: NomaConfig) -> np.ndarray:
    """Greedy channel-gap initialisation.

    Returns pairs of shape (N, 2). May leave (-1, -1) on subcarriers if the
    user pool is exhausted (only happens when K < 2N).
    """
    K, N = G.shape
    pairs = np.full((N, 2), -1, dtype=np.int64)
    used = np.zeros(K, dtype=bool)

    # Visit subcarriers in a deterministic order: those whose top user has
    # the highest CNR first (stronger anchor -> better greedy start).
    sub_order = np.argsort(-G.max(axis=0))   # desc by per-channel max CNR
    for n in sub_order:
        # pick strong = best free user on subcarrier n
        candidates = np.where(~used)[0]
        if candidates.size == 0:
            break
        strong = candidates[np.argmax(G[candidates, n])]
        used[strong] = True
        # pick weak = free user maximising pair rate (with SIC safety)
        candidates = np.where(~used)[0]
        if candidates.size == 0:
            pairs[n] = (strong, -1)
            continue
        g_s = G[strong, n]
        g_w = G[candidates, n]
        # only those satisfying SIC and ordering g_s >= g_w
        order_ok = g_s >= g_w
        sic_ok = is_sic_safe(np.full_like(g_w, g_s), g_w, cfg)
        feasible = order_ok & sic_ok
        if not feasible.any():
            # accept the next-best candidate even if SIC-borderline; rate may be 0.
            best = candidates[np.argmax(g_w)]
        else:
            rates = pair_rate(np.full_like(g_w, g_s), g_w, cfg)
            rates_masked = np.where(feasible, rates, -np.inf)
            best = candidates[int(np.argmax(rates_masked))]
        used[best] = True
        pairs[n] = (strong, best)
    return pairs


def _init_random(G: np.ndarray, cfg: NomaConfig, rng: np.random.Generator) -> np.ndarray:
    K, N = G.shape
    perm = rng.permutation(K)
    pairs = np.full((N, 2), -1, dtype=np.int64)
    needed = 2 * N
    perm = perm[:needed]
    for n in range(min(N, len(perm) // 2)):
        a, b = int(perm[2 * n]), int(perm[2 * n + 1])
        if G[a, n] >= G[b, n]:
            pairs[n] = (a, b)
        else:
            pairs[n] = (b, a)
    return pairs


# ---------------------------------------------------------------------------
# Refinement: try swaps
# ---------------------------------------------------------------------------

def _try_improve(G: np.ndarray, pairs: np.ndarray, cfg: NomaConfig) -> tuple[np.ndarray, float, bool]:
    """One full sweep over (n1, slot1, n2, slot2) swaps.

    Returns (new_pairs, new_sum_rate, improved_flag).
    """
    K, N = G.shape
    pairs = pairs.copy()
    cur_rate, _ = assignment_sum_rate(G, pairs, cfg)
    improved = False
    for n1 in range(N):
        for s1 in range(2):
            for n2 in range(N):
                for s2 in range(2):
                    if (n1, s1) >= (n2, s2):
                        continue
                    u1 = pairs[n1, s1]
                    u2 = pairs[n2, s2]
                    if u1 < 0 or u2 < 0 or u1 == u2:
                        continue
                    cand = pairs.copy()
                    cand[n1, s1], cand[n2, s2] = u2, u1
                    # re-order each touched subcarrier so that strong has higher CNR.
                    for nn in (n1, n2):
                        i, j = cand[nn]
                        if i >= 0 and j >= 0 and G[i, nn] < G[j, nn]:
                            cand[nn] = (j, i)
                    cand_rate, _ = assignment_sum_rate(G, cand, cfg)
                    if cand_rate > cur_rate + 1e-12:
                        pairs = cand
                        cur_rate = cand_rate
                        improved = True
    return pairs, cur_rate, improved


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def local_search_pairing(
    G: np.ndarray,
    noma_cfg: Optional[NomaConfig] = None,
    ls_cfg: Optional[LocalSearchConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, float]:
    """Solve the pairing problem on a single CNR matrix G with shape (K, N).

    Returns (pairs, sum_rate) where ``pairs[n] = (strong_idx, weak_idx)``.
    """
    noma_cfg = noma_cfg or NomaConfig()
    ls_cfg = ls_cfg or LocalSearchConfig()

    if ls_cfg.init == "channel_gap":
        pairs = _init_channel_gap(G, noma_cfg)
    elif ls_cfg.init == "random":
        rng = rng or np.random.default_rng(ls_cfg.seed)
        pairs = _init_random(G, noma_cfg, rng)
    else:
        raise ValueError(f"unknown init: {ls_cfg.init}")

    rate, _ = assignment_sum_rate(G, pairs, noma_cfg)
    for _ in range(ls_cfg.max_passes):
        pairs, rate, improved = _try_improve(G, pairs, noma_cfg)
        if not improved:
            break
    return pairs, rate


def channel_gap_pairing(
    G: np.ndarray,
    noma_cfg: Optional[NomaConfig] = None,
) -> tuple[np.ndarray, float]:
    """Pure channel-gap heuristic, no local search. Used as a weak baseline."""
    cfg = noma_cfg or NomaConfig()
    pairs = _init_channel_gap(G, cfg)
    rate, _ = assignment_sum_rate(G, pairs, cfg)
    return pairs, rate


def random_pairing(
    G: np.ndarray,
    noma_cfg: Optional[NomaConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, float]:
    """Random feasible pairing, used as the floor baseline."""
    cfg = noma_cfg or NomaConfig()
    rng = rng or np.random.default_rng()
    pairs = _init_random(G, cfg, rng)
    rate, _ = assignment_sum_rate(G, pairs, cfg)
    return pairs, rate


# ---------------------------------------------------------------------------
# Warm-start variant (added by overnight run, 2026-06-02)
# ---------------------------------------------------------------------------

def local_search_from_warmstart(
    G: np.ndarray,
    init_pairs: np.ndarray,
    noma_cfg: Optional[NomaConfig] = None,
    max_passes: int = 2,
) -> tuple[np.ndarray, float]:
    """Run local-search refinement starting from a user-supplied initial pairing.

    Used by the Transformer -> LS warm-start pipeline: the Transformer's greedy
    projection produces ``init_pairs``, and we apply at most ``max_passes`` swap
    sweeps to polish it. Existing ``local_search_pairing`` (channel-gap init)
    is NOT modified; this is a separate entry point.

    Returns (refined_pairs, sum_rate).
    """
    cfg = noma_cfg or NomaConfig()
    pairs = np.asarray(init_pairs, dtype=np.int64).copy()
    # Make sure ordering within each subcarrier respects strong>=weak on the
    # current G; the swap loop assumes this invariant.
    K, N = G.shape
    for n in range(N):
        i, j = pairs[n]
        if i >= 0 and j >= 0 and G[i, n] < G[j, n]:
            pairs[n] = (j, i)
    rate, _ = assignment_sum_rate(G, pairs, cfg)
    for _ in range(max_passes):
        pairs, rate, improved = _try_improve(G, pairs, cfg)
        if not improved:
            break
    return pairs, rate
