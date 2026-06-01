"""Benchmark exhaustive (brute-force) NOMA pairing.

Measures:
1. Number of distinct pairings for several (K, N) scales.
2. Wall-clock time for exhaustive search per sample on each scale.
3. (For small scales only) sum-rate gap between Local-Search and the true
   optimum — to verify that LS is a faithful pseudo-label.

Usage:
    python scripts/benchmark_exhaustive.py
"""
from __future__ import annotations

import math
import time
from itertools import combinations
from typing import Iterable

import numpy as np

from src.baselines import local_search_pairing
from src.channels import NTNChannelMix
from src.utils.metrics import (
    NomaConfig,
    assignment_sum_rate,
)


def _count_pairings(K: int, N: int) -> int:
    """Number of distinct K=2N "unordered-pair" assignments to N subcarriers.

    = C(K,2) · C(K-2,2) · ... · C(2,2)   /   N!
    """
    assert K == 2 * N, "exhaustive helper only supports K = 2N."
    num = 1
    pool = K
    for _ in range(N):
        num *= math.comb(pool, 2)
        pool -= 2
    return num // math.factorial(N)


def _all_pairings(K: int, N: int) -> Iterable[list[tuple[int, int]]]:
    """Yield every distinct assignment of K=2N users to N subcarriers.

    Each yielded item is a list of length N where item[n] = (i, j) (unordered
    user pair on subcarrier n). Subcarriers are distinguishable, pairs are not.
    """
    users = list(range(K))

    def _rec(rem: list[int], so_far: list[tuple[int, int]]):
        if not rem:
            yield list(so_far)
            return
        a = rem[0]
        for b_idx in range(1, len(rem)):
            b = rem[b_idx]
            new_rem = rem[1:b_idx] + rem[b_idx + 1:]
            so_far.append((a, b))
            yield from _rec(new_rem, so_far)
            so_far.pop()

    # The recursion above pairs users in a fixed order then assigns the N
    # resulting unordered pairs to the N subcarriers via permutation; that
    # ordering is what makes "subcarriers distinguishable" in our counting.
    from itertools import permutations
    base_pairs_iter = _rec(users, [])
    for base_pairs in base_pairs_iter:
        for perm in permutations(range(N)):
            assignment = [base_pairs[perm[n]] for n in range(N)]
            yield assignment


def _exhaustive_best(G: np.ndarray, cfg: NomaConfig) -> tuple[np.ndarray, float]:
    """Slow but correct: return the globally optimal (pairs, sum_rate)."""
    K, N = G.shape
    best_rate = -1.0
    best_pairs = None
    for assignment in _all_pairings(K, N):
        pairs = np.array([
            (i, j) if G[i, n] >= G[j, n] else (j, i)
            for n, (i, j) in enumerate(assignment)
        ], dtype=np.int64)
        rate, _ = assignment_sum_rate(G, pairs, cfg)
        if rate > best_rate:
            best_rate = rate
            best_pairs = pairs
    return best_pairs, best_rate


def main() -> None:
    print(f"{'(K, N)':<12}{'#pairings':>16}{'reduced':>16}")
    for (K, N) in [(4, 2), (6, 3), (8, 4), (10, 5), (12, 6), (14, 7), (16, 8)]:
        n = _count_pairings(K, N)
        # "reduced" counts only the order-1 base pairs (without subcarrier
        # permutations) -- much smaller and what we'd practically enumerate
        # if subcarrier identity didn't matter.  We still need ×N! for the
        # full search, included in `n`.
        base = math.prod(math.comb(K - 2 * i, 2) for i in range(N)) // math.factorial(N)
        print(f"K={K:<2} N={N:<2}  {n:>16,}  {base:>16,}")
    print()

    # ---------------------------------------------------------------
    print("--- per-sample exhaustive timing ---")
    cfg = NomaConfig()
    rng = np.random.default_rng(0)
    ch = NTNChannelMix()

    for (K, N) in [(8, 4), (10, 5), (12, 6)]:
        batch = ch.sample(1, K, N, rng=rng)
        G = batch.G[0].numpy().astype(np.float64)
        n_pairings = _count_pairings(K, N)
        t0 = time.time()
        _, opt_rate = _exhaustive_best(G, cfg)
        dt = time.time() - t0
        # LS for comparison
        _, ls_rate = local_search_pairing(G, cfg)
        gap = (opt_rate - ls_rate) / max(opt_rate, 1e-9) * 100
        print(
            f"K={K:<2} N={N:<2}  "
            f"pairings={n_pairings:>9,}  "
            f"time={dt:7.3f} s  "
            f"opt={opt_rate:.3f}  LS={ls_rate:.3f}  "
            f"LS gap={gap:5.2f}%"
        )

    # ---------------------------------------------------------------
    print()
    print("--- projected wall-clock for full 2000-sample test set ---")
    # We use the K=12 measured per-sample time below.
    # If above loop did not include (12,6) (e.g. too slow), edit accordingly.


if __name__ == "__main__":
    main()
