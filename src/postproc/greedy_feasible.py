"""Greedy feasibility projection for fixed-size NOMA pairing.

Input:  model probability matrix P of shape (K, N) (or batched (B, K, N)).
Output: pair list of shape (N, 2) per sample, with the strong-then-weak slot
        ordering already applied (using the original CNR matrix G to determine
        which user is strong).

Algorithm
---------
1. Flatten all entries (k, n) and sort by P value, descending.
2. Greedily accept (k, n) pairs while respecting:
   - each user k accepted at most once,
   - each subcarrier n accepted at most twice.
3. After the greedy sweep, if any user is still unassigned (can happen with
   noisy logits), fall back to filling them into the first subcarrier with a
   free slot. This guarantees full feasibility for K = 2N.
4. For each subcarrier, order the two assigned users so that the higher CNR
   user (according to G) sits at slot 0 (the "strong" user).
"""
from __future__ import annotations

import numpy as np
import torch


def greedy_project_one(
    P: np.ndarray,                 # (K, N) probabilities
    G: np.ndarray,                 # (K, N) CNRs (used for strong/weak ordering)
) -> np.ndarray:
    """Return (N, 2) pair list satisfying the K=2N feasibility constraints."""
    K, N = P.shape
    assert K == 2 * N, f"greedy_project_one expects K=2N, got K={K}, N={N}"

    # 1) sort all (k, n) entries by P descending
    order = np.argsort(-P.ravel(), kind="stable")
    used_user = np.zeros(K, dtype=bool)
    sub_count = np.zeros(N, dtype=np.int64)
    assignment_per_sub: list[list[int]] = [[] for _ in range(N)]

    for idx in order:
        k = int(idx // N)
        n = int(idx % N)
        if used_user[k] or sub_count[n] >= 2:
            continue
        used_user[k] = True
        sub_count[n] += 1
        assignment_per_sub[n].append(k)
        if used_user.all() and (sub_count == 2).all():
            break

    # 2) fallback: assign any leftover users to subcarriers with free slots
    leftover_users = np.where(~used_user)[0].tolist()
    for k in leftover_users:
        for n in range(N):
            if sub_count[n] < 2:
                sub_count[n] += 1
                assignment_per_sub[n].append(k)
                used_user[k] = True
                break

    # 3) build (N, 2) array with strong-then-weak ordering
    pairs = np.full((N, 2), -1, dtype=np.int64)
    for n in range(N):
        slots = assignment_per_sub[n]
        if len(slots) == 0:
            continue
        if len(slots) == 1:
            pairs[n, 0] = slots[0]
            continue
        a, b = slots[0], slots[1]
        if G[a, n] >= G[b, n]:
            pairs[n] = (a, b)
        else:
            pairs[n] = (b, a)
    return pairs


def greedy_project_batch(
    P: torch.Tensor,               # (B, K, N) probabilities
    G: torch.Tensor,               # (B, K, N) CNRs
) -> np.ndarray:
    """Vectorised wrapper: returns (B, N, 2) numpy array of pairs."""
    P_np = P.detach().cpu().numpy().astype(np.float64)
    G_np = G.detach().cpu().numpy().astype(np.float64)
    B, K, N = P_np.shape
    out = np.full((B, N, 2), -1, dtype=np.int64)
    for b in range(B):
        out[b] = greedy_project_one(P_np[b], G_np[b])
    return out
