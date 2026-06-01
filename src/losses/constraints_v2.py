"""Constraint loss v2: original three terms + a differentiable SIC-safety term.

This file is a strict superset of `constraints.py`. The original file is left
untouched so existing experiments remain reproducible.

New term
--------
For each pair of users (i, j) that the model would place on subcarrier n, the
SIC-safety condition is

    g_strong(n) / g_weak(n)  >=  min_gain_gap        (default 1.5)

Equivalently in log space:

    log10(g_i) - log10(g_j)  >=  log10(min_gain_gap)         when g_i >= g_j

Since the model emits soft probabilities P[k, n] = sigmoid(logits[k, n]), we
build a SIC-violation surrogate that mass-weights the violations by the joint
"both users selected on subcarrier n" probability:

    For each subcarrier n and each ordered user pair (i, j), i != j:
        w_ij_n     = P[i, n] * P[j, n]                  # soft co-selection mass
        gap_ij_n   = | log10(G[i, n]) - log10(G[j, n]) |
        violation  = ReLU(log10(min_gap) - gap_ij_n)
        L_SIC     += w_ij_n * violation ** 2

    L_SIC /= (B * N)                                    # batch + subcarrier mean

When a pair is comfortably SIC-safe (gap_ij_n > log10(min_gap)), violation is
zero and the term vanishes; when it is borderline or violated, the gradient
flows back through P[i, n] and P[j, n], pushing the model away from such
co-selections.

This is consistent with the project's existing soft-constraint style (BCE +
MSE on row/col sums), where everything is computed on sigmoid probabilities
rather than hard pairings.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class LossConfigV2:
    lambda_col: float = 10.0
    lambda_row: float = 5.0
    lambda_sic: float = 5.0
    min_gain_gap: float = 1.5


def pairing_loss_v2(
    logits: torch.Tensor,       # (B, K, N) raw model output
    target: torch.Tensor,       # (B, K, N) {0,1}
    G: torch.Tensor,            # (B, K, N) raw CNRs (linear, positive)
    cfg: LossConfigV2 | None = None,
) -> dict[str, torch.Tensor]:
    """BCE + col/row constraints + soft SIC-safety penalty."""
    cfg = cfg or LossConfigV2()
    P = torch.sigmoid(logits)
    B, K, N = logits.shape

    # ---- original three terms ---------------------------------------------
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")

    col_sum = P.sum(dim=1)                       # (B, N)
    mse_col = F.mse_loss(col_sum, torch.full_like(col_sum, 2.0), reduction="mean")

    row_sum = P.sum(dim=2)                       # (B, K)
    mse_row = F.mse_loss(row_sum, torch.full_like(row_sum, 1.0), reduction="mean")

    # ---- new: soft SIC penalty --------------------------------------------
    # log10(G) clamped for numerical stability
    log_g = torch.log10(G.clamp_min(1e-12))                       # (B, K, N)
    # Pairwise absolute log-gap: shape (B, K, K, N)
    #   gap[b, i, j, n] = |log10 G[b, i, n] - log10 G[b, j, n]|
    log_g_i = log_g.unsqueeze(2)                                  # (B, K, 1, N)
    log_g_j = log_g.unsqueeze(1)                                  # (B, 1, K, N)
    gap = (log_g_i - log_g_j).abs()                               # (B, K, K, N)

    log_min_gap = math.log10(max(cfg.min_gain_gap, 1.0 + 1e-9))
    violation = F.relu(log_min_gap - gap)                         # (B, K, K, N)

    # Soft co-selection weight: P[b,i,n] * P[b,j,n]
    P_i = P.unsqueeze(2)                                          # (B, K, 1, N)
    P_j = P.unsqueeze(1)                                          # (B, 1, K, N)
    w = P_i * P_j                                                 # (B, K, K, N)

    # Zero out i == j diagonal (no self-pair).
    eye = torch.eye(K, device=logits.device, dtype=w.dtype).view(1, K, K, 1)
    w = w * (1.0 - eye)

    # Sum over (i, j) pairs and N subcarriers, then mean over batch.
    sic_term = (w * violation.pow(2)).sum(dim=(1, 2, 3))          # (B,)
    # Normalise so the magnitude is roughly comparable to mse_col/mse_row:
    # divide by N to get a per-subcarrier mean.
    mse_sic = sic_term.mean() / max(N, 1)

    total = (
        bce
        + cfg.lambda_col * mse_col
        + cfg.lambda_row * mse_row
        + cfg.lambda_sic * mse_sic
    )
    return {
        "loss": total,
        "bce": bce.detach(),
        "mse_col": mse_col.detach(),
        "mse_row": mse_row.detach(),
        "mse_sic": mse_sic.detach(),
    }
