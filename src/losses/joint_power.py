"""Differentiable joint pairing + power loss for the overnight-C experiment.

Background
----------
Standard NOMA sum-rate (one subcarrier with strong user i, weak user j,
total power Pt, alpha_strong + alpha_weak = 1, g_i >= g_j):

    R_strong = log2(1 + alpha_strong * Pt * g_i)
    R_weak   = log2(1 + alpha_weak * Pt * g_j / (1 + alpha_strong * Pt * g_j))

With predicted pairing probabilities P[k, n] in (0, 1) and predicted
alpha_strong[k, n] in [alpha_lo, alpha_hi], we build a SOFT sum-rate per
subcarrier by enumerating all ordered user pairs (i, j) and weighting:

    For each n, for each ordered (i, j) with i != j:
        w_ij_n     = P[i, n] * P[j, n]
        # Use observed CNRs to decide ordering (strong = max(g_i, g_j))
        # but route gradient via the predicted alpha & P, not through the
        # ordering itself (ordering is a hard decision).
        g_s = max(g_i, g_j); g_w = min(g_i, g_j)
        a_s = alpha picked from the predicted-strong side (see below)
        a_w = 1 - a_s
        R_ij_n = log2(1 + a_s * Pt * g_s) + log2(1 + a_w*Pt*g_w / (1+a_s*Pt*g_w))
    soft_rate_n = sum_ij w_ij_n * R_ij_n / sum_ij w_ij_n  (weighted mean)
    sum_rate    = mean over n

Loss
----
    L_total = -lambda_sr * sum_rate                      (maximise rate)
            + lambda_bce * BCE(pair_logits, target_S)    (anchor to LS labels)
            + lambda_col * MSE(col_sum, 2)
            + lambda_row * MSE(row_sum, 1)
            + lambda_sic * soft_sic_penalty              (optional, like v2)

The BCE anchor is kept (with a small weight) because it stabilises early
training: without it, the soft sum-rate gradient is too weak/noisy and the
model just learns trivial solutions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class JointPowerLossConfig:
    lambda_sr: float = 1.0         # weight on (negative) sum-rate
    lambda_bce: float = 0.5        # anchor BCE on pairing labels
    lambda_col: float = 10.0
    lambda_row: float = 5.0
    lambda_sic: float = 0.0        # 0 = disable SIC penalty
    min_gain_gap: float = 1.5
    Pt: float = 1.0


def _soft_sum_rate(
    pair_logits: torch.Tensor,   # (B, K, N)
    alpha_strong: torch.Tensor,  # (B, K, N), in [lo, hi]
    G: torch.Tensor,             # (B, K, N)
    Pt: float = 1.0,
) -> torch.Tensor:
    """Soft, differentiable sum-rate per sample (averaged over N), shape (B,)."""
    P = torch.sigmoid(pair_logits)                           # (B, K, N)
    B, K, N = G.shape

    # Pairwise tensors: index i = user_a, j = user_b
    g_i = G.unsqueeze(2)                                     # (B, K, 1, N)
    g_j = G.unsqueeze(1)                                     # (B, 1, K, N)
    P_i = P.unsqueeze(2)                                     # (B, K, 1, N)
    P_j = P.unsqueeze(1)                                     # (B, 1, K, N)
    a_i = alpha_strong.unsqueeze(2)                          # (B, K, 1, N)
    a_j = alpha_strong.unsqueeze(1)                          # (B, 1, K, N)

    # Determine soft "i is strong" via a steep sigmoid on log gain ratio.
    # This keeps the ordering differentiable while still favouring the truly
    # stronger user. Temperature 50 is steep enough to be nearly hard.
    log_ratio = torch.log10(g_i.clamp_min(1e-12)) - torch.log10(g_j.clamp_min(1e-12))
    s_is_strong = torch.sigmoid(50.0 * log_ratio)            # (B, K, K, N), ~1 if g_i >> g_j

    # Convex combination of (g_s, g_w, a_s) according to which is strong:
    g_s = s_is_strong * g_i + (1 - s_is_strong) * g_j
    g_w = s_is_strong * g_j + (1 - s_is_strong) * g_i
    a_s = s_is_strong * a_i + (1 - s_is_strong) * a_j
    a_w = 1.0 - a_s

    # Pair rate
    r_strong = torch.log2(1.0 + a_s * Pt * g_s)
    denom = 1.0 + a_s * Pt * g_w
    r_weak = torch.log2(1.0 + (a_w * Pt * g_w) / denom.clamp_min(1e-9))
    R = r_strong + r_weak                                    # (B, K, K, N)

    # Co-selection mass (zero diagonal)
    w = P_i * P_j                                            # (B, K, K, N)
    eye = torch.eye(K, device=G.device, dtype=w.dtype).view(1, K, K, 1)
    w = w * (1.0 - eye)

    # For each (b, n), normalise weights so they sum to ~1; gives a weighted
    # mean per-subcarrier rate.
    w_sum = w.sum(dim=(1, 2)).clamp_min(1e-6)                # (B, N)
    soft_rate_per_n = (w * R).sum(dim=(1, 2)) / w_sum        # (B, N)
    sum_rate = soft_rate_per_n.mean(dim=1)                   # (B,)
    return sum_rate


def joint_power_loss(
    pair_logits: torch.Tensor,   # (B, K, N)
    alpha_strong: torch.Tensor,  # (B, K, N)
    target: torch.Tensor,        # (B, K, N), {0,1}
    G: torch.Tensor,             # (B, K, N)
    cfg: JointPowerLossConfig | None = None,
) -> dict[str, torch.Tensor]:
    cfg = cfg or JointPowerLossConfig()
    P = torch.sigmoid(pair_logits)
    B, K, N = pair_logits.shape

    bce = F.binary_cross_entropy_with_logits(pair_logits, target, reduction="mean")

    col_sum = P.sum(dim=1)
    mse_col = F.mse_loss(col_sum, torch.full_like(col_sum, 2.0), reduction="mean")
    row_sum = P.sum(dim=2)
    mse_row = F.mse_loss(row_sum, torch.full_like(row_sum, 1.0), reduction="mean")

    # Soft sum-rate (maximise -> negate)
    sr = _soft_sum_rate(pair_logits, alpha_strong, G, Pt=cfg.Pt)   # (B,)
    sr_loss = -sr.mean()

    # Optional SIC penalty (same form as constraints_v2.py)
    if cfg.lambda_sic > 0:
        log_g = torch.log10(G.clamp_min(1e-12))
        gap = (log_g.unsqueeze(2) - log_g.unsqueeze(1)).abs()
        log_min_gap = math.log10(max(cfg.min_gain_gap, 1.0 + 1e-9))
        violation = F.relu(log_min_gap - gap)
        w = P.unsqueeze(2) * P.unsqueeze(1)
        eye = torch.eye(K, device=G.device, dtype=w.dtype).view(1, K, K, 1)
        w = w * (1.0 - eye)
        sic_term = (w * violation.pow(2)).sum(dim=(1, 2, 3))
        mse_sic = sic_term.mean() / max(N, 1)
    else:
        mse_sic = torch.zeros((), device=G.device)

    total = (
        cfg.lambda_sr * sr_loss
        + cfg.lambda_bce * bce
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
        "sum_rate": sr.mean().detach(),
        "alpha_mean": alpha_strong.mean().detach(),
        "alpha_std": alpha_strong.std().detach(),
    }
