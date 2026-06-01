"""Dual-constraint loss for NOMA pairing.

Three components, all averaged over the batch:

1. **BCE on entries**:  binary cross-entropy between predicted P[k,n] and
   target S[k,n] in {0, 1}. Direct supervision signal.

2. **Column constraint (MSE_col)**: ``(sum_k P[k, n] - 2)^2`` averaged over n
   and the batch. Encourages every subcarrier to be selected by exactly 2
   users (NOMA pairing).

3. **Row constraint (MSE_row)**:  ``(sum_n P[k, n] - 1)^2`` averaged over k
   and the batch. Encourages every user to be selected by exactly 1
   subcarrier (full coverage when K = 2N).

The total loss is

    L = BCE + lambda_col * MSE_col + lambda_row * MSE_row

`lambda_col` follows the base paper's λ=10 default; `lambda_row` was
introduced by the previous topic1 repo to symmetrise the structural penalty.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossConfig:
    lambda_col: float = 10.0
    lambda_row: float = 5.0


def pairing_loss(
    logits: torch.Tensor,        # (B, K, N) raw model output
    target: torch.Tensor,        # (B, K, N) {0,1}
    cfg: LossConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the dual-constraint loss and per-component breakdown."""
    cfg = cfg or LossConfig()
    P = torch.sigmoid(logits)

    # BCE-with-logits is more numerically stable than sigmoid + BCE.
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")

    # Column sum constraint: each subcarrier should sum to 2.
    col_sum = P.sum(dim=1)                           # (B, N)
    target_col = torch.full_like(col_sum, 2.0)
    mse_col = F.mse_loss(col_sum, target_col, reduction="mean")

    # Row sum constraint: each user should sum to 1.
    row_sum = P.sum(dim=2)                           # (B, K)
    target_row = torch.full_like(row_sum, 1.0)
    mse_row = F.mse_loss(row_sum, target_row, reduction="mean")

    total = bce + cfg.lambda_col * mse_col + cfg.lambda_row * mse_row
    return {
        "loss": total,
        "bce": bce.detach(),
        "mse_col": mse_col.detach(),
        "mse_row": mse_row.detach(),
    }
