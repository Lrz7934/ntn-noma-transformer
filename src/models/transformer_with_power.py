"""Transformer with joint pairing + power-allocation heads.

This file is NEW for the overnight-C experiment. The original
`transformer_fixed.py` is untouched.

What's added vs. transformer_fixed.py
-------------------------------------
* **PowerHead**: a small MLP on each user token that outputs a scalar
  ``alpha_strong_logit`` per (user, subcarrier). At inference time we read
  off, for each subcarrier, the alpha_strong of the user actually assigned
  as strong (after greedy projection).
* The forward returns BOTH (pairing_logits, alpha_strong_pred), so the
  training loop can compute a differentiable sum-rate.
* The alpha is squashed via sigmoid into [alpha_lo, alpha_hi] (default
  [0.10, 0.50], matching SIC-safe regime where strong user gets less power
  than weak user).

Output contract
---------------
  forward(G, link_type, elev, doppler)
    -> pairing_logits:  (B, K, N) — same semantics as original model
       alpha_strong:    (B, K, N) — alpha_strong if user k were strong on n
                                    (only the actually-selected strong
                                    user's value is used at inference time;
                                    we still produce K×N during training so
                                    the soft sum-rate is differentiable
                                    w.r.t. all pairing probabilities)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.channels.base import LINK_TYPES
from src.models.transformer_fixed import TokenBuilder, PairingHead


@dataclass
class TransformerWithPowerConfig:
    K: int = 12
    N: int = 6
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    dim_feedforward: int = 256
    dropout: float = 0.1
    use_ntn_token: bool = True
    n_link_types: int = field(default=len(LINK_TYPES))
    # Power head config
    alpha_lo: float = 0.10
    alpha_hi: float = 0.50


class PowerHead(nn.Module):
    """Per-(user, subcarrier) alpha_strong predictor.

    Architecture: same idea as PairingHead — learn a subcarrier embedding and
    combine with the user token. Output goes through sigmoid then linear-map
    into [alpha_lo, alpha_hi].
    """

    def __init__(self, d_model: int, N: int, alpha_lo: float, alpha_hi: float):
        super().__init__()
        self.sub_emb = nn.Embedding(N, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.alpha_lo = alpha_lo
        self.alpha_hi = alpha_hi

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        # enc: (B, K, d_model); sub_emb.weight: (N, d_model)
        B, K, d = enc.shape
        N = self.sub_emb.num_embeddings
        # Build (B, K, N, 2d) by tile + concat
        sub = self.sub_emb.weight.view(1, 1, N, d).expand(B, K, N, d)
        user = enc.unsqueeze(2).expand(B, K, N, d)
        x = torch.cat([user, sub], dim=-1)                      # (B, K, N, 2d)
        raw = self.mlp(x).squeeze(-1)                           # (B, K, N)
        alpha = torch.sigmoid(raw) * (self.alpha_hi - self.alpha_lo) + self.alpha_lo
        return alpha                                            # (B, K, N), in [lo, hi]


class TransformerWithPower(nn.Module):
    def __init__(self, cfg: Optional[TransformerWithPowerConfig] = None):
        super().__init__()
        self.cfg = cfg or TransformerWithPowerConfig()
        c = self.cfg

        # Build a TokenBuilder-compatible config via the existing class.
        from src.models.transformer_fixed import TransformerFixedConfig
        tb_cfg = TransformerFixedConfig(
            K=c.K, N=c.N, d_model=c.d_model, n_layers=c.n_layers,
            n_heads=c.n_heads, dim_feedforward=c.dim_feedforward,
            dropout=c.dropout, use_ntn_token=c.use_ntn_token,
            n_link_types=c.n_link_types,
        )
        self.tokenizer = TokenBuilder(tb_cfg)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model, nhead=c.n_heads,
            dim_feedforward=c.dim_feedforward, dropout=c.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        self.pair_head = PairingHead(c.d_model, c.N)
        self.power_head = PowerHead(c.d_model, c.N, c.alpha_lo, c.alpha_hi)

    def forward(
        self,
        G: torch.Tensor,
        link_type: torch.Tensor,
        elev_angle: torch.Tensor,
        doppler: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.tokenizer(G, link_type, elev_angle, doppler)   # (B, K, d)
        h = self.encoder(x)                                     # (B, K, d)
        pair_logits = self.pair_head(h)                         # (B, K, N)
        alpha = self.power_head(h)                              # (B, K, N), in [lo, hi]
        return pair_logits, alpha
