"""Fixed-size NTN-aware Transformer for NOMA pairing (Direction 1 model).

Differences vs. the base paper's encoder
----------------------------------------
* Token = [normalised G_row, per-user mean, per-subcarrier mean (broadcast)] +
  link_type embedding + elevation + doppler (NTN side-info from Direction 1).
* User-id embedding (positional code along K) and subcarrier-id embedding
  (positional code along N) — the same trick as the previous topic1 repo.
* Norm-first encoder layers with GELU activation (slightly more stable than
  the base paper's post-norm + ReLU when training on heterogeneous channels).
* Output head: per-token linear projection to N logits + sigmoid -> P[k, n].

The output is a (K, N) probability matrix; feasibility (each row sum=1, each
column sum=2 when K=2N) is enforced by the loss + post-processing, not by
softmax. This matches both the base paper formulation and the previous topic1.

Forward signature
-----------------
    forward(G, link_type, elev_angle, doppler) -> P  (B, K, N)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from src.channels.base import LINK_TYPES


@dataclass
class TransformerFixedConfig:
    K: int = 12
    N: int = 6
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 4
    dim_feedforward: int = 256
    dropout: float = 0.1
    use_ntn_token: bool = True             # if False, fall back to non-NTN baseline token
    n_link_types: int = field(default=len(LINK_TYPES))


# ---------------------------------------------------------------------------
# Token construction
# ---------------------------------------------------------------------------

def _normalise_G(G: torch.Tensor) -> torch.Tensor:
    """Per-sample log-then-standardise normalisation on G.

    Bring CNRs (which span ~5 orders of magnitude across S-G/U-G) into a
    Transformer-friendly scale without losing relative ordering.
    """
    g_log = torch.log10(G.clamp_min(1e-12))                 # (B, K, N)
    mean = g_log.mean(dim=(1, 2), keepdim=True)
    std = g_log.std(dim=(1, 2), keepdim=True).clamp_min(1e-3)
    return (g_log - mean) / std


class TokenBuilder(nn.Module):
    """Build per-user tokens of dimension d_model.

    Composition (concatenation along feature axis), then linear projection:

        raw_feat = [G_row(N), user_mean(1), sub_mean(N)]                   # 2N+1 dims
        if use_ntn_token:
            raw_feat += [elev_user_avg(1), doppler_user_avg(1)]            # +2 dims
        token = Linear(raw_feat) + user_id_emb + (optional) link_type_emb

    Subcarrier-id is injected through the *N feature columns* (since each row
    already encodes per-subcarrier values), so an explicit sub_id embedding is
    fused into the encoder via a learned position table along the N axis used
    by the output head (not here).
    """

    def __init__(self, cfg: TransformerFixedConfig):
        super().__init__()
        self.cfg = cfg

        in_dim = 2 * cfg.N + 1                       # G_row + user_mean + sub_mean
        if cfg.use_ntn_token:
            in_dim += 2                              # elev_user_avg + doppler_user_avg

        self.proj = nn.Linear(in_dim, cfg.d_model)
        self.user_pos = nn.Embedding(cfg.K, cfg.d_model)
        if cfg.use_ntn_token:
            self.link_emb = nn.Embedding(cfg.n_link_types, cfg.d_model)
        else:
            self.link_emb = None

    def forward(
        self,
        G: torch.Tensor,                # (B, K, N) raw CNR
        link_type: torch.Tensor,        # (B, K, N) long
        elev_angle: torch.Tensor,       # (B, K, N) float (radians)
        doppler: torch.Tensor,          # (B, K, N) float in [-1, 1]
    ) -> torch.Tensor:
        B, K, N = G.shape
        cfg = self.cfg

        Gn = _normalise_G(G)                                      # (B, K, N)
        user_mean = Gn.mean(dim=2, keepdim=True)                  # (B, K, 1)
        sub_mean = Gn.mean(dim=1, keepdim=True).expand(-1, K, -1) # (B, K, N)

        feats = [Gn, user_mean, sub_mean]                         # (B, K, 2N+1)
        if cfg.use_ntn_token:
            elev_user = elev_angle.mean(dim=2, keepdim=True)      # (B, K, 1)
            dopp_user = doppler.mean(dim=2, keepdim=True)         # (B, K, 1)
            feats.extend([elev_user, dopp_user])
        x = torch.cat(feats, dim=-1)                              # (B, K, in_dim)
        x = self.proj(x)                                          # (B, K, d_model)

        # User-id embedding (learned positional code along K).
        user_ids = torch.arange(K, device=x.device).unsqueeze(0).expand(B, K)
        x = x + self.user_pos(user_ids)

        # Link-type embedding (per user; we average over N to get one per user).
        if self.link_emb is not None:
            # All subcarriers of a user share the same link in our channel model;
            # take the first as representative.
            link_per_user = link_type[..., 0]                     # (B, K)
            x = x + self.link_emb(link_per_user)

        return x                                                  # (B, K, d_model)


# ---------------------------------------------------------------------------
# Output head: produce per-(user, subcarrier) score
# ---------------------------------------------------------------------------

class PairingHead(nn.Module):
    """Map encoded user tokens to (K, N) selection logits.

    We learn a subcarrier embedding table (N x d_model). For each (user k, sub n)
    we score by inner-product:  s[k, n] = <enc[k], sub_emb[n]> / sqrt(d).
    This mirrors a query-key attention but as a parameterised lookup, keeping
    the head tiny.
    """

    def __init__(self, d_model: int, N: int):
        super().__init__()
        self.sub_emb = nn.Embedding(N, d_model)
        self.scale = d_model ** -0.5

    def forward(self, enc: torch.Tensor) -> torch.Tensor:
        # enc: (B, K, d_model);  sub_emb.weight: (N, d_model)
        logits = torch.einsum("bkd,nd->bkn", enc, self.sub_emb.weight) * self.scale
        return logits                                             # (B, K, N)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class TransformerFixed(nn.Module):
    def __init__(self, cfg: Optional[TransformerFixedConfig] = None):
        super().__init__()
        self.cfg = cfg or TransformerFixedConfig()
        c = self.cfg

        self.tokenizer = TokenBuilder(c)
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.n_heads,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,                  # norm-first for stability
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
        self.head = PairingHead(c.d_model, c.N)

    # ------------------------------------------------------------------
    def forward(
        self,
        G: torch.Tensor,
        link_type: torch.Tensor,
        elev_angle: torch.Tensor,
        doppler: torch.Tensor,
    ) -> torch.Tensor:
        """Returns logits of shape (B, K, N). Apply sigmoid for probabilities."""
        x = self.tokenizer(G, link_type, elev_angle, doppler)     # (B, K, d_model)
        h = self.encoder(x)                                       # (B, K, d_model)
        logits = self.head(h)                                     # (B, K, N)
        return logits

    @torch.no_grad()
    def predict_prob(
        self,
        G: torch.Tensor,
        link_type: torch.Tensor,
        elev_angle: torch.Tensor,
        doppler: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward(G, link_type, elev_angle, doppler))
