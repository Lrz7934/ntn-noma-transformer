"""Baseline channel model: terrestrial path-loss + Rician fading.

This reproduces the channel used in the previous `topic1/` repo (and is also
a generalisation of the base paper's Rayleigh setup, which corresponds to
``K_factor_db == -inf`` here). It is the **D1-A** baseline channel.

Side-info fields (link_type / elev_angle / doppler) are zero-filled so that
the token layer can simply concatenate them without branching.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .base import (
    LINK_TYPE_TO_ID,
    ChannelBatch,
    _rician_amplitude,
    _shadowing_db,
    db_to_linear,
    fspl_db,
)


@dataclass
class RicianConfig:
    """Configuration of the terrestrial path-loss + Rician channel."""

    cell_radius_m: float = 500.0      # users uniformly placed in [r_min, cell_radius]
    cell_inner_m: float = 30.0        # avoid singular distances at BS
    freq_hz: float = 2.0e9            # 2 GHz carrier
    K_factor_db: float = 7.0          # Rician K factor (≈ 5 -> 7 dB), -inf => Rayleigh
    shadow_sigma_db: float = 4.0      # lognormal shadow std
    noise_dbm: float = -100.0         # thermal noise per subcarrier
    tx_power_dbm: float = 30.0        # per-link reference Tx power for CNR scaling
    cnr_log_clip_db: tuple[float, float] = (-30.0, 50.0)  # numerical safety


class RicianChannel:
    """Generate ``(B, K, N)`` CNR matrices under terrestrial Rician fading.

    Physical model
    --------------
    For each user k we sample a distance d_k uniformly in
    [cell_inner, cell_radius] (squared distribution -> uniform area).
    Path loss in dB: PL = FSPL(d, f) + shadow.
    Per-subcarrier small-scale: independent Rician with given K-factor,
    unit-mean-power.
    CNR linear: 10^((Tx_dBm - PL_dB - Noise_dBm)/10) * |h|^2.
    """

    name = "rician"

    def __init__(self, config: Optional[RicianConfig] = None):
        self.cfg = config or RicianConfig()

    # ------------------------------------------------------------------
    def sample(
        self,
        batch_size: int,
        K: int,
        N: int,
        rng: Optional[np.random.Generator] = None,
    ) -> ChannelBatch:
        rng = rng or np.random.default_rng()
        cfg = self.cfg

        # ---- large scale (per user, shared across subcarriers) ----
        # Uniform in area: r = sqrt(U) * (R - r0) + r0  (approx; good enough)
        u = rng.uniform(0.0, 1.0, size=(batch_size, K))
        d = cfg.cell_inner_m + (cfg.cell_radius_m - cfg.cell_inner_m) * np.sqrt(u)
        pl_db = fspl_db(d, cfg.freq_hz)                                # (B, K)
        if cfg.shadow_sigma_db > 0:
            pl_db = pl_db + _shadowing_db(cfg.shadow_sigma_db, (batch_size, K), rng)

        # ---- small scale (per user x subcarrier) ----
        if np.isfinite(cfg.K_factor_db):
            K_lin = db_to_linear(cfg.K_factor_db)
            h_amp = _rician_amplitude(K_lin, (batch_size, K, N), rng)  # (B, K, N)
        else:  # Rayleigh limit
            h_amp = _rician_amplitude(0.0, (batch_size, K, N), rng)
        h_pow = h_amp ** 2                                             # |h|^2

        # ---- combine to CNR (linear) ----
        budget_db = cfg.tx_power_dbm - cfg.noise_dbm                   # scalar
        # broadcast pl_db to (B,K,1) so that all subcarriers share large-scale
        cnr_db = budget_db - pl_db[..., None] + 10.0 * np.log10(np.maximum(h_pow, 1e-30))
        lo, hi = cfg.cnr_log_clip_db
        cnr_db = np.clip(cnr_db, lo, hi)
        cnr = db_to_linear(cnr_db)                                     # (B, K, N)

        # ---- to torch + zero-filled NTN side-info ----
        G = torch.from_numpy(cnr.astype(np.float32))
        link_id = LINK_TYPE_TO_ID["RICIAN"]
        link_type = torch.full((batch_size, K, N), link_id, dtype=torch.long)
        zeros = torch.zeros((batch_size, K, N), dtype=torch.float32)

        return ChannelBatch(
            G=G,
            link_type=link_type,
            elev_angle=zeros,
            doppler=zeros,
            meta={"channel": "rician", "distance_m_mean": float(d.mean())},
        )
