"""NTN (Non-Terrestrial Network) heterogeneous channel models.

Three link profiles, all sharing the same `ChannelGenerator` interface so they
can be plugged into the same training loop as `RicianChannel`.

* **S-G** (Satellite -> Ground): LEO @ 600 km, FSPL + atmospheric loss +
  shadow + Rician with elevation-adaptive K. Doppler dominant.
* **S-U** (Satellite -> UAV): LEO @ 600 km <-> UAV @ 100 m AGL. Near-LoS,
  high Rician K, Doppler still dominant.
* **U-G** (UAV -> Ground): UAV @ 100 m, LoS probability per 3GPP TR 36.777
  (suburban) -> Rician (LoS) or Rayleigh (NLoS); negligible Doppler.

The `NTNChannelMix` class samples each batch with a configurable proportion of
the three link types **per user row** of the CNR matrix, modelling the
realistic case where different ground users connect through different NTN
paths simultaneously.

Reference geometry (consistent units throughout)
------------------------------------------------
- Heights are AGL in metres.
- Elevation angle is the user-side elevation (radians, in [0, pi/2]).
- Doppler is normalised to [-1, 1] by the maximum LEO Doppler (~25 kHz @ 2 GHz).
"""
from __future__ import annotations

from dataclasses import dataclass, field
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


# ---------------------------------------------------------------------------
# Per-link configs
# ---------------------------------------------------------------------------

@dataclass
class SGConfig:
    """Satellite-to-Ground LEO link."""

    sat_height_m: float = 600_000.0
    elev_min_deg: float = 20.0
    elev_max_deg: float = 90.0
    freq_hz: float = 2.0e9                    # S-band
    atmos_loss_db: float = 0.5                # mean atmospheric loss
    shadow_sigma_db: float = 4.0
    K_min_db: float = 8.0                     # Rician K at low elevation
    K_max_db: float = 14.0                    # Rician K at high elevation
    doppler_max_hz: float = 25_000.0
    noise_dbm: float = -100.0
    tx_power_dbm: float = 50.0                # higher EIRP for satellite
    cnr_log_clip_db: tuple[float, float] = (-30.0, 50.0)


@dataclass
class SUConfig:
    """Satellite-to-UAV LEO link (close to free space)."""

    sat_height_m: float = 600_000.0
    uav_height_m: float = 100.0
    elev_min_deg: float = 30.0                # UAV typically at higher elev
    elev_max_deg: float = 90.0
    freq_hz: float = 2.0e9
    atmos_loss_db: float = 0.2                # less atmospheric loss
    shadow_sigma_db: float = 2.0
    K_min_db: float = 12.0
    K_max_db: float = 18.0
    doppler_max_hz: float = 25_000.0
    noise_dbm: float = -100.0
    tx_power_dbm: float = 50.0
    cnr_log_clip_db: tuple[float, float] = (-30.0, 50.0)


@dataclass
class UGConfig:
    """UAV-to-Ground link with elevation-dependent LoS probability.

    LoS-probability model (3GPP TR 36.777, suburban):
        P_LoS = 1 / (1 + a * exp(-b * (theta_deg - a)))
    we use widely-quoted constants a=4.88, b=0.43.
    """

    uav_height_m: float = 100.0
    cell_radius_m: float = 1000.0
    cell_inner_m: float = 20.0
    freq_hz: float = 2.0e9
    los_a: float = 4.88
    los_b: float = 0.43
    shadow_sigma_db_los: float = 4.0
    shadow_sigma_db_nlos: float = 8.0
    K_los_db: float = 8.0
    nlos_extra_loss_db: float = 20.0          # excess loss for NLoS link
    doppler_max_hz: float = 200.0             # UAV slow motion, small doppler
    noise_dbm: float = -100.0
    tx_power_dbm: float = 30.0
    cnr_log_clip_db: tuple[float, float] = (-30.0, 50.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _slant_distance(sat_h: float, ground_h: float, elev_rad: np.ndarray) -> np.ndarray:
    """Slant range from a high node to a low node given (user-side) elevation.

    Assumes flat Earth approximation, accurate enough for LEO@600km within the
    visible cone we use (elev >= 20 deg).
    For elev = pi/2 -> distance = sat_h - ground_h.
    For elev = 0    -> distance ~ infinity (we clip via elev_min anyway).
    """
    # h_diff > 0 since sat_h >= ground_h
    h_diff = float(sat_h) - float(ground_h)
    return h_diff / np.maximum(np.sin(elev_rad), 1e-6)


def _ug_distance_and_elev(
    cfg: UGConfig,
    n_users: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample horizontal distance r in cell and corresponding elevation angle."""
    u = rng.uniform(0.0, 1.0, size=n_users)
    r_h = cfg.cell_inner_m + (cfg.cell_radius_m - cfg.cell_inner_m) * np.sqrt(u)
    d = np.sqrt(r_h ** 2 + cfg.uav_height_m ** 2)
    elev = np.arctan2(cfg.uav_height_m, np.maximum(r_h, 1e-3))    # radians
    return d, elev


def _los_probability_3gpp(elev_deg: np.ndarray, a: float, b: float) -> np.ndarray:
    """Sigmoid LoS probability vs elevation angle (deg)."""
    z = -b * (np.maximum(elev_deg - a, 0.0))   # makes P_LoS=1 when elev>>a
    return 1.0 / (1.0 + a * np.exp(z))


def _zero_pack(B: int, K: int, N: int) -> torch.Tensor:
    return torch.zeros((B, K, N), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Three link generators
# ---------------------------------------------------------------------------

class SGChannel:
    name = "SG"

    def __init__(self, config: Optional[SGConfig] = None):
        self.cfg = config or SGConfig()

    def sample(self, batch_size: int, K: int, N: int,
               rng: Optional[np.random.Generator] = None) -> ChannelBatch:
        rng = rng or np.random.default_rng()
        cfg = self.cfg

        elev_min_r = np.deg2rad(cfg.elev_min_deg)
        elev_max_r = np.deg2rad(cfg.elev_max_deg)
        elev = rng.uniform(elev_min_r, elev_max_r, size=(batch_size, K))      # (B,K)
        d = _slant_distance(cfg.sat_height_m, 0.0, elev)                      # (B,K)

        pl_db = fspl_db(d, cfg.freq_hz) + cfg.atmos_loss_db
        if cfg.shadow_sigma_db > 0:
            pl_db = pl_db + _shadowing_db(cfg.shadow_sigma_db, (batch_size, K), rng)

        # Elevation-adaptive K (linear interpolation in dB).
        K_db = cfg.K_min_db + (cfg.K_max_db - cfg.K_min_db) * (
            (elev - elev_min_r) / max(elev_max_r - elev_min_r, 1e-6)
        )                                                                     # (B,K)
        K_lin = db_to_linear(K_db)
        h_amp = _rician_amplitude(K_lin[..., None], (batch_size, K, N), rng)  # (B,K,N)

        budget_db = cfg.tx_power_dbm - cfg.noise_dbm
        cnr_db = budget_db - pl_db[..., None] + 10.0 * np.log10(
            np.maximum(h_amp ** 2, 1e-30)
        )
        cnr_db = np.clip(cnr_db, *cfg.cnr_log_clip_db)
        cnr = db_to_linear(cnr_db).astype(np.float32)

        # Doppler ~ cos(elev) * f_d_max  (worst at horizon), random sign.
        doppler_unnorm = (np.cos(elev) * cfg.doppler_max_hz)[..., None].repeat(N, axis=-1)
        sign = rng.choice([-1.0, 1.0], size=(batch_size, K, N)).astype(np.float32)
        doppler_norm = np.clip(sign * doppler_unnorm / cfg.doppler_max_hz, -1.0, 1.0)

        elev_field = elev[..., None].repeat(N, axis=-1).astype(np.float32)

        return ChannelBatch(
            G=torch.from_numpy(cnr),
            link_type=torch.full((batch_size, K, N), LINK_TYPE_TO_ID["SG"], dtype=torch.long),
            elev_angle=torch.from_numpy(elev_field),
            doppler=torch.from_numpy(doppler_norm.astype(np.float32)),
            meta={"channel": "SG"},
        )


class SUChannel:
    name = "SU"

    def __init__(self, config: Optional[SUConfig] = None):
        self.cfg = config or SUConfig()

    def sample(self, batch_size: int, K: int, N: int,
               rng: Optional[np.random.Generator] = None) -> ChannelBatch:
        rng = rng or np.random.default_rng()
        cfg = self.cfg

        elev_min_r = np.deg2rad(cfg.elev_min_deg)
        elev_max_r = np.deg2rad(cfg.elev_max_deg)
        elev = rng.uniform(elev_min_r, elev_max_r, size=(batch_size, K))
        d = _slant_distance(cfg.sat_height_m, cfg.uav_height_m, elev)

        pl_db = fspl_db(d, cfg.freq_hz) + cfg.atmos_loss_db
        if cfg.shadow_sigma_db > 0:
            pl_db = pl_db + _shadowing_db(cfg.shadow_sigma_db, (batch_size, K), rng)

        K_db = cfg.K_min_db + (cfg.K_max_db - cfg.K_min_db) * (
            (elev - elev_min_r) / max(elev_max_r - elev_min_r, 1e-6)
        )
        K_lin = db_to_linear(K_db)
        h_amp = _rician_amplitude(K_lin[..., None], (batch_size, K, N), rng)

        budget_db = cfg.tx_power_dbm - cfg.noise_dbm
        cnr_db = budget_db - pl_db[..., None] + 10.0 * np.log10(
            np.maximum(h_amp ** 2, 1e-30)
        )
        cnr_db = np.clip(cnr_db, *cfg.cnr_log_clip_db)
        cnr = db_to_linear(cnr_db).astype(np.float32)

        doppler_unnorm = (np.cos(elev) * cfg.doppler_max_hz)[..., None].repeat(N, axis=-1)
        sign = rng.choice([-1.0, 1.0], size=(batch_size, K, N)).astype(np.float32)
        doppler_norm = np.clip(sign * doppler_unnorm / cfg.doppler_max_hz, -1.0, 1.0)
        elev_field = elev[..., None].repeat(N, axis=-1).astype(np.float32)

        return ChannelBatch(
            G=torch.from_numpy(cnr),
            link_type=torch.full((batch_size, K, N), LINK_TYPE_TO_ID["SU"], dtype=torch.long),
            elev_angle=torch.from_numpy(elev_field),
            doppler=torch.from_numpy(doppler_norm.astype(np.float32)),
            meta={"channel": "SU"},
        )


class UGChannel:
    name = "UG"

    def __init__(self, config: Optional[UGConfig] = None):
        self.cfg = config or UGConfig()

    def sample(self, batch_size: int, K: int, N: int,
               rng: Optional[np.random.Generator] = None) -> ChannelBatch:
        rng = rng or np.random.default_rng()
        cfg = self.cfg

        # Per (B, K): sample distance + elevation, then LoS / NLoS.
        d_flat, elev_flat = _ug_distance_and_elev(cfg, batch_size * K, rng)
        d = d_flat.reshape(batch_size, K)
        elev = elev_flat.reshape(batch_size, K)
        elev_deg = np.rad2deg(elev)

        p_los = _los_probability_3gpp(elev_deg, cfg.los_a, cfg.los_b)
        is_los = (rng.uniform(size=(batch_size, K)) < p_los)                  # bool

        pl_db = fspl_db(d, cfg.freq_hz)
        pl_db = pl_db + np.where(is_los, 0.0, cfg.nlos_extra_loss_db)
        sigma = np.where(is_los, cfg.shadow_sigma_db_los, cfg.shadow_sigma_db_nlos)
        pl_db = pl_db + _shadowing_db(sigma, (batch_size, K), rng)

        # LoS users -> Rician(K_los_db); NLoS users -> Rayleigh (K=0).
        K_lin_per_user = np.where(is_los, db_to_linear(cfg.K_los_db), 0.0)    # (B,K)
        h_amp = _rician_amplitude(K_lin_per_user[..., None], (batch_size, K, N), rng)

        budget_db = cfg.tx_power_dbm - cfg.noise_dbm
        cnr_db = budget_db - pl_db[..., None] + 10.0 * np.log10(
            np.maximum(h_amp ** 2, 1e-30)
        )
        cnr_db = np.clip(cnr_db, *cfg.cnr_log_clip_db)
        cnr = db_to_linear(cnr_db).astype(np.float32)

        # Doppler small for UAV; randomise within +/- f_d_max.
        doppler_norm = rng.uniform(-1.0, 1.0, size=(batch_size, K, N)).astype(np.float32)
        # Scale to actual fraction of LEO max so its magnitude is realistically tiny:
        doppler_norm = doppler_norm * (cfg.doppler_max_hz / 25_000.0)

        elev_field = elev[..., None].repeat(N, axis=-1).astype(np.float32)

        return ChannelBatch(
            G=torch.from_numpy(cnr),
            link_type=torch.full((batch_size, K, N), LINK_TYPE_TO_ID["UG"], dtype=torch.long),
            elev_angle=torch.from_numpy(elev_field),
            doppler=torch.from_numpy(doppler_norm),
            meta={"channel": "UG", "los_ratio": float(is_los.mean())},
        )


# ---------------------------------------------------------------------------
# Mixed sampler: per-USER link type assignment within a batch
# ---------------------------------------------------------------------------

@dataclass
class NTNMixConfig:
    """How to mix the three link profiles inside one CNR matrix.

    `proportions` is a dict over a subset of {"SG", "SU", "UG"} summing to ~1.0.
    For each (b, k) we draw the link type independently according to these
    probabilities. This lets the network see, in a single sample, ground users
    served by S-G, UAV-relayed users (U-G), and direct UAV users (S-U).
    """

    proportions: dict = field(default_factory=lambda: {"SG": 0.4, "SU": 0.3, "UG": 0.3})
    sg: SGConfig = field(default_factory=SGConfig)
    su: SUConfig = field(default_factory=SUConfig)
    ug: UGConfig = field(default_factory=UGConfig)


class NTNChannelMix:
    """Heterogeneous NTN channel: each user row is independently SG/SU/UG."""

    name = "ntn_mix"

    def __init__(self, config: Optional[NTNMixConfig] = None):
        self.cfg = config or NTNMixConfig()
        self._sg = SGChannel(self.cfg.sg)
        self._su = SUChannel(self.cfg.su)
        self._ug = UGChannel(self.cfg.ug)

        # Normalise proportions and freeze ordering.
        items = [(k, v) for k, v in self.cfg.proportions.items() if v > 0.0]
        s = float(sum(v for _, v in items))
        if s <= 0:
            raise ValueError("NTN proportions must sum to > 0.")
        self._link_names = [k for k, _ in items]
        self._link_probs = np.array([v / s for _, v in items], dtype=np.float64)

    # ------------------------------------------------------------------
    def sample(self, batch_size: int, K: int, N: int,
               rng: Optional[np.random.Generator] = None) -> ChannelBatch:
        rng = rng or np.random.default_rng()

        # Generate one sample per link, full-size, then pick rows by mask.
        full_samples = {}
        for name in self._link_names:
            gen = {"SG": self._sg, "SU": self._su, "UG": self._ug}[name]
            full_samples[name] = gen.sample(batch_size, K, N, rng=rng)

        # Per-row link assignment: shape (B, K), values are indices into _link_names.
        idx = rng.choice(len(self._link_names), size=(batch_size, K), p=self._link_probs)
        # Build per-row index tensor for gather.
        link_idx = torch.from_numpy(idx).long()                    # (B, K)

        # We assemble outputs by pulling rows from each link's tensor.
        G = torch.zeros((batch_size, K, N), dtype=torch.float32)
        link_type = torch.zeros((batch_size, K, N), dtype=torch.long)
        elev_angle = torch.zeros((batch_size, K, N), dtype=torch.float32)
        doppler = torch.zeros((batch_size, K, N), dtype=torch.float32)

        for li, name in enumerate(self._link_names):
            mask = (link_idx == li)                                # (B, K) bool
            if not mask.any():
                continue
            mask_full = mask[..., None].expand(-1, -1, N)          # (B, K, N)
            src = full_samples[name]
            G = torch.where(mask_full, src.G, G)
            link_type = torch.where(mask_full, src.link_type, link_type)
            elev_angle = torch.where(mask_full, src.elev_angle, elev_angle)
            doppler = torch.where(mask_full, src.doppler, doppler)

        return ChannelBatch(
            G=G,
            link_type=link_type,
            elev_angle=elev_angle,
            doppler=doppler,
            meta={
                "channel": "ntn_mix",
                "proportions": dict(zip(self._link_names, self._link_probs.tolist())),
            },
        )
