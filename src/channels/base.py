"""Channel model interfaces and shared data contracts.

All channel generators in this project return a `ChannelSample` containing the
CNR matrix `G` of shape ``(K, N)`` (K users, N subcarriers) along with optional
side-information that can be consumed by the NTN-aware token (link type,
elevation angle, Doppler).

For batched generation we provide a `ChannelBatch` (tensors of leading dim B).

Notation (consistent across the repo)
-------------------------------------
- ``K``: number of users (rows of G)
- ``N``: number of subcarriers (columns of G)
- ``G[k, n]``: channel-gain-to-noise ratio (CNR) for user k on subcarrier n.
  Following the base paper, "CNR" means |h|^2 / N0 (linear scale).

The channel-assignment task assumes each subcarrier is shared by exactly two
users (so ideally ``K = 2N``), but we keep `K` and `N` decoupled here so that
Direction 2 (variable-size) can also reuse these channel models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
import torch


# Link type ids (kept stable across the project; do NOT change ordering).
LINK_TYPES = ("RICIAN", "SG", "SU", "UG")
LINK_TYPE_TO_ID = {name: i for i, name in enumerate(LINK_TYPES)}


@dataclass
class ChannelBatch:
    """A batch of CNR matrices with optional NTN side-information.

    Tensor shapes (B = batch size, K = users, N = subcarriers):
        G          : (B, K, N)  float32, CNR in linear scale.
        link_type  : (B, K, N)  long,    id from LINK_TYPE_TO_ID.
        elev_angle : (B, K, N)  float32, in radians, 0 if N/A.
        doppler    : (B, K, N)  float32, normalised to [-1, 1] (e.g. by f_d_max).
        meta       : free-form dict for debugging / plotting (cell radius, etc.)

    The non-G fields are always returned (zero-filled when not applicable),
    so that the model code can be agnostic of whether NTN side-info is used —
    the token concat layer simply ignores zero columns when the flag is off.
    """

    G: torch.Tensor
    link_type: torch.Tensor
    elev_angle: torch.Tensor
    doppler: torch.Tensor
    meta: Optional[dict] = None

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.G.shape)  # type: ignore[return-value]

    def to(self, device: torch.device | str) -> "ChannelBatch":
        return ChannelBatch(
            G=self.G.to(device),
            link_type=self.link_type.to(device),
            elev_angle=self.elev_angle.to(device),
            doppler=self.doppler.to(device),
            meta=self.meta,
        )


class ChannelGenerator(Protocol):
    """Anything that can sample a batch of CNR matrices."""

    def sample(
        self,
        batch_size: int,
        K: int,
        N: int,
        rng: Optional[np.random.Generator] = None,
    ) -> ChannelBatch:
        """Return a ChannelBatch with `G` of shape (B, K, N)."""
        ...


# ---------------------------------------------------------------------------
# Numerical helpers shared by Rician and NTN models
# ---------------------------------------------------------------------------

def _rician_amplitude(
    K_factor: np.ndarray | float,
    size: tuple[int, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample |h| from a Rician distribution with unit mean power.

    Mean power E[|h|^2] = 1 by construction:
        h = sqrt(K/(K+1)) * e^{j*phi_LoS}  +  sqrt(1/(K+1)) * CN(0,1)
    so |h|^2 has mean (K + 1)/(K + 1) = 1.

    K_factor can be a scalar or a numpy array broadcastable to `size`.
    Returns |h| (real, >= 0) of shape `size`.
    """
    K_arr = np.asarray(K_factor, dtype=np.float64)
    los_power = K_arr / (K_arr + 1.0)
    nlos_power = 1.0 / (K_arr + 1.0)

    # LoS component: deterministic magnitude sqrt(los_power), random phase.
    los_phase = rng.uniform(-np.pi, np.pi, size=size)
    los_re = np.sqrt(los_power) * np.cos(los_phase)
    los_im = np.sqrt(los_power) * np.sin(los_phase)

    # NLoS component: complex Gaussian with variance nlos_power.
    sigma = np.sqrt(nlos_power / 2.0)
    nlos_re = rng.normal(0.0, 1.0, size=size) * sigma
    nlos_im = rng.normal(0.0, 1.0, size=size) * sigma

    re = los_re + nlos_re
    im = los_im + nlos_im
    return np.sqrt(re * re + im * im)


def _shadowing_db(sigma_db: float | np.ndarray, size, rng: np.random.Generator) -> np.ndarray:
    """Lognormal shadowing in dB (zero mean)."""
    sigma_arr = np.asarray(sigma_db, dtype=np.float64)
    return rng.normal(0.0, 1.0, size=size) * sigma_arr


def db_to_linear(x_db: np.ndarray | float) -> np.ndarray | float:
    return 10.0 ** (np.asarray(x_db) / 10.0)


def linear_to_db(x: np.ndarray | float) -> np.ndarray | float:
    return 10.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-30))


def fspl_db(distance_m: np.ndarray | float, freq_hz: float) -> np.ndarray | float:
    """Free-space path loss in dB.

    FSPL_dB = 20*log10(d) + 20*log10(f) + 20*log10(4*pi/c)
    """
    c = 299_792_458.0
    d = np.maximum(np.asarray(distance_m, dtype=np.float64), 1.0)  # avoid log(0)
    return 20.0 * np.log10(d) + 20.0 * np.log10(freq_hz) + 20.0 * np.log10(4.0 * np.pi / c)
