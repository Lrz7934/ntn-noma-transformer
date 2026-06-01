"""From channel models to training samples.

A *training sample* is a triple ``(features, target, info)`` where:

- ``features``: a dict of tensors directly consumable by the Transformer,
    * ``G``         : (K, N) float32 — raw CNR matrix
    * ``link_type`` : (K, N) long    — link type id (for NTN-aware token)
    * ``elev_angle``: (K, N) float32 — radians (zero for non-NTN)
    * ``doppler``   : (K, N) float32 — normalised
- ``target``: an (K, N) float32 binary matrix S (the channel-selection matrix
    of the base paper). ``S[k, n] = 1`` iff user k is one of the two users
    chosen for subcarrier n. Each row sums to 1; each column sums to 2.
- ``info``: dict with sum-rate of the label, channel meta, etc.

Labels are produced by **`local_search_pairing`** (Direction-1 setting).
For Direction 2 (variable-size) we will reuse the same pipeline with masks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.baselines import local_search_pairing, LocalSearchConfig
from src.channels import ChannelBatch, ChannelGenerator
from src.utils.metrics import NomaConfig


# ---------------------------------------------------------------------------
# Pair list -> binary S matrix
# ---------------------------------------------------------------------------

def pairs_to_S(pairs: np.ndarray, K: int, N: int) -> np.ndarray:
    """Turn ``pairs[n]=(i,j)`` into the (K, N) binary selection matrix S.

    Constraints (when fully covered):
        sum_n S[k, n] = 1 for every user k (each user picks exactly one subcarrier),
        sum_k S[k, n] = 2 for every subcarrier n (two users per subcarrier).
    """
    S = np.zeros((K, N), dtype=np.float32)
    for n in range(N):
        i, j = pairs[n]
        if i >= 0:
            S[i, n] = 1.0
        if j >= 0:
            S[j, n] = 1.0
    return S


def S_to_pairs(S: np.ndarray) -> np.ndarray:
    """Inverse of pairs_to_S, with arbitrary user ordering inside a pair."""
    K, N = S.shape
    pairs = np.full((N, 2), -1, dtype=np.int64)
    for n in range(N):
        users = np.where(S[:, n] > 0.5)[0]
        if users.size >= 1:
            pairs[n, 0] = int(users[0])
        if users.size >= 2:
            pairs[n, 1] = int(users[1])
    return pairs


# ---------------------------------------------------------------------------
# Sample dataclass
# ---------------------------------------------------------------------------

@dataclass
class NomaSample:
    """A single labelled training sample (CPU tensors, ready for collation)."""

    features: dict[str, torch.Tensor]   # G, link_type, elev_angle, doppler
    target: torch.Tensor                # (K, N) float32 binary
    info: dict


# ---------------------------------------------------------------------------
# Generator: channel + label -> samples
# ---------------------------------------------------------------------------

@dataclass
class GenConfig:
    K: int = 12
    N: int = 6
    label: str = "local_search"   # currently only "local_search" supported
    label_max_passes: int = 4     # passes for LS
    cache_seed_offset: int = 0    # for reproducibility when used in DataLoader


class NomaSampleGenerator:
    """Drive a `ChannelGenerator` to produce NOMA training samples."""

    def __init__(
        self,
        channel: ChannelGenerator,
        cfg: Optional[GenConfig] = None,
        noma_cfg: Optional[NomaConfig] = None,
    ):
        self.channel = channel
        self.cfg = cfg or GenConfig()
        self.noma = noma_cfg or NomaConfig()

    # ------------------------------------------------------------------
    def _build_features(self, batch: ChannelBatch, idx: int) -> dict[str, torch.Tensor]:
        return {
            "G": batch.G[idx].clone(),                       # (K, N)
            "link_type": batch.link_type[idx].clone(),
            "elev_angle": batch.elev_angle[idx].clone(),
            "doppler": batch.doppler[idx].clone(),
        }

    def _label_one(self, G_np: np.ndarray) -> tuple[np.ndarray, float]:
        ls_cfg = LocalSearchConfig(max_passes=self.cfg.label_max_passes)
        pairs, rate = local_search_pairing(G_np, self.noma, ls_cfg)
        return pairs, rate

    # ------------------------------------------------------------------
    def sample_one(self, rng: np.random.Generator) -> NomaSample:
        K, N = self.cfg.K, self.cfg.N
        batch = self.channel.sample(1, K, N, rng=rng)
        feats = self._build_features(batch, 0)
        G_np = feats["G"].numpy().astype(np.float64)
        pairs, label_rate = self._label_one(G_np)
        S = pairs_to_S(pairs, K, N)
        return NomaSample(
            features=feats,
            target=torch.from_numpy(S),
            info={
                "label_rate": label_rate,
                "channel_meta": batch.meta,
            },
        )

    def iter_samples(
        self,
        n: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Iterable[NomaSample]:
        rng = rng or np.random.default_rng(self.cfg.cache_seed_offset)
        for _ in range(n):
            yield self.sample_one(rng)


# ---------------------------------------------------------------------------
# In-memory torch Dataset (cached)
# ---------------------------------------------------------------------------

class NomaDataset(Dataset):
    """Materialise N samples in CPU memory. Tiny K/N keeps this practical.

    For K=12, N=6, 50k samples uses < 200 MB; well within 36 GB unified memory.
    """

    def __init__(
        self,
        generator: NomaSampleGenerator,
        n_samples: int,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        self._items: list[NomaSample] = list(generator.iter_samples(n_samples, rng))
        self.K = generator.cfg.K
        self.N = generator.cfg.N

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> NomaSample:
        return self._items[idx]


def collate_samples(items: list[NomaSample]) -> dict[str, torch.Tensor]:
    """Stack a list of NomaSample into batched tensors for DataLoader."""
    keys = items[0].features.keys()
    feats = {k: torch.stack([it.features[k] for it in items], dim=0) for k in keys}
    target = torch.stack([it.target for it in items], dim=0)
    label_rate = torch.tensor([it.info["label_rate"] for it in items], dtype=torch.float32)
    return {**feats, "target": target, "label_rate": label_rate}
