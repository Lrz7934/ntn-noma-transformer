"""Reproducibility helper: set seeds across random / numpy / torch / mps."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, *, deterministic: bool = False) -> None:
    """Seed all common RNGs.

    Args:
        seed: integer seed.
        deterministic: if True, also enforce deterministic cuDNN/MPS ops
            (slower, but bit-exact across runs). Default False.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        # torch.mps.manual_seed exists in torch >= 2.0
        try:
            torch.mps.manual_seed(seed)
        except AttributeError:  # older torch fallback
            pass
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(prefer: str = "mps") -> torch.device:
    """Pick the best available device.

    Order: requested -> cuda -> mps -> cpu.
    """
    prefer = prefer.lower()
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
