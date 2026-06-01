"""Baselines for NOMA user pairing."""
from .local_search import (
    LocalSearchConfig,
    channel_gap_pairing,
    local_search_from_warmstart,
    local_search_pairing,
    random_pairing,
)

__all__ = [
    "LocalSearchConfig",
    "channel_gap_pairing",
    "local_search_from_warmstart",
    "local_search_pairing",
    "random_pairing",
]
