"""Evaluation toolbox shared by all methods (baselines and Transformer).

Every method, regardless of whether it is a heuristic or a neural model, is
funnelled through `evaluate_method` which returns a uniform `EvalResult`.
This guarantees that the numbers in the README / paper tables are always
produced by the *same* metric implementation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import numpy as np
import torch

from src.channels import ChannelGenerator
from src.utils.metrics import (
    NomaConfig,
    assignment_sum_rate,
    feasibility_violation,
)


# A "method" is any callable that takes a CNR matrix G (K, N) and returns
# a pair list of shape (N, 2). Models are wrapped to expose the same API.
PairingMethod = Callable[[np.ndarray], np.ndarray]


@dataclass
class EvalResult:
    method: str
    n_samples: int
    sum_rate_mean: float
    sum_rate_std: float
    feasibility_rate: float        # fraction of samples with no violation
    sic_fail_rate: float           # mean (#sic_fail / N) per sample
    duplicate_rate: float          # mean duplicate-user count per sample
    inference_ms_per_sample: float
    rel_to_local_search: float = float("nan")  # filled in afterwards

    def to_row(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
def evaluate_method(
    method: PairingMethod,
    method_name: str,
    channel: ChannelGenerator,
    K: int,
    N: int,
    n_samples: int,
    noma_cfg: Optional[NomaConfig] = None,
    seed: int = 0,
    *,
    G_dataset: Optional[np.ndarray] = None,    # (n, K, N) pre-built test set
) -> EvalResult:
    """Evaluate a pairing method on a fixed test distribution.

    If `G_dataset` is provided, the method is evaluated on those exact CNR
    matrices (essential for fair cross-method comparison). Otherwise CNRs are
    sampled fresh from `channel`.
    """
    cfg = noma_cfg or NomaConfig()
    rng = np.random.default_rng(seed)

    rates: list[float] = []
    sic_rates: list[float] = []
    dup_counts: list[int] = []
    feasible_count = 0
    n_iter = n_samples if G_dataset is None else G_dataset.shape[0]
    times: list[float] = []

    for i in range(n_iter):
        if G_dataset is not None:
            G_np = G_dataset[i]
        else:
            batch = channel.sample(1, K, N, rng=rng)
            G_np = batch.G[0].numpy().astype(np.float64)

        t0 = time.perf_counter()
        pairs = method(G_np)
        times.append((time.perf_counter() - t0) * 1000.0)

        rate, info = assignment_sum_rate(G_np, pairs, cfg)
        fv = feasibility_violation(pairs, K)

        rates.append(rate)
        sic_rates.append(info["sic_fail"] / max(N, 1))
        dup_counts.append(fv["duplicate_users"])
        if fv["duplicate_users"] == 0 and fv["missing_users"] == 0 and info["empty_channels"] == 0:
            feasible_count += 1

    return EvalResult(
        method=method_name,
        n_samples=n_iter,
        sum_rate_mean=float(np.mean(rates)),
        sum_rate_std=float(np.std(rates)),
        feasibility_rate=feasible_count / max(n_iter, 1),
        sic_fail_rate=float(np.mean(sic_rates)),
        duplicate_rate=float(np.mean(dup_counts)),
        inference_ms_per_sample=float(np.mean(times)),
    )


def fill_relative_to_local_search(results: list[EvalResult]) -> list[EvalResult]:
    """Mutate each result's `rel_to_local_search` based on the LS row."""
    ls = next((r for r in results if r.method.lower().startswith("local")), None)
    if ls is None or ls.sum_rate_mean <= 0:
        return results
    for r in results:
        r.rel_to_local_search = r.sum_rate_mean / ls.sum_rate_mean
    return results


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def format_table(results: list[EvalResult]) -> str:
    """Return a markdown-flavoured table summarising all methods."""
    header = (
        "| method | sum_rate (mean ± std) | rel. LS | feasibility | SIC fail | dup users | ms/sample |\n"
        "|---|---|---|---|---|---|---|"
    )
    rows = [header]
    for r in results:
        rel = "—" if not np.isfinite(r.rel_to_local_search) else f"{r.rel_to_local_search * 100:5.1f}%"
        rows.append(
            f"| {r.method} "
            f"| {r.sum_rate_mean:.3f} ± {r.sum_rate_std:.3f} "
            f"| {rel} "
            f"| {r.feasibility_rate * 100:5.1f}% "
            f"| {r.sic_fail_rate:.3f} "
            f"| {r.duplicate_rate:.3f} "
            f"| {r.inference_ms_per_sample:.3f} |"
        )
    return "\n".join(rows)
