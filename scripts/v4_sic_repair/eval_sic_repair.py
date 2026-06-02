"""Evaluate SIC-aware light repair as a post-processing layer.

Compares (on the same demo test set used by README §7.2 and overnight Step 1):

  * Local-Search                            (strong baseline)
  * Transformer (NTN)                       (raw model, SIC ~0.135)
  * Transformer + SIC repair (allow drop)   (only fix dangerous pairs, drop ok)
  * Transformer + SIC repair (no drop)      (fix + keep sum-rate non-decreasing)
  * Transformer + LS (1 sweep)              (reference: full LS warm-start)

Writes:
  outputs/sic_repair/eval.csv
  outputs/sic_repair/eval.md
  outputs/sic_repair/fig_sic_repair.png
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines import (
    local_search_from_warmstart,
    local_search_pairing,
)
from src.channels import NTNChannelMix, RicianChannel, SGChannel, SUChannel, UGChannel
from src.data import GenConfig, NomaDataset, NomaSampleGenerator
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one, sic_aware_repair
from src.utils.metrics import NomaConfig, assignment_sum_rate
from src.utils.seed import get_device, set_seed

CHANNEL_REGISTRY = {
    "rician": RicianChannel, "sg": SGChannel, "su": SUChannel,
    "ug": UGChannel, "ntn_mix": NTNChannelMix,
}

CONFIG_PATH = ROOT / "configs/demo.yaml"
CKPT_PATH = ROOT / "outputs/checkpoints/demo/last.pt"
OUT_DIR = ROOT / "outputs/sic_repair"
CSV_PATH = OUT_DIR / "eval.csv"
MD_PATH = OUT_DIR / "eval.md"
FIG_PATH = OUT_DIR / "fig_sic_repair.png"


def _log(msg: str) -> None:
    print(f"[sic-repair {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _evaluate(
    method_name: str,
    pair_fn,          # G_np, idx -> (pairs, time_ms)
    test_G: np.ndarray,
    cfg: NomaConfig,
    N: int,
) -> dict:
    rates = []
    sic_fails = []
    times = []
    for i, G_np in enumerate(test_G):
        pairs, ms = pair_fn(G_np, i)
        r, info = assignment_sum_rate(G_np, pairs, cfg)
        rates.append(r)
        sic_fails.append(info["sic_fail"] / max(N, 1))
        times.append(ms)
    return {
        "method": method_name,
        "n_samples": len(test_G),
        "sum_rate_mean": float(np.mean(rates)),
        "sum_rate_std": float(np.std(rates)),
        "sic_fail_rate": float(np.mean(sic_fails)),
        "sic_fail_std": float(np.std(sic_fails)),
        "ms_per_sample": float(np.mean(times)),
        "ms_std": float(np.std(times)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["data"]["seed"])
    device = get_device(cfg["train"]["device"])

    sc = cfg["scenario"]
    dc = cfg["data"]
    K, N = int(sc["K"]), int(sc["N"])
    n_test = int(dc["n_test"])
    channel = CHANNEL_REGISTRY[sc["channel"].lower()]()
    gen = NomaSampleGenerator(
        channel,
        GenConfig(K=K, N=N, label_max_passes=int(dc["label_max_passes"])),
    )
    noma_cfg = NomaConfig()

    _log("rebuilding the same demo test set ...")
    _ = NomaDataset(gen, n_samples=int(dc["n_train"]), seed=int(dc["seed"]))
    _ = NomaDataset(gen, n_samples=int(dc["n_val"]), seed=int(dc["seed"]) + 1)
    test = NomaDataset(gen, n_samples=n_test, seed=int(dc["seed"]) + 2)
    test_G = np.stack([it.features["G"].numpy().astype(np.float64) for it in test._items])
    test_link = np.stack([it.features["link_type"].numpy() for it in test._items])
    test_elev = np.stack([it.features["elev_angle"].numpy() for it in test._items])
    test_dop = np.stack([it.features["doppler"].numpy() for it in test._items])
    _log(f"test set ready: {len(test_G)} samples")

    _log("loading Transformer checkpoint ...")
    state = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model_cfg = TransformerFixedConfig(**state["model_cfg"])
    model = TransformerFixed(model_cfg).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    # Pre-compute model probabilities for each test sample (deterministic).
    _log("running model forward on test set ...")
    model_P = np.zeros_like(test_G, dtype=np.float64)
    model_ms = np.zeros(n_test, dtype=np.float64)
    with torch.no_grad():
        for i in range(n_test):
            G_t = torch.from_numpy(test_G[i][None].astype(np.float32)).to(device)
            link_t = torch.from_numpy(test_link[i][None]).to(device)
            elev_t = torch.from_numpy(test_elev[i][None]).to(device)
            dop_t = torch.from_numpy(test_dop[i][None]).to(device)
            t0 = time.perf_counter()
            P = torch.sigmoid(model(G_t, link_t, elev_t, dop_t))[0].cpu().numpy()
            model_ms[i] = (time.perf_counter() - t0) * 1000.0
            model_P[i] = P

    # Pre-compute model greedy pairs (shared by Transformer / +repair / +LS).
    _log("greedy projecting model probs to pairs ...")
    model_pairs = []
    proj_ms = np.zeros(n_test, dtype=np.float64)
    for i in range(n_test):
        t0 = time.perf_counter()
        p = greedy_project_one(model_P[i], test_G[i])
        proj_ms[i] = (time.perf_counter() - t0) * 1000.0
        model_pairs.append(p)

    # --------------------------- evaluate methods --------------------------
    results = []

    # 1) Local-Search (strong baseline)
    _log("eval: Local-Search ...")
    def _ls_fn(G_np, _i):
        t0 = time.perf_counter()
        p, _ = local_search_pairing(G_np, noma_cfg)
        return p, (time.perf_counter() - t0) * 1000.0
    results.append(_evaluate("Local-Search", _ls_fn, test_G, noma_cfg, N))

    # 2) Transformer (raw)
    _log("eval: Transformer (NTN) ...")
    def _trans_fn(G_np, i):
        return model_pairs[i], model_ms[i] + proj_ms[i]
    results.append(_evaluate("Transformer (NTN)", _trans_fn, test_G, noma_cfg, N))

    # 3) Transformer + SIC repair (allow_rate_drop=True): aggressive fix
    _log("eval: Transformer + SIC repair (allow drop) ...")
    def _repair_drop_fn(G_np, i):
        t0 = time.perf_counter()
        p, _ = sic_aware_repair(
            G_np, model_pairs[i], noma_cfg, max_passes=2, allow_rate_drop=True,
        )
        return p, model_ms[i] + proj_ms[i] + (time.perf_counter() - t0) * 1000.0
    results.append(_evaluate(
        "Transformer + SIC repair (drop ok)", _repair_drop_fn, test_G, noma_cfg, N,
    ))

    # 4) Transformer + SIC repair (allow_rate_drop=False): conservative
    _log("eval: Transformer + SIC repair (no drop) ...")
    def _repair_nodrop_fn(G_np, i):
        t0 = time.perf_counter()
        p, _ = sic_aware_repair(
            G_np, model_pairs[i], noma_cfg, max_passes=2, allow_rate_drop=False,
        )
        return p, model_ms[i] + proj_ms[i] + (time.perf_counter() - t0) * 1000.0
    results.append(_evaluate(
        "Transformer + SIC repair (no drop)", _repair_nodrop_fn, test_G, noma_cfg, N,
    ))

    # 5) Transformer + LS (1 sweep) — reference
    _log("eval: Transformer + LS (1 sweep) ...")
    def _ls1_fn(G_np, i):
        t0 = time.perf_counter()
        p, _ = local_search_from_warmstart(G_np, model_pairs[i], noma_cfg, max_passes=1)
        return p, model_ms[i] + proj_ms[i] + (time.perf_counter() - t0) * 1000.0
    results.append(_evaluate(
        "Transformer + LS (1 sweep)", _ls1_fn, test_G, noma_cfg, N,
    ))

    # --------------------------- save ---------------------------
    fieldnames = list(results[0].keys())
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    # Pretty print to log + markdown table.
    targets = {"sum_rate": (4.65, 4.80), "sic_fail": 0.01, "latency": (4.8, 5.5)}
    lines = []
    lines.append("# SIC-aware repair evaluation\n\n")
    lines.append(
        f"Test set: {n_test} samples, K={K}, N={N}, channel={sc['channel']}.\n"
        f"Targets (from project rules): sum-rate {targets['sum_rate']}, "
        f"SIC fail ≤ {targets['sic_fail']}, latency {targets['latency']} ms/sample.\n\n"
    )
    lines.append("| method | sum-rate | SIC fail | ms/sample | meets sum-rate | meets SIC | meets latency |\n")
    lines.append("|---|---:|---:|---:|:---:|:---:|:---:|\n")
    for r in results:
        sr = r["sum_rate_mean"]
        sic = r["sic_fail_rate"]
        ms = r["ms_per_sample"]
        ok_sr = "✓" if targets["sum_rate"][0] <= sr <= targets["sum_rate"][1] else "✗"
        ok_sic = "✓" if sic <= targets["sic_fail"] else "✗"
        ok_ms = "✓" if targets["latency"][0] <= ms <= targets["latency"][1] else "✗"
        lines.append(
            f"| {r['method']} | {sr:.3f} | {sic:.3f} | {ms:.2f} | "
            f"{ok_sr} | {ok_sic} | {ok_ms} |\n"
        )
    MD_PATH.write_text("".join(lines))

    for r in results:
        _log(
            f"  {r['method']:42s} sr={r['sum_rate_mean']:.3f}  "
            f"sic={r['sic_fail_rate']:.4f}  ms={r['ms_per_sample']:.2f}"
        )

    # --------------------------- bar chart ---------------------------
    names = [r["method"].replace(" + ", "\n+ ").replace(" (", "\n(") for r in results]
    sums = [r["sum_rate_mean"] for r in results]
    sics = [r["sic_fail_rate"] for r in results]
    lats = [r["ms_per_sample"] for r in results]

    colors = ["#2E7D32", "#C62828", "#EF6C00", "#F9A825", "#1565C0"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    bars = ax.bar(range(len(names)), sics, color=colors)
    ax.axhline(targets["sic_fail"], color="red", linestyle="--", linewidth=1.0,
               label=f"target ≤ {targets['sic_fail']}")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, ha="center")
    ax.set_ylabel("SIC failure rate (lower=better)")
    ax.set_title("SIC failure rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    for b, v in zip(bars, sics):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    bars = ax.bar(range(len(names)), sums, color=colors)
    ax.axhspan(targets["sum_rate"][0], targets["sum_rate"][1],
               color="green", alpha=0.15, label="target window")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, ha="center")
    ax.set_ylabel("sum-rate")
    ax.set_title("Sum-rate")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    for b, v in zip(bars, sums):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)

    ax = axes[2]
    bars = ax.bar(range(len(names)), lats, color=colors)
    ax.axhspan(targets["latency"][0], targets["latency"][1],
               color="green", alpha=0.15, label="target window")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8, ha="center")
    ax.set_ylabel("ms / sample")
    ax.set_title("Inference latency")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    for b, v in zip(bars, lats):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8)

    fig.suptitle("SIC-aware repair vs baselines (project goal: SIC≤0.01, sum-rate 4.65-4.80, latency 4.8-5.5 ms)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_PATH, dpi=150)

    _log(f"saved CSV -> {CSV_PATH}")
    _log(f"saved MD  -> {MD_PATH}")
    _log(f"saved fig -> {FIG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
