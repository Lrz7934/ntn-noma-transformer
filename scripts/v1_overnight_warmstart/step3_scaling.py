"""Overnight Step 3: K-scaling experiment (K=8/12/16).

Trains a separate model per K with a SMALLER budget (5000 train samples,
30 epochs) since we only need relative trends. For each K we evaluate the
trained model + LS + Channel-Gap on a 500-sample test set, recording sum-rate
and per-sample latency. Then we plot K vs sum-rate (lines) and K vs latency
(lines, log scale) to show the "scissor" gap.

Writes:
  outputs/overnight/checkpoints/k{8,12,16}/last.pt
  outputs/overnight/logs/step3_scaling.csv / .md
  outputs/overnight/figures/fig_scaling_sumrate.png
  outputs/overnight/figures/fig_scaling_latency.png
"""
from __future__ import annotations

import csv
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.baselines import (
    channel_gap_pairing, local_search_pairing, random_pairing,
)
from src.channels import NTNChannelMix
from src.data import GenConfig, NomaDataset, NomaSampleGenerator, collate_samples
from src.losses import LossConfig, pairing_loss
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one
from src.utils.eval_tools import (
    EvalResult, evaluate_method, fill_relative_to_local_search, format_table,
)
from src.utils.metrics import NomaConfig, assignment_sum_rate
from src.utils.seed import get_device, set_seed

OUT_DIR = Path("outputs/overnight")
LOG_CSV = OUT_DIR / "logs" / "step3_scaling.csv"
LOG_MD = OUT_DIR / "logs" / "step3_scaling.md"
FIG_SUM = OUT_DIR / "figures" / "fig_scaling_sumrate.png"
FIG_LAT = OUT_DIR / "figures" / "fig_scaling_latency.png"

SCALES = [(8, 4), (12, 6), (16, 8)]
N_TRAIN = 20000
N_VAL = 2000
N_TEST = 2000
EPOCHS = 50
BATCH = 64
LR = 1e-4
SEED = 42


def _log(msg: str) -> None:
    line = f"[step3 {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "logs" / "run.log", "a") as f:
        f.write(line + "\n")


def _train_one(K: int, N: int, device):
    set_seed(SEED)
    channel = NTNChannelMix()
    gen = NomaSampleGenerator(channel, GenConfig(K=K, N=N, label_max_passes=4))

    _log(f"  [K={K}] generating data ({N_TRAIN}/{N_VAL}/{N_TEST}) ...")
    t0 = time.time()
    train = NomaDataset(gen, n_samples=N_TRAIN, seed=SEED)
    val = NomaDataset(gen, n_samples=N_VAL, seed=SEED + 1)
    test = NomaDataset(gen, n_samples=N_TEST, seed=SEED + 2)
    _log(f"  [K={K}] data done in {time.time()-t0:.1f}s")

    loader = DataLoader(train, batch_size=BATCH, shuffle=True, collate_fn=collate_samples)
    model_cfg = TransformerFixedConfig(K=K, N=N, use_ntn_token=True)
    model = TransformerFixed(model_cfg).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    loss_cfg = LossConfig()
    noma_cfg = NomaConfig()

    _log(f"  [K={K}] training {EPOCHS} epochs ...")
    t_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in loader:
            G = batch["G"].to(device)
            link = batch["link_type"].to(device)
            elev = batch["elev_angle"].to(device)
            dop = batch["doppler"].to(device)
            target = batch["target"].to(device)
            logits = model(G, link, elev, dop)
            out = pairing_loss(logits, target, loss_cfg)
            optim.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        if epoch % 10 == 0 or epoch == EPOCHS:
            _log(f"    [K={K}] epoch {epoch}/{EPOCHS}  "
                 f"elapsed={time.time()-t_start:.0f}s")

    # save
    ckpt = OUT_DIR / "checkpoints" / f"k{K}" / "last.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "model_cfg": model_cfg.__dict__,
    }, ckpt)

    # ---------------------------------------------- evaluate
    test_G = np.stack([it.features["G"].numpy().astype(np.float64) for it in test._items])
    test_link = np.stack([it.features["link_type"].numpy() for it in test._items])
    test_elev = np.stack([it.features["elev_angle"].numpy() for it in test._items])
    test_dop = np.stack([it.features["doppler"].numpy() for it in test._items])
    g_id_to_idx = {id(test_G[i]): i for i in range(len(test_G))}

    def _model_pairs(G_np):
        idx = g_id_to_idx.get(id(G_np))
        if idx is None:
            for i in range(len(test_G)):
                if np.array_equal(test_G[i], G_np):
                    idx = i
                    break
        G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
        link = torch.from_numpy(test_link[idx][None]).to(device)
        elev = torch.from_numpy(test_elev[idx][None]).to(device)
        dop = torch.from_numpy(test_dop[idx][None]).to(device)
        with torch.no_grad():
            P = torch.sigmoid(model(G_t, link, elev, dop))[0].cpu().numpy()
        return greedy_project_one(P, G_np)

    methods = [
        ("Random", lambda G: random_pairing(G, noma_cfg, rng=np.random.default_rng(0))[0]),
        ("Channel-Gap", lambda G: channel_gap_pairing(G, noma_cfg)[0]),
        ("Local-Search", lambda G: local_search_pairing(G, noma_cfg)[0]),
        ("Transformer", _model_pairs),
    ]
    results: list[EvalResult] = []
    for name, fn in methods:
        _log(f"  [K={K}] eval {name} ...")
        r = evaluate_method(
            method=fn, method_name=name, channel=channel,
            K=K, N=N, n_samples=N_TEST, noma_cfg=noma_cfg,
            seed=SEED + 100, G_dataset=test_G,
        )
        _log(f"    [K={K}] {name}: sum_rate={r.sum_rate_mean:.3f}  "
             f"ms/sample={r.inference_ms_per_sample:.3f}")
        results.append(r)
    fill_relative_to_local_search(results)
    return results


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)

    try:
        device = get_device("mps")
        _log(f"device = {device}")

        all_rows = []
        per_K: dict[int, list[EvalResult]] = {}
        for K, N in SCALES:
            _log(f"=== scale K={K}, N={N} ===")
            t0 = time.time()
            try:
                results = _train_one(K, N, device)
                per_K[K] = results
                for r in results:
                    row = r.to_row()
                    row["K"] = K
                    row["N"] = N
                    all_rows.append(row)
                _log(f"  K={K} finished in {time.time()-t0:.0f}s")
            except Exception:
                _log(f"  K={K} FAILED:\n" + traceback.format_exc())
                continue

        if not all_rows:
            _log("no scale succeeded; aborting plots")
            return 1

        # save CSV / MD
        with open(LOG_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            for row in all_rows:
                w.writerow(row)
        md_lines = ["# Step 3: K-scaling experiment", ""]
        for K, results in per_K.items():
            md_lines.append(f"## K={K}, N={K // 2}")
            md_lines.append(format_table(results))
            md_lines.append("")
        LOG_MD.write_text("\n".join(md_lines) + "\n")
        _log(f"saved -> {LOG_CSV.name} / {LOG_MD.name}")

        # plots
        Ks = sorted(per_K.keys())
        method_names = ["Channel-Gap", "Local-Search", "Transformer"]
        colors = {"Channel-Gap": "#888", "Local-Search": "#2E7D32",
                  "Transformer": "#C62828"}

        # sum-rate vs K
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m in method_names:
            xs, ys, errs = [], [], []
            for K in Ks:
                for r in per_K[K]:
                    if r.method == m:
                        xs.append(K)
                        ys.append(r.sum_rate_mean)
                        errs.append(r.sum_rate_std)
            ax.errorbar(xs, ys, yerr=errs, marker="o", label=m,
                        color=colors[m], capsize=4)
        ax.set_xlabel("K (number of users, with N = K/2)")
        ax.set_ylabel("sum-rate (mean ± std)")
        ax.set_title("Sum-rate vs problem scale")
        ax.set_xticks(Ks)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_SUM, dpi=140)

        # latency vs K
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m in method_names:
            xs, ys = [], []
            for K in Ks:
                for r in per_K[K]:
                    if r.method == m:
                        xs.append(K)
                        ys.append(r.inference_ms_per_sample)
            ax.plot(xs, ys, marker="o", label=m, color=colors[m])
        ax.set_xlabel("K (number of users, with N = K/2)")
        ax.set_ylabel("inference latency (ms / sample, log)")
        ax.set_yscale("log")
        ax.set_title("Latency scaling — the scissor gap")
        ax.set_xticks(Ks)
        ax.legend()
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(FIG_LAT, dpi=140)
        _log(f"saved figures -> {FIG_SUM.name} / {FIG_LAT.name}")
        return 0
    except Exception:
        _log("FAILED:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
