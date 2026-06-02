"""Overnight Step 2: retrain Transformer with the new SIC-aware soft loss.

Same architecture / data / schedule as configs/demo.yaml, only the loss
function is upgraded from `pairing_loss` to `pairing_loss_v2` which adds a
differentiable SIC-safety penalty (see src/losses/constraints_v2.py).

Writes:
  outputs/overnight/checkpoints/sic/last.pt
  outputs/overnight/logs/step2_sic_eval.md / .csv
  outputs/overnight/logs/step2_history.json
  outputs/overnight/figures/fig_sic_compare.png
  outputs/overnight/figures/sic_training_curve.png
"""
from __future__ import annotations

import csv
import json
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.baselines import (
    channel_gap_pairing,
    local_search_pairing,
    random_pairing,
)
from src.channels import (
    NTNChannelMix, RicianChannel, SGChannel, SUChannel, UGChannel,
)
from src.data import GenConfig, NomaDataset, NomaSampleGenerator, collate_samples
from src.losses.constraints_v2 import LossConfigV2, pairing_loss_v2
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one
from src.utils.eval_tools import (
    EvalResult, evaluate_method, fill_relative_to_local_search, format_table,
)
from src.utils.metrics import NomaConfig, assignment_sum_rate
from src.utils.seed import get_device, set_seed

CHANNEL_REGISTRY = {
    "rician": RicianChannel, "sg": SGChannel, "su": SUChannel,
    "ug": UGChannel, "ntn_mix": NTNChannelMix,
}

CONFIG_PATH = "configs/overnight_sic.yaml"
OUT_DIR = Path("outputs/overnight")
LOG_BASE = OUT_DIR / "logs" / "step2_sic_eval"
HIST_PATH = OUT_DIR / "logs" / "step2_history.json"
FIG_CURVE = OUT_DIR / "figures" / "sic_training_curve.png"
FIG_COMPARE = OUT_DIR / "figures" / "fig_sic_compare.png"


def _log(msg: str) -> None:
    line = f"[step2 {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "logs" / "run.log", "a") as f:
        f.write(line + "\n")


def _eval_via_model(model, dataset, device, noma_cfg, batch_size=128):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_samples)
    model.eval()
    rates: list[float] = []
    with torch.no_grad():
        for batch in loader:
            G = batch["G"].to(device)
            link = batch["link_type"].to(device)
            elev = batch["elev_angle"].to(device)
            dop = batch["doppler"].to(device)
            P = torch.sigmoid(model(G, link, elev, dop)).cpu().numpy()
            G_np = G.cpu().numpy().astype(np.float64)
            for b in range(P.shape[0]):
                pairs = greedy_project_one(P[b], G_np[b])
                r, _ = assignment_sum_rate(G_np[b], pairs, noma_cfg)
                rates.append(r)
    return float(np.mean(rates)), float(np.std(rates))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)

    try:
        with open(CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
        set_seed(cfg["data"]["seed"])
        device = get_device(cfg["train"]["device"])
        _log(f"device = {device}")

        sc = cfg["scenario"]
        dc = cfg["data"]
        out_dir = Path(cfg["train"]["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        channel = CHANNEL_REGISTRY[sc["channel"].lower()]()
        gen = NomaSampleGenerator(
            channel, GenConfig(K=sc["K"], N=sc["N"], label_max_passes=dc["label_max_passes"])
        )

        _log("generating datasets (train/val/test) ...")
        t0 = time.time()
        train = NomaDataset(gen, n_samples=dc["n_train"], seed=dc["seed"])
        val = NomaDataset(gen, n_samples=dc["n_val"], seed=dc["seed"] + 1)
        test = NomaDataset(gen, n_samples=dc["n_test"], seed=dc["seed"] + 2)
        _log(f"  data ready in {time.time()-t0:.1f}s")

        train_loader = DataLoader(
            train, batch_size=cfg["train"]["batch_size"], shuffle=True,
            collate_fn=collate_samples,
        )

        mc = cfg["model"]
        model_cfg = TransformerFixedConfig(
            K=sc["K"], N=sc["N"], d_model=mc["d_model"], n_layers=mc["n_layers"],
            n_heads=mc["n_heads"], dim_feedforward=mc["dim_feedforward"],
            dropout=mc["dropout"], use_ntn_token=mc["use_ntn_token"],
        )
        model = TransformerFixed(model_cfg).to(device)
        _log(f"model params = {sum(p.numel() for p in model.parameters()):,}")

        loss_cfg = LossConfigV2(
            lambda_col=cfg["loss"]["lambda_col"],
            lambda_row=cfg["loss"]["lambda_row"],
            lambda_sic=cfg["loss"]["lambda_sic"],
            min_gain_gap=cfg["loss"]["min_gain_gap"],
        )
        noma_cfg = NomaConfig()
        optim = torch.optim.Adam(
            model.parameters(), lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )

        history = {"epoch": [], "train_loss": [], "train_bce": [], "train_sic": [],
                   "val_sum_rate": []}

        _log("starting training ...")
        t_start = time.time()
        for epoch in range(1, cfg["train"]["epochs"] + 1):
            model.train()
            ep_loss, ep_bce, ep_sic = [], [], []
            for batch in train_loader:
                G = batch["G"].to(device)
                link = batch["link_type"].to(device)
                elev = batch["elev_angle"].to(device)
                dop = batch["doppler"].to(device)
                target = batch["target"].to(device)
                logits = model(G, link, elev, dop)
                out = pairing_loss_v2(logits, target, G, loss_cfg)
                optim.zero_grad()
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                ep_loss.append(float(out["loss"].item()))
                ep_bce.append(float(out["bce"].item()))
                ep_sic.append(float(out["mse_sic"].item()))

            history["epoch"].append(epoch)
            history["train_loss"].append(float(np.mean(ep_loss)))
            history["train_bce"].append(float(np.mean(ep_bce)))
            history["train_sic"].append(float(np.mean(ep_sic)))

            if epoch % cfg["train"]["eval_every_epochs"] == 0 or epoch == cfg["train"]["epochs"]:
                v_mean, _ = _eval_via_model(model, val, device, noma_cfg)
                history["val_sum_rate"].append(v_mean)
                _log(f"  epoch {epoch:3d}/{cfg['train']['epochs']}  "
                     f"loss={history['train_loss'][-1]:.4f}  "
                     f"bce={history['train_bce'][-1]:.4f}  "
                     f"sic={history['train_sic'][-1]:.4f}  "
                     f"val_sum_rate={v_mean:.3f}  "
                     f"elapsed={time.time()-t_start:.0f}s")
            else:
                history["val_sum_rate"].append(float("nan"))

        ckpt_path = out_dir / "last.pt"
        torch.save({
            "model_state": model.state_dict(),
            "model_cfg": model_cfg.__dict__,
            "config": cfg,
        }, ckpt_path)
        _log(f"saved checkpoint -> {ckpt_path}")

        HIST_PATH.write_text(json.dumps(history, indent=2))

        # ---------- final eval --------------------------------------------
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
            ("Transformer + SIC loss (ours)", _model_pairs),
        ]
        results: list[EvalResult] = []
        for name, fn in methods:
            _log(f"  evaluating {name} ...")
            r = evaluate_method(
                method=fn, method_name=name, channel=channel,
                K=sc["K"], N=sc["N"], n_samples=len(test),
                noma_cfg=noma_cfg, seed=dc["seed"] + 100, G_dataset=test_G,
            )
            _log(f"    -> sum_rate={r.sum_rate_mean:.3f}  sic_fail={r.sic_fail_rate:.3f}")
            results.append(r)
        fill_relative_to_local_search(results)

        with open(LOG_BASE.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].to_row().keys()))
            w.writeheader()
            for r in results:
                w.writerow(r.to_row())
        LOG_BASE.with_suffix(".md").write_text(
            "# Step 2: Transformer + SIC-aware soft loss\n\n"
            + format_table(results) + "\n"
        )

        # ---------- plots --------------------------------------------------
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(history["epoch"], history["train_loss"], "C0-", label="total loss")
        ax1.plot(history["epoch"], history["train_bce"], "C2--", label="BCE")
        ax1.plot(history["epoch"], history["train_sic"], "C3:", label="L_SIC (raw)")
        ax1.set_yscale("log")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("loss components (log)")
        ax1.legend(loc="upper right")
        ax1.grid(alpha=0.3, which="both")
        ax1.set_title("Training curves (with SIC loss)")
        fig.tight_layout()
        fig.savefig(FIG_CURVE, dpi=140)

        names = [r.method for r in results]
        sics = [r.sic_fail_rate for r in results]
        sums = [r.sum_rate_mean for r in results]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].bar(range(len(names)), sics, color=["#888", "#aaa", "#2E7D32", "#C62828"])
        axes[0].set_xticks(range(len(names)))
        axes[0].set_xticklabels(names, rotation=15, ha="right")
        axes[0].set_ylabel("SIC failure rate (lower = better)")
        axes[0].set_title("SIC failure rate")
        axes[0].grid(axis="y", alpha=0.3)
        axes[1].bar(range(len(names)), sums, color=["#888", "#aaa", "#2E7D32", "#C62828"])
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=15, ha="right")
        axes[1].set_ylabel("sum-rate")
        axes[1].set_title("Sum-rate")
        axes[1].grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG_COMPARE, dpi=140)
        _log(f"saved figures -> {FIG_CURVE.name}, {FIG_COMPARE.name}")
        return 0
    except Exception:
        _log("FAILED:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
