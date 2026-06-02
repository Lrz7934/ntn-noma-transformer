"""Overnight-C2 (corrected): train PowerHead with NOMA-compliant alpha range.

Differences vs. overnight_c_train_power.py:
  1. alpha range is restricted to enforce alpha_strong < alpha_weak (i.e.
     alpha_strong < 0.5). Three variants explore different upper bounds.
  2. Reports alpha_std per epoch so we can SEE whether the model is learning
     dynamic allocation (alpha_std > 0) or collapsing to a constant.
  3. Final eval applies the SAME alpha to LS for a fair "is the gain real?"
     check (added as a new evaluation row).

Variants:
  C1p: alpha in [0.05, 0.45], no SIC loss.
  C2p: alpha in [0.05, 0.30], no SIC loss.   (strict NOMA bound)
  C3p: alpha in [0.05, 0.45], lambda_sic=50. (let SIC penalty pull alpha back)
"""
from __future__ import annotations

import argparse
import csv
import json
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
    channel_gap_pairing,
    local_search_from_warmstart,
    local_search_pairing,
    random_pairing,
)
from src.channels import NTNChannelMix
from src.data import GenConfig, NomaDataset, NomaSampleGenerator, collate_samples
from src.losses.joint_power import JointPowerLossConfig, joint_power_loss
from src.models.transformer_with_power import (
    TransformerWithPower, TransformerWithPowerConfig,
)
from src.postproc import greedy_project_one
from src.utils.eval_tools import (
    EvalResult, evaluate_method, fill_relative_to_local_search, format_table,
)
from src.utils.metrics import NomaConfig
from src.utils.metrics_per_pair_alpha import assignment_sum_rate_per_alpha
from src.utils.seed import get_device, set_seed


# ---------------- variant configs -----------------------------------------
VARIANTS = {
    "C1p": {
        "alpha_lo": 0.05, "alpha_hi": 0.45,
        "loss": JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5,
                                     lambda_col=10.0, lambda_row=5.0,
                                     lambda_sic=0.0),
    },
    "C2p": {
        "alpha_lo": 0.05, "alpha_hi": 0.30,
        "loss": JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5,
                                     lambda_col=10.0, lambda_row=5.0,
                                     lambda_sic=0.0),
    },
    "C3p": {
        "alpha_lo": 0.05, "alpha_hi": 0.45,
        "loss": JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5,
                                     lambda_col=10.0, lambda_row=5.0,
                                     lambda_sic=50.0),
    },
}

K, N = 12, 6
N_TRAIN, N_VAL, N_TEST = 20000, 2000, 2000
EPOCHS = 50
BATCH = 64
LR = 1e-4
SEED = 42

OUT_DIR = Path("outputs/overnight_C2")


def _log(variant: str, msg: str) -> None:
    line = f"[{variant} {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "logs" / "run.log", "a") as f:
        f.write(line + "\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(VARIANTS), required=True)
    args = p.parse_args()
    variant = args.variant

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)
    (OUT_DIR / "checkpoints" / variant).mkdir(parents=True, exist_ok=True)

    log_base = OUT_DIR / "logs" / f"{variant}_eval"
    cfg_v = VARIANTS[variant]

    try:
        set_seed(SEED)
        device = get_device("mps")
        _log(variant, f"device={device}")
        _log(variant, f"alpha range = [{cfg_v['alpha_lo']}, {cfg_v['alpha_hi']}]")

        # ---------------- data -----------------------------------------
        channel = NTNChannelMix()
        gen = NomaSampleGenerator(channel, GenConfig(K=K, N=N, label_max_passes=4))
        _log(variant, "generating train/val/test ...")
        t0 = time.time()
        train = NomaDataset(gen, n_samples=N_TRAIN, seed=SEED)
        val = NomaDataset(gen, n_samples=N_VAL, seed=SEED + 1)
        test = NomaDataset(gen, n_samples=N_TEST, seed=SEED + 2)
        _log(variant, f"  data ready in {time.time()-t0:.1f}s")

        loader = DataLoader(train, batch_size=BATCH, shuffle=True,
                            collate_fn=collate_samples)

        model_cfg = TransformerWithPowerConfig(
            K=K, N=N, use_ntn_token=True,
            alpha_lo=cfg_v["alpha_lo"], alpha_hi=cfg_v["alpha_hi"],
        )
        model = TransformerWithPower(model_cfg).to(device)
        _log(variant, f"model params = {sum(p.numel() for p in model.parameters()):,}")

        loss_cfg = cfg_v["loss"]
        noma_cfg = NomaConfig()
        optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

        history = {"epoch": [], "train_loss": [], "train_bce": [],
                   "train_sr": [], "train_sic": [], "val_sum_rate": [],
                   "alpha_mean": [], "alpha_std": []}

        _log(variant, f"start training (loss={loss_cfg}) ...")
        t_start = time.time()
        for epoch in range(1, EPOCHS + 1):
            model.train()
            ep_loss, ep_bce, ep_sr, ep_sic = [], [], [], []
            ep_am, ep_as = [], []
            for batch in loader:
                G = batch["G"].to(device)
                link = batch["link_type"].to(device)
                elev = batch["elev_angle"].to(device)
                dop = batch["doppler"].to(device)
                target = batch["target"].to(device)
                pair_logits, alpha = model(G, link, elev, dop)
                out = joint_power_loss(pair_logits, alpha, target, G, loss_cfg)
                if not torch.isfinite(out["loss"]):
                    continue
                optim.zero_grad()
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                ep_loss.append(float(out["loss"].item()))
                ep_bce.append(float(out["bce"].item()))
                ep_sr.append(float(out["sum_rate"].item()))
                ep_sic.append(float(out["mse_sic"].item()))
                ep_am.append(float(out["alpha_mean"].item()))
                ep_as.append(float(out["alpha_std"].item()))

            history["epoch"].append(epoch)
            history["train_loss"].append(float(np.mean(ep_loss)) if ep_loss else float("nan"))
            history["train_bce"].append(float(np.mean(ep_bce)) if ep_bce else float("nan"))
            history["train_sr"].append(float(np.mean(ep_sr)) if ep_sr else float("nan"))
            history["train_sic"].append(float(np.mean(ep_sic)) if ep_sic else float("nan"))
            history["alpha_mean"].append(float(np.mean(ep_am)) if ep_am else float("nan"))
            history["alpha_std"].append(float(np.mean(ep_as)) if ep_as else float("nan"))

            if epoch % 5 == 0 or epoch == EPOCHS:
                v_mean = _eval_avg_rate(model, val, device, noma_cfg)
                history["val_sum_rate"].append(v_mean)
                _log(variant, f"  ep {epoch:3d}/{EPOCHS} "
                              f"loss={history['train_loss'][-1]:.3f} "
                              f"sr_t={history['train_sr'][-1]:.3f} "
                              f"sr_v={v_mean:.3f} "
                              f"α=({history['alpha_mean'][-1]:.3f}±{history['alpha_std'][-1]:.3f}) "
                              f"t={time.time()-t_start:.0f}s")
            else:
                history["val_sum_rate"].append(float("nan"))

        ckpt = OUT_DIR / "checkpoints" / variant / "last.pt"
        torch.save({
            "model_state": model.state_dict(),
            "model_cfg": model_cfg.__dict__,
            "loss_cfg": loss_cfg.__dict__,
        }, ckpt)
        _log(variant, f"saved ckpt -> {ckpt}")
        (OUT_DIR / "logs" / f"{variant}_history.json").write_text(json.dumps(history, indent=2))

        # ---------------- final eval -----------------------------------
        results = _final_eval(model, test, channel, noma_cfg, device, variant)
        with open(log_base.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].to_row().keys()))
            w.writeheader()
            for r in results:
                w.writerow(r.to_row())
        log_base.with_suffix(".md").write_text(
            f"# Overnight-C2 variant {variant}\n\n"
            f"alpha range: [{cfg_v['alpha_lo']}, {cfg_v['alpha_hi']}]\n"
            f"Loss config: {loss_cfg}\n\n"
            f"Final alpha stats: mean={history['alpha_mean'][-1]:.4f}, "
            f"std={history['alpha_std'][-1]:.4f}\n\n"
            + format_table(results) + "\n"
        )
        _log(variant, f"saved eval -> {log_base}.md / .csv")

        # ---------------- plots ----------------------------------------
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(history["epoch"], history["train_sr"], "C0-", label="train sr (soft)")
        v_ep = [e for e, v in zip(history["epoch"], history["val_sum_rate"]) if not np.isnan(v)]
        v_sr = [v for v in history["val_sum_rate"] if not np.isnan(v)]
        ax1.plot(v_ep, v_sr, "C3o-", label="val sr (greedy)")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("sum-rate"); ax1.grid(alpha=0.3)
        ax1.legend(loc="lower right")
        ax2 = ax1.twinx()
        ax2.plot(history["epoch"], history["alpha_mean"], "C2--", label="α mean", alpha=0.7)
        ax2.fill_between(
            history["epoch"],
            np.array(history["alpha_mean"]) - np.array(history["alpha_std"]),
            np.array(history["alpha_mean"]) + np.array(history["alpha_std"]),
            color="C2", alpha=0.15,
        )
        ax2.set_ylabel("α_strong (mean ± std)", color="C2")
        ax2.tick_params(axis="y", labelcolor="C2")
        ax2.set_ylim(0, 0.5)
        plt.title(f"Variant {variant}: α range = [{cfg_v['alpha_lo']}, {cfg_v['alpha_hi']}]")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "figures" / f"{variant}_training_curve.png", dpi=140)
        _log(variant, f"DONE in {time.time()-t_start:.0f}s")
        return 0
    except Exception:
        _log(variant, "FAILED:\n" + traceback.format_exc())
        return 1


def _eval_avg_rate(model, dataset, device, noma_cfg):
    loader = DataLoader(dataset, batch_size=128, shuffle=False,
                        collate_fn=collate_samples)
    model.eval()
    rates = []
    with torch.no_grad():
        for batch in loader:
            G = batch["G"].to(device)
            link = batch["link_type"].to(device)
            elev = batch["elev_angle"].to(device)
            dop = batch["doppler"].to(device)
            pair_logits, alpha = model(G, link, elev, dop)
            P = torch.sigmoid(pair_logits).cpu().numpy()
            alpha_np = alpha.cpu().numpy()
            G_np = G.cpu().numpy().astype(np.float64)
            for b in range(P.shape[0]):
                pairs = greedy_project_one(P[b], G_np[b])
                alpha_sub = np.array([
                    alpha_np[b, pairs[k, 0], k] if pairs[k, 0] >= 0 else 0.25
                    for k in range(pairs.shape[0])
                ])
                r, _ = assignment_sum_rate_per_alpha(G_np[b], pairs, alpha_sub, noma_cfg)
                rates.append(r)
    return float(np.mean(rates))


def _final_eval(model, test, channel, noma_cfg, device, variant) -> list[EvalResult]:
    """Build comparison table with fair LS-with-same-alpha row."""
    test_G = np.stack([it.features["G"].numpy().astype(np.float64) for it in test._items])
    test_link = np.stack([it.features["link_type"].numpy() for it in test._items])
    test_elev = np.stack([it.features["elev_angle"].numpy() for it in test._items])
    test_dop = np.stack([it.features["doppler"].numpy() for it in test._items])
    g_id_to_idx = {id(test_G[i]): i for i in range(len(test_G))}

    def _model_outputs(G_np):
        idx = g_id_to_idx.get(id(G_np))
        if idx is None:
            for i in range(len(test_G)):
                if np.array_equal(test_G[i], G_np):
                    idx = i; break
        G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
        link = torch.from_numpy(test_link[idx][None]).to(device)
        elev = torch.from_numpy(test_elev[idx][None]).to(device)
        dop = torch.from_numpy(test_dop[idx][None]).to(device)
        with torch.no_grad():
            pair_logits, alpha = model(G_t, link, elev, dop)
        return torch.sigmoid(pair_logits)[0].cpu().numpy(), alpha[0].cpu().numpy()

    n = len(test_G)
    rows_data = {  # method_name -> (rates, sics, times)
        "Transformer+α (model)": ([], [], []),
        "Transformer+α+LS(1)":    ([], [], []),
        "Transformer+α+LS(2)":    ([], [], []),
        "LS + learned α (fair)":  ([], [], []),  # LS pairing, model's alpha
    }

    for i in range(n):
        G_np = test_G[i]
        P, alpha_mat = _model_outputs(G_np)

        # 1) Transformer pairs + learned alpha
        t0 = time.perf_counter()
        pairs = greedy_project_one(P, G_np)
        t1 = (time.perf_counter() - t0) * 1000
        alpha_sub = np.array([
            alpha_mat[pairs[k, 0], k] if pairs[k, 0] >= 0 else 0.25
            for k in range(pairs.shape[0])
        ])
        r, info = assignment_sum_rate_per_alpha(G_np, pairs, alpha_sub, noma_cfg)
        rows_data["Transformer+α (model)"][0].append(r)
        rows_data["Transformer+α (model)"][1].append(info["sic_fail"] / max(N, 1))
        rows_data["Transformer+α (model)"][2].append(t1)

        # 2) + LS(1)
        t0 = time.perf_counter()
        pairs1, _ = local_search_from_warmstart(G_np, pairs, noma_cfg=noma_cfg, max_passes=1)
        t2 = (time.perf_counter() - t0) * 1000 + t1
        a1 = np.array([
            alpha_mat[pairs1[k, 0], k] if pairs1[k, 0] >= 0 else 0.25
            for k in range(pairs1.shape[0])
        ])
        r1, info1 = assignment_sum_rate_per_alpha(G_np, pairs1, a1, noma_cfg)
        rows_data["Transformer+α+LS(1)"][0].append(r1)
        rows_data["Transformer+α+LS(1)"][1].append(info1["sic_fail"] / max(N, 1))
        rows_data["Transformer+α+LS(1)"][2].append(t2)

        # 3) + LS(2)
        t0 = time.perf_counter()
        pairs2, _ = local_search_from_warmstart(G_np, pairs, noma_cfg=noma_cfg, max_passes=2)
        t3 = (time.perf_counter() - t0) * 1000 + t1
        a2 = np.array([
            alpha_mat[pairs2[k, 0], k] if pairs2[k, 0] >= 0 else 0.25
            for k in range(pairs2.shape[0])
        ])
        r2, info2 = assignment_sum_rate_per_alpha(G_np, pairs2, a2, noma_cfg)
        rows_data["Transformer+α+LS(2)"][0].append(r2)
        rows_data["Transformer+α+LS(2)"][1].append(info2["sic_fail"] / max(N, 1))
        rows_data["Transformer+α+LS(2)"][2].append(t3)

        # 4) Pure LS (standard alpha) — pair LS finds, but reuse learned alpha
        # for fair comparison. This shows whether the gain is from BETTER
        # pairing or from the learned alpha.
        t0 = time.perf_counter()
        ls_pairs, _ = local_search_pairing(G_np, noma_cfg)
        t4 = (time.perf_counter() - t0) * 1000
        a4 = np.array([
            alpha_mat[ls_pairs[k, 0], k] if ls_pairs[k, 0] >= 0 else 0.25
            for k in range(ls_pairs.shape[0])
        ])
        r4, info4 = assignment_sum_rate_per_alpha(G_np, ls_pairs, a4, noma_cfg)
        rows_data["LS + learned α (fair)"][0].append(r4)
        rows_data["LS + learned α (fair)"][1].append(info4["sic_fail"] / max(N, 1))
        rows_data["LS + learned α (fair)"][2].append(t4)

    # Also add standard baselines (fixed alpha=0.25)
    fixed_rows = []
    for name, fn in [
        ("Random (α=0.25)", lambda G: random_pairing(G, noma_cfg, rng=np.random.default_rng(0))[0]),
        ("Channel-Gap (α=0.25)", lambda G: channel_gap_pairing(G, noma_cfg)[0]),
        ("Local-Search (α=0.25)", lambda G: local_search_pairing(G, noma_cfg)[0]),
    ]:
        r = evaluate_method(method=fn, method_name=name, channel=channel,
                            K=K, N=N, n_samples=n, noma_cfg=noma_cfg,
                            seed=SEED + 100, G_dataset=test_G)
        fixed_rows.append(r)

    def _mk(name, rates, sics, times):
        return EvalResult(
            method=name, n_samples=n,
            sum_rate_mean=float(np.mean(rates)),
            sum_rate_std=float(np.std(rates)),
            feasibility_rate=1.0,
            sic_fail_rate=float(np.mean(sics)),
            duplicate_rate=0.0,
            inference_ms_per_sample=float(np.mean(times)),
        )

    results = fixed_rows + [
        _mk(f"Transformer+α (model, {variant})", *rows_data["Transformer+α (model)"]),
        _mk(f"Transformer+α+LS(1) ({variant})", *rows_data["Transformer+α+LS(1)"]),
        _mk(f"Transformer+α+LS(2) ({variant})", *rows_data["Transformer+α+LS(2)"]),
        _mk(f"LS pairs + learned α ({variant})", *rows_data["LS + learned α (fair)"]),
    ]
    fill_relative_to_local_search(results)
    return results


if __name__ == "__main__":
    sys.exit(main())
