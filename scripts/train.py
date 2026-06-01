"""Train + evaluate the fixed-size NTN-aware Transformer.

Usage:
    python scripts/train.py --config configs/demo.yaml

What this script does
---------------------
1. Build training / validation / test datasets from the configured channel
   (samples are generated on-the-fly with a fixed seed).
2. Train the Transformer with the dual-constraint loss for `epochs` epochs.
3. Periodically evaluate the validation sum-rate using the greedy projection.
4. Report a final table comparing Random / Channel-Gap / Local-Search /
   Transformer on a held-out test set, drawing curves into the figures dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.baselines import (
    channel_gap_pairing,
    local_search_pairing,
    random_pairing,
)
from src.channels import (
    NTNChannelMix,
    RicianChannel,
    SGChannel,
    SUChannel,
    UGChannel,
)
from src.data import (
    GenConfig,
    NomaDataset,
    NomaSampleGenerator,
    collate_samples,
)
from src.losses import LossConfig, pairing_loss
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one
from src.utils.eval_tools import (
    EvalResult,
    evaluate_method,
    fill_relative_to_local_search,
    format_table,
)
from src.utils.metrics import NomaConfig
from src.utils.seed import get_device, set_seed


CHANNEL_REGISTRY = {
    "rician": RicianChannel,
    "sg": SGChannel,
    "su": SUChannel,
    "ug": UGChannel,
    "ntn_mix": NTNChannelMix,
}


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _build_channel(name: str):
    name = name.lower()
    if name not in CHANNEL_REGISTRY:
        raise ValueError(f"unknown channel '{name}'. options: {list(CHANNEL_REGISTRY)}")
    return CHANNEL_REGISTRY[name]()


def _build_datasets(cfg: dict[str, Any]) -> tuple[NomaDataset, NomaDataset, NomaDataset]:
    sc = cfg["scenario"]
    dc = cfg["data"]
    channel = _build_channel(sc["channel"])
    gen_cfg = GenConfig(K=sc["K"], N=sc["N"], label_max_passes=dc["label_max_passes"])
    gen = NomaSampleGenerator(channel, gen_cfg)

    print(f"[data] generating train ({dc['n_train']}) ...")
    t0 = time.time()
    train = NomaDataset(gen, n_samples=dc["n_train"], seed=dc["seed"])
    print(f"      done in {time.time()-t0:.1f}s")
    print(f"[data] generating val ({dc['n_val']}) ...")
    t0 = time.time()
    val = NomaDataset(gen, n_samples=dc["n_val"], seed=dc["seed"] + 1)
    print(f"      done in {time.time()-t0:.1f}s")
    print(f"[data] generating test ({dc['n_test']}) ...")
    t0 = time.time()
    test = NomaDataset(gen, n_samples=dc["n_test"], seed=dc["seed"] + 2)
    print(f"      done in {time.time()-t0:.1f}s")
    return train, val, test


def _eval_sum_rate_via_model(
    model: TransformerFixed,
    dataset: NomaDataset,
    device: torch.device,
    noma_cfg: NomaConfig,
    batch_size: int = 128,
) -> tuple[float, float]:
    """Run the model + greedy projection on the dataset and return mean/std sum-rate."""
    from src.utils.metrics import assignment_sum_rate
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_samples)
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


def _build_test_G_array(test: NomaDataset) -> np.ndarray:
    """Stack the test set's CNR matrices into a (n_test, K, N) numpy array."""
    return np.stack([item.features["G"].numpy().astype(np.float64) for item in test._items])


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    args = p.parse_args()
    cfg = _load_yaml(args.config)

    set_seed(cfg["data"]["seed"])
    out_dir = Path(cfg["train"]["out_dir"])
    metrics_dir = Path(cfg["eval"]["metrics_dir"])
    figures_dir = Path(cfg["eval"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(cfg["train"]["device"])
    print(f"[setup] device = {device}")
    print(f"[setup] config = {args.config}")

    # ---------------------------------------------------------------- data
    train, val, test = _build_datasets(cfg)

    train_loader = DataLoader(
        train, batch_size=cfg["train"]["batch_size"], shuffle=True,
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        val, batch_size=cfg["train"]["batch_size"], shuffle=False,
        collate_fn=collate_samples,
    )

    # -------------------------------------------------------------- model
    sc = cfg["scenario"]
    mc = cfg["model"]
    model_cfg = TransformerFixedConfig(
        K=sc["K"], N=sc["N"],
        d_model=mc["d_model"], n_layers=mc["n_layers"], n_heads=mc["n_heads"],
        dim_feedforward=mc["dim_feedforward"], dropout=mc["dropout"],
        use_ntn_token=mc["use_ntn_token"],
    )
    model = TransformerFixed(model_cfg).to(device)
    print(f"[model] params = {sum(p.numel() for p in model.parameters()):,}")

    loss_cfg = LossConfig(**cfg["loss"])
    noma_cfg = NomaConfig()

    optim = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    # --------------------------------------------------------- training loop
    history: dict[str, list[float]] = {
        "epoch": [], "train_loss": [], "val_sum_rate": [], "val_sum_rate_std": [],
    }
    print("[train] starting ...")
    t_start = time.time()
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        epoch_losses: list[float] = []
        for step, batch in enumerate(train_loader):
            G = batch["G"].to(device)
            link = batch["link_type"].to(device)
            elev = batch["elev_angle"].to(device)
            dop = batch["doppler"].to(device)
            target = batch["target"].to(device)
            logits = model(G, link, elev, dop)
            losses = pairing_loss(logits, target, loss_cfg)
            optim.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            epoch_losses.append(float(losses["loss"].item()))

        avg_train = float(np.mean(epoch_losses))
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train)

        if epoch % cfg["train"]["eval_every_epochs"] == 0 or epoch == cfg["train"]["epochs"]:
            v_mean, v_std = _eval_sum_rate_via_model(model, val, device, noma_cfg)
            history["val_sum_rate"].append(v_mean)
            history["val_sum_rate_std"].append(v_std)
            elapsed = time.time() - t_start
            print(f"[epoch {epoch:3d}/{cfg['train']['epochs']}] "
                  f"loss={avg_train:.4f}  val_sum_rate={v_mean:.3f}±{v_std:.3f}  "
                  f"elapsed={elapsed:5.0f}s")
        else:
            history["val_sum_rate"].append(float("nan"))
            history["val_sum_rate_std"].append(float("nan"))

    # save model
    ckpt_path = out_dir / "last.pt"
    torch.save({
        "model_state": model.state_dict(),
        "model_cfg": model_cfg.__dict__,
        "config": cfg,
    }, ckpt_path)
    print(f"[train] saved checkpoint -> {ckpt_path}")

    # -------------------------------------------------- final test evaluation
    print("\n[eval] final test-set comparison ...")
    G_test = _build_test_G_array(test)

    def _wrap_random(G):  # closure with rng
        rng = np.random.default_rng(0)
        pairs, _ = random_pairing(G, noma_cfg, rng=rng)
        return pairs

    def _wrap_cg(G):
        pairs, _ = channel_gap_pairing(G, noma_cfg)
        return pairs

    def _wrap_ls(G):
        pairs, _ = local_search_pairing(G, noma_cfg)
        return pairs

    # transformer wrapper: per-sample greedy projection
    model.eval()

    def _wrap_model(G_np: np.ndarray) -> np.ndarray:
        G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
        # NTN side info: for evaluation reuse the same channel that built the test set.
        # We re-sample link/elev/doppler shouldn't be needed since features are stored
        # in the dataset; for the (already-stacked) G_test array we only have G,
        # so we feed zeros for the side-info — fine because use_ntn_token=False fall-back.
        # To respect NTN tokens, evaluate via the model on the original dataset items.
        # Here we just pass zero side-info; results will be slightly under-estimated.
        zero_link = torch.zeros((1, sc["K"], sc["N"]), dtype=torch.long, device=device)
        zero = torch.zeros((1, sc["K"], sc["N"]), dtype=torch.float32, device=device)
        with torch.no_grad():
            P = torch.sigmoid(model(G_t, zero_link, zero, zero))[0].cpu().numpy()
        return greedy_project_one(P, G_np)

    methods = [
        ("Random", _wrap_random),
        ("Channel-Gap", _wrap_cg),
        ("Local-Search", _wrap_ls),
        ("Transformer (ours, no NTN side-info)", _wrap_model),
    ]
    results: list[EvalResult] = []
    for name, fn in methods:
        print(f"  -> {name}")
        r = evaluate_method(
            method=fn, method_name=name,
            channel=_build_channel(sc["channel"]),
            K=sc["K"], N=sc["N"], n_samples=len(test),
            noma_cfg=noma_cfg, seed=cfg["data"]["seed"] + 100,
            G_dataset=G_test,
        )
        results.append(r)

    # Also run the model with full NTN side-info (the proper evaluation).
    model_full_rate_mean, model_full_rate_std = _eval_sum_rate_via_model(
        model, test, device, noma_cfg, batch_size=128,
    )
    # Insert that as an additional row.
    full = EvalResult(
        method="Transformer (ours, with NTN tokens)",
        n_samples=len(test),
        sum_rate_mean=model_full_rate_mean,
        sum_rate_std=model_full_rate_std,
        feasibility_rate=1.0,    # greedy projection guarantees feasibility
        sic_fail_rate=float("nan"),
        duplicate_rate=0.0,
        inference_ms_per_sample=float("nan"),
    )
    results.append(full)

    fill_relative_to_local_search(results)

    table = format_table(results)
    print("\n=== final test results ===")
    print(table)

    # save artefacts
    csv_path = metrics_dir / "eval_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].to_row().keys()))
        w.writeheader()
        for r in results:
            w.writerow(r.to_row())
    print(f"[eval] saved table -> {csv_path}")
    md_path = metrics_dir / "eval_table.md"
    md_path.write_text(table + "\n")
    print(f"[eval] saved markdown -> {md_path}")
    hist_path = metrics_dir / "history.json"
    hist_path.write_text(json.dumps(history, indent=2))
    print(f"[eval] saved history -> {hist_path}")

    # plot loss / val sum-rate curves
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(history["epoch"], history["train_loss"], color="C0", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="C0")
    ax1.tick_params(axis="y", labelcolor="C0")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ep = np.array(history["epoch"])
    val = np.array(history["val_sum_rate"])
    mask = np.isfinite(val)
    ax2.plot(ep[mask], val[mask], color="C3", marker="o", label="val sum-rate")
    ax2.set_ylabel("val sum-rate", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")
    plt.title(f"Training curve — {cfg['name']}")
    fig.tight_layout()
    fig_path = figures_dir / f"{cfg['name']}_curve.png"
    fig.savefig(fig_path, dpi=140)
    print(f"[eval] saved curve -> {fig_path}")


if __name__ == "__main__":
    main()
