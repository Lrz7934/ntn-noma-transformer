"""Re-evaluate an existing checkpoint without retraining.

Use case: you trained once with `scripts/train.py`, but the resulting
`eval_table.csv` is missing some metrics for the "Transformer + NTN tokens"
method (because the training script's final eval used a fast no-side-info
shortcut). This script loads the checkpoint, builds the same test set, and
evaluates **every** method through the unified `evaluate_method` path so
that SIC fail / latency / feasibility are recorded for all rows.

Usage:
    python scripts/eval_only.py --config configs/demo.yaml \
        --ckpt outputs/checkpoints/demo/last.pt
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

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
    LINK_TYPE_TO_ID,
)
from src.data import GenConfig, NomaDataset, NomaSampleGenerator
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
    "rician": RicianChannel, "sg": SGChannel, "su": SUChannel,
    "ug": UGChannel, "ntn_mix": NTNChannelMix,
}


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    args = p.parse_args()

    cfg = _load_yaml(args.config)
    set_seed(cfg["data"]["seed"])
    device = get_device(cfg["train"]["device"])

    # Rebuild the *exact same* test set deterministically.
    sc = cfg["scenario"]
    dc = cfg["data"]
    channel = CHANNEL_REGISTRY[sc["channel"].lower()]()
    gen = NomaSampleGenerator(channel, GenConfig(K=sc["K"], N=sc["N"],
                                                 label_max_passes=dc["label_max_passes"]))
    print(f"[data] re-building test set ({dc['n_test']}) ...")
    # We reproduce train -> val -> test seeding from train.py
    _train = NomaDataset(gen, n_samples=dc["n_train"], seed=dc["seed"])
    _val = NomaDataset(gen, n_samples=dc["n_val"], seed=dc["seed"] + 1)
    test = NomaDataset(gen, n_samples=dc["n_test"], seed=dc["seed"] + 2)
    print(f"      done")

    # Stack all test G + side-info into arrays so the model wrapper can index.
    test_G = np.stack([it.features["G"].numpy().astype(np.float64) for it in test._items])
    test_link = np.stack([it.features["link_type"].numpy() for it in test._items])
    test_elev = np.stack([it.features["elev_angle"].numpy() for it in test._items])
    test_dop = np.stack([it.features["doppler"].numpy() for it in test._items])

    # Map each G_np identity -> sample index, so that when evaluate_method
    # passes G_np to our wrapper we know which side-info to use.
    g_id_to_idx: dict[int, int] = {id(test_G[i]): i for i in range(len(test_G))}

    # ---------------- load model -------------------------------------------
    print(f"[ckpt] loading {args.ckpt}")
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model_cfg = TransformerFixedConfig(**state["model_cfg"])
    model = TransformerFixed(model_cfg).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    # ----------- two model wrappers (with / without NTN side-info) ---------
    def _model_with_ntn(G_np: np.ndarray) -> np.ndarray:
        idx = g_id_to_idx.get(id(G_np))
        # Robust fallback when arrays are re-allocated by upstream callers.
        if idx is None:
            # Match by content (rare branch).
            for i in range(len(test_G)):
                if test_G[i] is G_np or np.array_equal(test_G[i], G_np):
                    idx = i
                    break
            assert idx is not None, "could not match test sample for NTN side-info"
        G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
        link = torch.from_numpy(test_link[idx][None]).to(device)
        elev = torch.from_numpy(test_elev[idx][None]).to(device)
        dop = torch.from_numpy(test_dop[idx][None]).to(device)
        with torch.no_grad():
            P = torch.sigmoid(model(G_t, link, elev, dop))[0].cpu().numpy()
        return greedy_project_one(P, G_np)

    def _model_no_ntn(G_np: np.ndarray) -> np.ndarray:
        zero_link = torch.full((1, sc["K"], sc["N"]),
                               LINK_TYPE_TO_ID["RICIAN"], dtype=torch.long, device=device)
        zero = torch.zeros((1, sc["K"], sc["N"]), dtype=torch.float32, device=device)
        G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
        with torch.no_grad():
            P = torch.sigmoid(model(G_t, zero_link, zero, zero))[0].cpu().numpy()
        return greedy_project_one(P, G_np)

    # ---------------- evaluation -------------------------------------------
    noma_cfg = NomaConfig()
    methods = [
        ("Random", lambda G: random_pairing(G, noma_cfg, rng=np.random.default_rng(0))[0]),
        ("Channel-Gap", lambda G: channel_gap_pairing(G, noma_cfg)[0]),
        ("Local-Search", lambda G: local_search_pairing(G, noma_cfg)[0]),
        ("Transformer (ours, no NTN side-info)", _model_no_ntn),
        ("Transformer (ours, with NTN tokens)", _model_with_ntn),
    ]
    results: list[EvalResult] = []
    for name, fn in methods:
        print(f"  -> {name}")
        r = evaluate_method(
            method=fn, method_name=name,
            channel=channel, K=sc["K"], N=sc["N"], n_samples=len(test),
            noma_cfg=noma_cfg, seed=dc["seed"] + 100,
            G_dataset=test_G,
        )
        results.append(r)
    fill_relative_to_local_search(results)

    print("\n=== final test results (all metrics filled) ===")
    print(format_table(results))

    # ---------------- save -------------------------------------------------
    metrics_dir = Path(cfg["eval"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "eval_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].to_row().keys()))
        w.writeheader()
        for r in results:
            w.writerow(r.to_row())
    print(f"\n[eval] overwritten {csv_path}")
    md_path = metrics_dir / "eval_table.md"
    md_path.write_text(format_table(results) + "\n")
    print(f"[eval] overwritten {md_path}")


if __name__ == "__main__":
    main()
