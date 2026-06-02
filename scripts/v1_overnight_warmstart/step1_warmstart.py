"""Overnight Step 1: Transformer -> Local-Search warm-start evaluation.

Loads the existing demo checkpoint and evaluates 6 methods on the SAME test
set used by README §7.2, adding two new rows:

  * "Transformer + LS (1 sweep)"
  * "Transformer + LS (2 sweeps)"

Writes:
  outputs/overnight/logs/step1_warmstart_eval.md
  outputs/overnight/logs/step1_warmstart_eval.csv
  outputs/overnight/figures/fig_warmstart_bar.png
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
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.baselines import (
    channel_gap_pairing,
    local_search_from_warmstart,
    local_search_pairing,
    random_pairing,
)
from src.channels import (
    LINK_TYPE_TO_ID,
    NTNChannelMix,
    RicianChannel,
    SGChannel,
    SUChannel,
    UGChannel,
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

CONFIG_PATH = "configs/demo.yaml"
CKPT_PATH = "outputs/checkpoints/demo/last.pt"
OUT_DIR = Path("outputs/overnight")
LOG_PATH = OUT_DIR / "logs" / "step1_warmstart_eval"
FIG_PATH = OUT_DIR / "figures" / "fig_warmstart_bar.png"


def _log(msg: str) -> None:
    line = f"[step1 {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "logs" / "run.log", "a") as f:
        f.write(line + "\n")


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
        channel = CHANNEL_REGISTRY[sc["channel"].lower()]()
        gen = NomaSampleGenerator(
            channel, GenConfig(K=sc["K"], N=sc["N"], label_max_passes=dc["label_max_passes"])
        )

        _log("rebuilding test set ...")
        _train = NomaDataset(gen, n_samples=dc["n_train"], seed=dc["seed"])
        _val = NomaDataset(gen, n_samples=dc["n_val"], seed=dc["seed"] + 1)
        test = NomaDataset(gen, n_samples=dc["n_test"], seed=dc["seed"] + 2)

        test_G = np.stack([it.features["G"].numpy().astype(np.float64) for it in test._items])
        test_link = np.stack([it.features["link_type"].numpy() for it in test._items])
        test_elev = np.stack([it.features["elev_angle"].numpy() for it in test._items])
        test_dop = np.stack([it.features["doppler"].numpy() for it in test._items])
        g_id_to_idx = {id(test_G[i]): i for i in range(len(test_G))}
        _log(f"test set: {len(test_G)} samples")

        # ---------- load checkpoint -----------------------------------------
        _log(f"loading {CKPT_PATH}")
        state = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        model_cfg = TransformerFixedConfig(**state["model_cfg"])
        model = TransformerFixed(model_cfg).to(device)
        model.load_state_dict(state["model_state"])
        model.eval()

        # ---------- model wrappers ------------------------------------------
        def _model_pairs(G_np: np.ndarray) -> np.ndarray:
            idx = g_id_to_idx.get(id(G_np))
            if idx is None:
                for i in range(len(test_G)):
                    if test_G[i] is G_np or np.array_equal(test_G[i], G_np):
                        idx = i
                        break
            G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
            link = torch.from_numpy(test_link[idx][None]).to(device)
            elev = torch.from_numpy(test_elev[idx][None]).to(device)
            dop = torch.from_numpy(test_dop[idx][None]).to(device)
            with torch.no_grad():
                P = torch.sigmoid(model(G_t, link, elev, dop))[0].cpu().numpy()
            return greedy_project_one(P, G_np)

        def _model_plus_ls(G_np: np.ndarray, *, max_passes: int) -> np.ndarray:
            init = _model_pairs(G_np)
            pairs, _ = local_search_from_warmstart(
                G_np, init, noma_cfg=NomaConfig(), max_passes=max_passes,
            )
            return pairs

        noma_cfg = NomaConfig()
        methods = [
            ("Random", lambda G: random_pairing(G, noma_cfg, rng=np.random.default_rng(0))[0]),
            ("Channel-Gap", lambda G: channel_gap_pairing(G, noma_cfg)[0]),
            ("Local-Search", lambda G: local_search_pairing(G, noma_cfg)[0]),
            ("Transformer (NTN)", _model_pairs),
            ("Transformer + LS (1 sweep)", lambda G: _model_plus_ls(G, max_passes=1)),
            ("Transformer + LS (2 sweeps)", lambda G: _model_plus_ls(G, max_passes=2)),
        ]

        results: list[EvalResult] = []
        for name, fn in methods:
            _log(f"  evaluating {name} ...")
            t0 = time.time()
            r = evaluate_method(
                method=fn, method_name=name, channel=channel,
                K=sc["K"], N=sc["N"], n_samples=len(test),
                noma_cfg=noma_cfg, seed=dc["seed"] + 100,
                G_dataset=test_G,
            )
            _log(f"    -> sum_rate={r.sum_rate_mean:.3f}  "
                 f"sic_fail={r.sic_fail_rate:.3f}  "
                 f"ms/sample={r.inference_ms_per_sample:.3f}  "
                 f"({time.time()-t0:.1f}s)")
            results.append(r)
        fill_relative_to_local_search(results)

        # ---------- save ----------------------------------------------------
        with open(LOG_PATH.with_suffix(".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].to_row().keys()))
            w.writeheader()
            for r in results:
                w.writerow(r.to_row())
        LOG_PATH.with_suffix(".md").write_text(
            "# Step 1: Transformer -> LS warm-start evaluation\n\n"
            f"Test set: {len(test_G)} samples (same as README §7.2)\n\n"
            + format_table(results) + "\n"
        )
        _log(f"saved -> {LOG_PATH}.md / .csv")

        # ---------- bar chart -----------------------------------------------
        names = [r.method for r in results]
        sums = [r.sum_rate_mean for r in results]
        stds = [r.sum_rate_std for r in results]
        latencies = [r.inference_ms_per_sample for r in results]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        colors = ["#888", "#aaa", "#2E7D32", "#1565C0", "#EF6C00", "#C62828"]
        axes[0].bar(range(len(names)), sums, yerr=stds, color=colors[: len(names)], capsize=4)
        axes[0].set_xticks(range(len(names)))
        axes[0].set_xticklabels(names, rotation=20, ha="right")
        axes[0].set_ylabel("sum-rate (mean ± std)")
        axes[0].set_title("Sum-rate comparison (incl. warm-start)")
        axes[0].grid(axis="y", alpha=0.3)

        axes[1].bar(range(len(names)), latencies, color=colors[: len(names)])
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=20, ha="right")
        axes[1].set_ylabel("latency (ms / sample, log)")
        axes[1].set_yscale("log")
        axes[1].set_title("Inference latency")
        axes[1].grid(axis="y", alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(FIG_PATH, dpi=140)
        _log(f"saved figure -> {FIG_PATH}")
        return 0
    except Exception:
        _log("FAILED:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
