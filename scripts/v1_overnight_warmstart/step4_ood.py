"""Overnight Step 4: OOD evaluation under shifted link-mix proportions.

Loads the existing demo checkpoint (trained on 0.4/0.3/0.3) and evaluates on
fresh test sets generated from shifted link mixes:
  (a) in-distribution        : (0.4, 0.3, 0.3)
  (b) satellite-heavy OOD    : (0.7, 0.2, 0.1)
  (c) UAV-heavy OOD          : (0.1, 0.1, 0.8)

For each distribution we report sum-rate for: Channel-Gap / Local-Search /
Transformer. The interesting metric is the *relative gap* between Transformer
and LS as we shift away from training distribution.

Writes:
  outputs/overnight/logs/step4_ood.csv / .md
  outputs/overnight/figures/fig_ood_bar.png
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.baselines import (
    channel_gap_pairing, local_search_pairing,
)
from src.channels import NTNChannelMix
from src.channels.ntn import NTNMixConfig
from src.data import GenConfig, NomaDataset, NomaSampleGenerator
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one
from src.utils.eval_tools import (
    EvalResult, evaluate_method, fill_relative_to_local_search, format_table,
)
from src.utils.metrics import NomaConfig
from src.utils.seed import get_device, set_seed

OUT_DIR = Path("outputs/overnight")
LOG_CSV = OUT_DIR / "logs" / "step4_ood.csv"
LOG_MD = OUT_DIR / "logs" / "step4_ood.md"
FIG = OUT_DIR / "figures" / "fig_ood_bar.png"

# Use the SIC-aware checkpoint if it exists; otherwise fall back to demo.
PREFERRED_CKPT = OUT_DIR / "checkpoints" / "sic" / "last.pt"
FALLBACK_CKPT = Path("outputs/checkpoints/demo/last.pt")

K, N = 12, 6
SEED = 42
N_TEST = 1000

DISTRIBUTIONS = [
    ("ID (0.4/0.3/0.3)",   {"SG": 0.4, "SU": 0.3, "UG": 0.3}),
    ("OOD SatHeavy (0.7/0.2/0.1)", {"SG": 0.7, "SU": 0.2, "UG": 0.1}),
    ("OOD UAVHeavy (0.1/0.1/0.8)", {"SG": 0.1, "SU": 0.1, "UG": 0.8}),
]


def _log(msg: str) -> None:
    line = f"[step4 {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "logs" / "run.log", "a") as f:
        f.write(line + "\n")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "logs").mkdir(exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)

    try:
        set_seed(SEED)
        device = get_device("mps")

        ckpt_path = PREFERRED_CKPT if PREFERRED_CKPT.exists() else FALLBACK_CKPT
        _log(f"using checkpoint: {ckpt_path}")
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_cfg = TransformerFixedConfig(**state["model_cfg"])
        model = TransformerFixed(model_cfg).to(device)
        model.load_state_dict(state["model_state"])
        model.eval()

        noma_cfg = NomaConfig()
        all_rows = []
        per_dist: dict[str, list[EvalResult]] = {}

        for dist_name, props in DISTRIBUTIONS:
            _log(f"=== distribution: {dist_name} ===")
            try:
                channel = NTNChannelMix(NTNMixConfig(proportions=props))
                gen = NomaSampleGenerator(channel, GenConfig(K=K, N=N, label_max_passes=4))
                _log(f"  generating {N_TEST} test samples ...")
                test = NomaDataset(gen, n_samples=N_TEST, seed=SEED + 999)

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
                    ("Channel-Gap", lambda G: channel_gap_pairing(G, noma_cfg)[0]),
                    ("Local-Search", lambda G: local_search_pairing(G, noma_cfg)[0]),
                    ("Transformer", _model_pairs),
                ]
                results: list[EvalResult] = []
                for name, fn in methods:
                    r = evaluate_method(
                        method=fn, method_name=name, channel=channel,
                        K=K, N=N, n_samples=N_TEST, noma_cfg=noma_cfg,
                        seed=SEED + 100, G_dataset=test_G,
                    )
                    _log(f"    {name}: sum_rate={r.sum_rate_mean:.3f}  "
                         f"sic_fail={r.sic_fail_rate:.3f}")
                    results.append(r)
                fill_relative_to_local_search(results)
                per_dist[dist_name] = results
                for r in results:
                    row = r.to_row()
                    row["distribution"] = dist_name
                    row["proportions"] = str(props)
                    all_rows.append(row)
            except Exception:
                _log(f"  distribution {dist_name} FAILED:\n" + traceback.format_exc())
                continue

        if not all_rows:
            _log("no distribution succeeded; aborting")
            return 1

        with open(LOG_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            for row in all_rows:
                w.writerow(row)
        md_lines = ["# Step 4: OOD evaluation across link-mix distributions", ""]
        for d, results in per_dist.items():
            md_lines.append(f"## {d}")
            md_lines.append(format_table(results))
            md_lines.append("")
        LOG_MD.write_text("\n".join(md_lines) + "\n")
        _log(f"saved -> {LOG_CSV.name} / {LOG_MD.name}")

        # grouped bar
        dists = list(per_dist.keys())
        methods = ["Channel-Gap", "Local-Search", "Transformer"]
        x = np.arange(len(dists))
        width = 0.25
        colors = {"Channel-Gap": "#888", "Local-Search": "#2E7D32", "Transformer": "#C62828"}
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, m in enumerate(methods):
            vals = []
            for d in dists:
                v = next((r.sum_rate_mean for r in per_dist[d] if r.method == m), 0)
                vals.append(v)
            ax.bar(x + (i - 1) * width, vals, width, label=m, color=colors[m])
        ax.set_xticks(x)
        ax.set_xticklabels(dists, rotation=10, ha="right")
        ax.set_ylabel("sum-rate")
        ax.set_title("OOD evaluation across link-mix distributions")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG, dpi=140)
        _log(f"saved figure -> {FIG.name}")
        return 0
    except Exception:
        _log("FAILED:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
