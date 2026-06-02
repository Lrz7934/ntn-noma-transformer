"""Fixed-alpha sweep for NOMA power split.

Scans alpha_strong in [0.05, 0.45] and evaluates how sum-rate, SIC failure,
weak/strong rates, and fairness change. This is pure evaluation; no training.

Outputs:
  outputs/alpha_sweep/alpha_sweep.csv
  outputs/alpha_sweep/alpha_sweep_summary.md
  outputs/alpha_sweep/fig_alpha_sweep.png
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.baselines import channel_gap_pairing, local_search_from_warmstart, local_search_pairing
from src.channels import NTNChannelMix, RicianChannel, SGChannel, SUChannel, UGChannel
from src.data import GenConfig, NomaDataset, NomaSampleGenerator
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one
from src.utils.metrics import NomaConfig, is_sic_safe
from src.utils.seed import get_device, set_seed

CHANNEL_REGISTRY = {
    "rician": RicianChannel,
    "sg": SGChannel,
    "su": SUChannel,
    "ug": UGChannel,
    "ntn_mix": NTNChannelMix,
}

ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "configs/demo.yaml"
CKPT_PATH = ROOT / "outputs/checkpoints/demo/last.pt"
OUT_DIR = ROOT / "outputs/alpha_sweep"
CSV_PATH = OUT_DIR / "alpha_sweep.csv"
MD_PATH = OUT_DIR / "alpha_sweep_summary.md"
FIG_PATH = OUT_DIR / "fig_alpha_sweep.png"

ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
RMIN_WEAK = 0.50  # only for a diagnostic weak-user outage curve


def _log(msg: str) -> None:
    print(f"[alpha-sweep {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pair_rates(G: np.ndarray, pairs: np.ndarray, alpha_s: float, cfg: NomaConfig) -> dict:
    """Return aggregate rate/fairness diagnostics for one sample."""
    K, N = G.shape
    alpha_w = 1.0 - alpha_s
    rates = []
    strong_rates = []
    weak_rates = []
    sic_fail = 0
    empty = 0

    for n in range(N):
        i, j = pairs[n]
        if i < 0 or j < 0 or i == j:
            empty += 1
            rates.append(0.0)
            strong_rates.append(0.0)
            weak_rates.append(0.0)
            continue
        g_i, g_j = float(G[i, n]), float(G[j, n])
        if g_i < g_j:
            i, j = j, i
            g_i, g_j = g_j, g_i
        if not bool(is_sic_safe(g_i, g_j, cfg)):
            sic_fail += 1
            rates.append(0.0)
            strong_rates.append(0.0)
            weak_rates.append(0.0)
            continue
        r_s = float(np.log2(1.0 + alpha_s * cfg.PT * g_i))
        denom = 1.0 + alpha_s * cfg.PT * g_j
        r_w = float(np.log2(1.0 + (alpha_w * cfg.PT * g_j) / max(denom, 1e-30)))
        strong_rates.append(r_s)
        weak_rates.append(r_w)
        rates.append(r_s + r_w)

    sr = float(np.sum(rates) / max(N, 1))
    rs = np.asarray(strong_rates, dtype=np.float64)
    rw = np.asarray(weak_rates, dtype=np.float64)
    user_pair_rates = np.concatenate([rs, rw])
    denom = float(user_pair_rates.size) * float(np.sum(user_pair_rates ** 2))
    jain = float((np.sum(user_pair_rates) ** 2) / denom) if denom > 0 else 0.0
    return {
        "sum_rate": sr,
        "strong_rate_mean": float(np.mean(rs)),
        "weak_rate_mean": float(np.mean(rw)),
        "weak_rate_p5": float(np.percentile(rw, 5)),
        "weak_outage_rmin": float(np.mean(rw < RMIN_WEAK)),
        "jain_pair_fairness": jain,
        "sic_fail_rate": float(sic_fail / max(N, 1)),
        "empty_rate": float(empty / max(N, 1)),
    }


def _summarize(method: str, alpha: float, vals: list[dict], ms_per_sample: float) -> dict:
    out = {"method": method, "alpha_strong": alpha, "alpha_weak": 1.0 - alpha}
    keys = vals[0].keys()
    for k in keys:
        arr = np.asarray([v[k] for v in vals], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(arr))
        out[f"{k}_std"] = float(np.std(arr))
    out["ms_per_sample"] = ms_per_sample
    return out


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

    _log("rebuilding same demo test set ...")
    # Keep the same seed convention as prior evaluation: train/val are materialised
    # first so the test seed matches existing scripts.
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

    # Precompute pairings that do not depend on scanned alpha.
    _log("precomputing baseline pairings (fixed alpha=0.25) ...")
    base_cfg = NomaConfig(alpha_strong=0.25, alpha_weak=0.75)
    ls_fixed_pairs = []
    cg_pairs = []
    model_pairs = []
    model_ls1_pairs = []

    t_ls = []
    t_cg = []
    t_model = []
    t_model_ls1 = []

    with torch.no_grad():
        for i, G_np in enumerate(test_G):
            t0 = time.perf_counter()
            p_cg, _ = channel_gap_pairing(G_np, base_cfg)
            t_cg.append((time.perf_counter() - t0) * 1000.0)
            cg_pairs.append(p_cg)

            t0 = time.perf_counter()
            p_ls, _ = local_search_pairing(G_np, base_cfg)
            t_ls.append((time.perf_counter() - t0) * 1000.0)
            ls_fixed_pairs.append(p_ls)

            G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
            link_t = torch.from_numpy(test_link[i][None]).to(device)
            elev_t = torch.from_numpy(test_elev[i][None]).to(device)
            dop_t = torch.from_numpy(test_dop[i][None]).to(device)
            t0 = time.perf_counter()
            prob = torch.sigmoid(model(G_t, link_t, elev_t, dop_t))[0].cpu().numpy()
            p_m = greedy_project_one(prob, G_np)
            tm = (time.perf_counter() - t0) * 1000.0
            t_model.append(tm)
            model_pairs.append(p_m)

            t0 = time.perf_counter()
            p_m1, _ = local_search_from_warmstart(G_np, p_m, base_cfg, max_passes=1)
            t_model_ls1.append(tm + (time.perf_counter() - t0) * 1000.0)
            model_ls1_pairs.append(p_m1)

    rows = []
    fixed_methods = [
        ("Channel-Gap fixed pairs", cg_pairs, float(np.mean(t_cg))),
        ("LS fixed pairs", ls_fixed_pairs, float(np.mean(t_ls))),
        ("Transformer fixed pairs", model_pairs, float(np.mean(t_model))),
        ("Transformer+LS1 fixed pairs", model_ls1_pairs, float(np.mean(t_model_ls1))),
    ]

    _log("evaluating fixed-pair alpha sweep ...")
    for alpha in ALPHAS:
        cfg_alpha = NomaConfig(alpha_strong=alpha, alpha_weak=1.0 - alpha)
        for method, pair_list, ms in fixed_methods:
            vals = [_pair_rates(test_G[i], pair_list[i], alpha, cfg_alpha) for i in range(n_test)]
            rows.append(_summarize(method, alpha, vals, ms))

    _log("evaluating LS re-optimized for each alpha ...")
    for alpha in ALPHAS:
        cfg_alpha = NomaConfig(alpha_strong=alpha, alpha_weak=1.0 - alpha)
        vals = []
        times = []
        for G_np in test_G:
            t0 = time.perf_counter()
            pairs, _ = local_search_pairing(G_np, cfg_alpha)
            times.append((time.perf_counter() - t0) * 1000.0)
            vals.append(_pair_rates(G_np, pairs, alpha, cfg_alpha))
        rows.append(_summarize("LS reopt pairs", alpha, vals, float(np.mean(times))))
        _log(f"  alpha={alpha:.2f}: LS-reopt sum_rate={rows[-1]['sum_rate_mean']:.3f}, weak={rows[-1]['weak_rate_mean_mean']:.3f}")

    # Save CSV.
    fieldnames = list(rows[0].keys())
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Plot: keep it readable, focus on LS fixed/reopt + Transformer+LS1.
    plot_methods = ["LS fixed pairs", "LS reopt pairs", "Transformer+LS1 fixed pairs", "Transformer fixed pairs"]
    colors = {
        "LS fixed pairs": "#2E7D32",
        "LS reopt pairs": "#1B5E20",
        "Transformer+LS1 fixed pairs": "#1565C0",
        "Transformer fixed pairs": "#C62828",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("sum_rate_mean", "Average sum-rate", "higher = better"),
        ("weak_rate_mean_mean", "Weak-user mean rate", "higher = better"),
        ("weak_rate_p5_mean", "Weak-user 5th percentile rate", "higher = better"),
        ("jain_pair_fairness_mean", "Pair-level Jain fairness", "higher = fairer"),
    ]
    for ax, (key, title, subtitle) in zip(axes.ravel(), panels):
        for m in plot_methods:
            xs = [r["alpha_strong"] for r in rows if r["method"] == m]
            ys = [r[key] for r in rows if r["method"] == m]
            ax.plot(xs, ys, marker="o", linewidth=2, label=m, color=colors[m])
        ax.axvline(0.25, color="#555", linestyle="--", linewidth=1, alpha=0.6)
        ax.text(0.252, ax.get_ylim()[0], "0.25", color="#555", fontsize=9, va="bottom")
        ax.set_xlabel(r"$\alpha_{strong}$")
        ax.set_title(f"{title}\n({subtitle})")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Fixed alpha sweep: power split sensitivity", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_PATH, dpi=150)

    # Markdown summary.
    def _best(method: str, key: str, maximize: bool = True) -> dict:
        subset = [r for r in rows if r["method"] == method]
        return max(subset, key=lambda r: r[key]) if maximize else min(subset, key=lambda r: r[key])

    ls25 = next(r for r in rows if r["method"] == "LS fixed pairs" and abs(r["alpha_strong"] - 0.25) < 1e-9)
    lines = []
    lines.append("# Alpha sweep summary\n\n")
    lines.append(f"Samples: {n_test}; K={K}, N={N}; channel={sc['channel']}; Rmin diagnostic={RMIN_WEAK}\n\n")
    lines.append("## Key rows\n\n")
    lines.append("| method | alpha_s | sum-rate | weak mean | weak p5 | Jain | SIC fail | ms/sample |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    key_rows = [
        ls25,
        _best("LS fixed pairs", "sum_rate_mean"),
        _best("LS reopt pairs", "sum_rate_mean"),
        _best("Transformer+LS1 fixed pairs", "sum_rate_mean"),
    ]
    seen = set()
    for r in key_rows:
        uid = (r["method"], r["alpha_strong"])
        if uid in seen:
            continue
        seen.add(uid)
        lines.append(
            f"| {r['method']} | {r['alpha_strong']:.2f} | {r['sum_rate_mean']:.3f} | "
            f"{r['weak_rate_mean_mean']:.3f} | {r['weak_rate_p5_mean']:.3f} | "
            f"{r['jain_pair_fairness_mean']:.3f} | {r['sic_fail_rate_mean']:.3f} | "
            f"{r['ms_per_sample']:.3f} |\n"
        )
    lines.append("\n## Files\n\n")
    lines.append(f"- CSV: `{CSV_PATH.relative_to(ROOT)}`\n")
    lines.append(f"- Figure: `{FIG_PATH.relative_to(ROOT)}`\n")
    MD_PATH.write_text("".join(lines))

    _log(f"saved CSV -> {CSV_PATH}")
    _log(f"saved MD  -> {MD_PATH}")
    _log(f"saved fig -> {FIG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
