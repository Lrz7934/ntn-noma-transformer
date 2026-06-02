"""Robustness sweep for sic_aware_repair.

Goal: find conditions under which repair FAILS to fully eliminate SIC fails.
If we never find such conditions, that's a red flag (probably a bug).
If we do find them, that confirms the algorithm is honest.

Sweep dimensions:
1. min_gain_gap: 1.5 (default) -> 2.0 -> 3.0 -> 5.0  (harder to satisfy)
2. N (subcarrier count): smaller N -> fewer swap candidates -> harder to fix
3. Channel: NTN-Mix (heterogeneous) vs pure SG (homogeneous)
4. Initial pairing: model output vs deliberately bad pairing

We report, for each setting:
- raw SIC fail (before repair)
- repair SIC fail (after repair) — the key metric
- fraction of samples where repair LEAVES at least one SIC unsafe pair
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml

from src.channels import NTNChannelMix, SGChannel, UGChannel
from src.data import GenConfig, NomaDataset, NomaSampleGenerator
from src.models import TransformerFixed, TransformerFixedConfig
from src.postproc import greedy_project_one, sic_aware_repair
from src.utils.metrics import NomaConfig, assignment_sum_rate
from src.utils.seed import get_device, set_seed


def _sweep_one(
    test_G, test_link, test_elev, test_dop, *,
    init_kind: str,           # "model" | "bad"
    min_gap: float,
    N: int,
    label: str,
    model=None, device=None,
):
    noma_cfg = NomaConfig(min_gain_gap=min_gap)
    n_samples = len(test_G)
    raw_fail_total = 0
    rep_fail_total = 0
    samples_with_remaining_fail = 0

    for i in range(n_samples):
        G_np = test_G[i]
        if init_kind == "model":
            G_t = torch.from_numpy(G_np[None].astype(np.float32)).to(device)
            link_t = torch.from_numpy(test_link[i][None]).to(device)
            elev_t = torch.from_numpy(test_elev[i][None]).to(device)
            dop_t = torch.from_numpy(test_dop[i][None]).to(device)
            with torch.no_grad():
                P = torch.sigmoid(model(G_t, link_t, elev_t, dop_t))[0].cpu().numpy()
            init_pairs = greedy_project_one(P, G_np)
        elif init_kind == "bad":
            # 故意按 user index 顺序两两配对 (0,1)(2,3)... 通常很糟
            init_pairs = np.array([[2 * n, 2 * n + 1] for n in range(N)], dtype=np.int64)
            # 强弱顺序按 G 重排
            for n in range(N):
                a, b = init_pairs[n]
                if G_np[a, n] < G_np[b, n]:
                    init_pairs[n] = (b, a)
        else:
            raise ValueError(init_kind)

        _, raw_info = assignment_sum_rate(G_np, init_pairs, noma_cfg)
        rep_pairs, _ = sic_aware_repair(G_np, init_pairs, noma_cfg, max_passes=2,
                                        allow_rate_drop=True)
        _, rep_info = assignment_sum_rate(G_np, rep_pairs, noma_cfg)

        raw_fail_total += raw_info['sic_fail']
        rep_fail_total += rep_info['sic_fail']
        if rep_info['sic_fail'] > 0:
            samples_with_remaining_fail += 1

    raw_rate = raw_fail_total / (n_samples * N)
    rep_rate = rep_fail_total / (n_samples * N)
    print(f'  [{label}]  raw={raw_rate:.4f}  rep={rep_rate:.4f}  '
          f'partial={samples_with_remaining_fail}/{n_samples}')
    return raw_rate, rep_rate, samples_with_remaining_fail


def main():
    with open('configs/demo.yaml') as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg['data']['seed'])
    device = get_device(cfg['train']['device'])
    K_default = cfg['scenario']['K']
    N_default = cfg['scenario']['N']

    # Load existing model (K=12, N=6) for "model" init kind
    state = torch.load('outputs/checkpoints/demo/last.pt', map_location=device,
                       weights_only=False)
    model = TransformerFixed(TransformerFixedConfig(**state['model_cfg'])).to(device)
    model.load_state_dict(state['model_state'])
    model.eval()

    # ============== Sweep 1: vary min_gain_gap ==============
    # Use same NTN-Mix test set, vary the SIC safety threshold.
    print('\n=== Sweep 1: min_gain_gap (model init, NTN-Mix, K=12 N=6) ===')
    print('  Higher min_gap = stricter SIC condition = harder to repair.')
    channel = NTNChannelMix()
    gen = NomaSampleGenerator(channel, GenConfig(K=K_default, N=N_default,
                                                  label_max_passes=4))
    _ = NomaDataset(gen, n_samples=cfg['data']['n_train'], seed=cfg['data']['seed'])
    _ = NomaDataset(gen, n_samples=cfg['data']['n_val'], seed=cfg['data']['seed'] + 1)
    test = NomaDataset(gen, n_samples=200, seed=cfg['data']['seed'] + 2)
    tG = np.stack([it.features['G'].numpy().astype(np.float64) for it in test._items])
    tL = np.stack([it.features['link_type'].numpy() for it in test._items])
    tE = np.stack([it.features['elev_angle'].numpy() for it in test._items])
    tD = np.stack([it.features['doppler'].numpy() for it in test._items])

    for gap in [1.5, 2.0, 3.0, 5.0, 10.0]:
        _sweep_one(tG, tL, tE, tD, init_kind="model", min_gap=gap, N=N_default,
                   label=f'min_gap={gap}', model=model, device=device)

    # ============== Sweep 2: deliberately bad initial pairing ==============
    print('\n=== Sweep 2: deliberately BAD init (sequential pairing) ===')
    print('  Tests if repair can salvage truly garbage starts.')
    for gap in [1.5, 2.0, 3.0]:
        _sweep_one(tG, tL, tE, tD, init_kind="bad", min_gap=gap, N=N_default,
                   label=f'bad-init, min_gap={gap}', model=model, device=device)

    # ============== Sweep 3: pure SG channel (more homogeneous) ==============
    print('\n=== Sweep 3: pure SG channel (more homogeneous CNR) ===')
    print('  Single-link channel -> all users have similar CNR distribution.')
    sg_channel = SGChannel()
    sg_gen = NomaSampleGenerator(sg_channel, GenConfig(K=K_default, N=N_default,
                                                       label_max_passes=4))
    sg_test = NomaDataset(sg_gen, n_samples=200, seed=cfg['data']['seed'] + 100)
    sgG = np.stack([it.features['G'].numpy().astype(np.float64) for it in sg_test._items])
    sgL = np.stack([it.features['link_type'].numpy() for it in sg_test._items])
    sgE = np.stack([it.features['elev_angle'].numpy() for it in sg_test._items])
    sgD = np.stack([it.features['doppler'].numpy() for it in sg_test._items])
    for gap in [1.5, 2.0, 3.0, 5.0]:
        _sweep_one(sgG, sgL, sgE, sgD, init_kind="bad", min_gap=gap, N=N_default,
                   label=f'SG bad-init, min_gap={gap}', model=None, device=device)

    # ============== Sweep 4: small N (fewer swap candidates) ==============
    print('\n=== Sweep 4: small N=2 (only 1 other subcarrier to swap with) ===')
    K_small, N_small = 4, 2
    small_gen = NomaSampleGenerator(channel, GenConfig(K=K_small, N=N_small,
                                                       label_max_passes=4))
    small_test = NomaDataset(small_gen, n_samples=500, seed=cfg['data']['seed'] + 200)
    sG = np.stack([it.features['G'].numpy().astype(np.float64) for it in small_test._items])
    sL = np.stack([it.features['link_type'].numpy() for it in small_test._items])
    sE = np.stack([it.features['elev_angle'].numpy() for it in small_test._items])
    sD = np.stack([it.features['doppler'].numpy() for it in small_test._items])
    for gap in [1.5, 2.0, 3.0, 5.0]:
        _sweep_one(sG, sL, sE, sD, init_kind="bad", min_gap=gap, N=N_small,
                   label=f'K=4 N=2 bad-init, min_gap={gap}', model=None, device=device)

    print('\n=== Done ===')
    print('Expected pattern:')
    print('  - Sweep 1 with model init: repair should fix nearly everything')
    print('    (NTN-Mix is heterogeneous, plenty of swap candidates).')
    print('  - Sweep 2 with bad init: same — only initial unsafe count differs.')
    print('  - Sweep 3 (pure SG) and high min_gap: should start showing FAILURES,')
    print('    because homogeneous CNR makes it hard to find SIC-safe swaps.')
    print('  - Sweep 4 (N=2): very few swap candidates, should also show failures.')


if __name__ == '__main__':
    main()
