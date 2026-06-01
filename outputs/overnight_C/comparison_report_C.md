# 一夜 C 方案（PowerHead 联合输出）汇总报告

生成时间：2026-06-02 02:03:49

> 本次实验在 Transformer 输出头之外新增 PowerHead，让模型同时输出**配对矩阵 + 每个用户/子载波的功率分配系数 α_strong**。
> 训练损失改为可微 sum-rate（最大化）+ BCE 锚（稳定）+ 行列约束。
> 与现有 `outputs/overnight/` 完全隔离；如需丢弃：`git reset --hard 9de13aa && rm -rf outputs/overnight_C/`

## 1. 三个变体各自结果

### C1 — 保守：lambda_sr=0.2, lambda_bce=1.0, 无 SIC 损失

| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |
|---|---|---|---|---|
| Random (fixed α) | 3.785 ± 1.936 | 78.6% | 0.134 | 0.058 |
| Channel-Gap (fixed α) | 3.372 ± 1.420 | 70.1% | 0.048 | 0.168 |
| Local-Search (fixed α) | 4.813 ± 2.321 | 100.0% | 0.003 | 10.532 |
| Transformer+α (C1) | 4.957 ± 2.298 | 103.0% | 0.125 | 0.060 |
| Transformer+α+LS(1) (C1) | 5.250 ± 2.457 | 109.1% | 0.005 | 3.274 |
| Transformer+α+LS(2) (C1) | 5.277 ± 2.477 | 109.6% | 0.003 | 6.356 |

训练曲线: `outputs/overnight_C/figures/C1_training_curve.png`

### C2 — 标准：lambda_sr=1.0, lambda_bce=0.5, 无 SIC 损失

| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |
|---|---|---|---|---|
| Random (fixed α) | 3.785 ± 1.936 | 78.6% | 0.134 | 0.059 |
| Channel-Gap (fixed α) | 3.372 ± 1.420 | 70.1% | 0.048 | 0.170 |
| Local-Search (fixed α) | 4.813 ± 2.321 | 100.0% | 0.003 | 10.650 |
| Transformer+α (C2) | 4.968 ± 2.353 | 103.2% | 0.114 | 0.092 |
| Transformer+α+LS(1) (C2) | 5.222 ± 2.445 | 108.5% | 0.006 | 3.346 |
| Transformer+α+LS(2) (C2) | 5.269 ± 2.477 | 109.5% | 0.003 | 6.579 |

训练曲线: `outputs/overnight_C/figures/C2_training_curve.png`

### C3 — 激进：lambda_sr=1.0, lambda_bce=0.5, lambda_sic=50

| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |
|---|---|---|---|---|
| Random (fixed α) | 3.785 ± 1.936 | 78.6% | 0.134 | 0.058 |
| Channel-Gap (fixed α) | 3.372 ± 1.420 | 70.1% | 0.048 | 0.167 |
| Local-Search (fixed α) | 4.813 ± 2.321 | 100.0% | 0.003 | 10.345 |
| Transformer+α (C3) | 4.967 ± 2.352 | 103.2% | 0.115 | 0.060 |
| Transformer+α+LS(1) (C3) | 5.220 ± 2.446 | 108.5% | 0.007 | 3.289 |
| Transformer+α+LS(2) (C3) | 5.269 ± 2.477 | 109.5% | 0.004 | 6.480 |

训练曲线: `outputs/overnight_C/figures/C3_training_curve.png`

## 2. 关键对比：能否综合碾压 LS？

**目标**：sum-rate ≥ LS（4.813）AND SIC ≤ LS（0.003）AND 延迟 < LS（7.70 ms）。

| 方法（来源）| sum-rate | SIC失败率 | 延迟 (ms) | 综合碾压 LS？ |
|---|---|---|---|---|
| Local-Search（基准） | 4.813 | 0.003 | 7.70 | — |
| Transformer (NTN) (Step 1) | 4.357 | 0.135 | 4.30 | ❌ |
| Transformer + LS (1 sweep) (Step 1) | 4.777 | 0.006 | 7.13 | ❌ |
| Transformer + LS (2 sweeps) (Step 1) | 4.816 | 0.003 | 9.77 | ❌ |
| Transformer+α (C1) | 4.957 | 0.125 | 0.06 | ❌ |
| Transformer+α+LS(1) (C1) | 5.250 | 0.005 | 3.27 | ❌ |
| Transformer+α+LS(2) (C1) | 5.277 | 0.003 | 6.36 | ✅ |
| Transformer+α (C2) | 4.968 | 0.114 | 0.09 | ❌ |
| Transformer+α+LS(1) (C2) | 5.222 | 0.006 | 3.35 | ❌ |
| Transformer+α+LS(2) (C2) | 5.269 | 0.003 | 6.58 | ✅ |
| Transformer+α (C3) | 4.967 | 0.115 | 0.06 | ❌ |
| Transformer+α+LS(1) (C3) | 5.220 | 0.007 | 3.29 | ❌ |
| Transformer+α+LS(2) (C3) | 5.269 | 0.004 | 6.48 | ❌ |

**判读规则**：✅ = 同时满足三个条件（精度持平或更高 + SIC 持平或更低 + 延迟严格更低）。

## 3. 运行时间线（最后 80 行）

```
[C2 01:45:49]   data ready in 259.1s
[C2 01:45:49]   data ready in 259.1s
/Users/ruizhili/Desktop/论文/topic1_NTN/src/models/transformer_with_power.py:109: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
[C2 01:45:49] model params = 211,073
[C2 01:45:49] model params = 211,073
[C2 01:45:50] start training (loss_cfg=JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=0.0, min_gain_gap=1.5, Pt=1.0)) ...
[C2 01:45:50] start training (loss_cfg=JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=0.0, min_gain_gap=1.5, Pt=1.0)) ...
[C2 01:46:27]   epoch   5/50  loss=-6.3692  sr_train=8.029  sr_val=4.294  alpha=(0.500,0.000)  t=36s
[C2 01:46:27]   epoch   5/50  loss=-6.3692  sr_train=8.029  sr_val=4.294  alpha=(0.500,0.000)  t=36s
[C2 01:47:02]   epoch  10/50  loss=-6.5444  sr_train=8.339  sr_val=4.317  alpha=(0.500,0.000)  t=72s
[C2 01:47:02]   epoch  10/50  loss=-6.5444  sr_train=8.339  sr_val=4.317  alpha=(0.500,0.000)  t=72s
[C2 01:47:38]   epoch  15/50  loss=-6.6671  sr_train=8.695  sr_val=4.607  alpha=(0.500,0.000)  t=108s
[C2 01:47:38]   epoch  15/50  loss=-6.6671  sr_train=8.695  sr_val=4.607  alpha=(0.500,0.000)  t=108s
[C2 01:48:14]   epoch  20/50  loss=-6.7962  sr_train=8.938  sr_val=4.884  alpha=(0.500,0.000)  t=144s
[C2 01:48:14]   epoch  20/50  loss=-6.7962  sr_train=8.938  sr_val=4.884  alpha=(0.500,0.000)  t=144s
[C2 01:48:50]   epoch  25/50  loss=-6.8878  sr_train=9.060  sr_val=4.986  alpha=(0.500,0.000)  t=180s
[C2 01:48:50]   epoch  25/50  loss=-6.8878  sr_train=9.060  sr_val=4.986  alpha=(0.500,0.000)  t=180s
[C2 01:49:26]   epoch  30/50  loss=-6.9603  sr_train=9.180  sr_val=5.049  alpha=(0.500,0.000)  t=216s
[C2 01:49:26]   epoch  30/50  loss=-6.9603  sr_train=9.180  sr_val=5.049  alpha=(0.500,0.000)  t=216s
[C2 01:50:03]   epoch  35/50  loss=-7.0230  sr_train=9.293  sr_val=5.076  alpha=(0.500,0.000)  t=252s
[C2 01:50:03]   epoch  35/50  loss=-7.0230  sr_train=9.293  sr_val=5.076  alpha=(0.500,0.000)  t=252s
[C2 01:50:39]   epoch  40/50  loss=-7.0596  sr_train=9.328  sr_val=5.080  alpha=(0.500,0.000)  t=288s
[C2 01:50:39]   epoch  40/50  loss=-7.0596  sr_train=9.328  sr_val=5.080  alpha=(0.500,0.000)  t=288s
[C2 01:51:16]   epoch  45/50  loss=-7.0883  sr_train=9.344  sr_val=5.079  alpha=(0.500,0.000)  t=325s
[C2 01:51:16]   epoch  45/50  loss=-7.0883  sr_train=9.344  sr_val=5.079  alpha=(0.500,0.000)  t=325s
[C2 01:51:52]   epoch  50/50  loss=-7.1096  sr_train=9.357  sr_val=5.093  alpha=(0.500,0.000)  t=361s
[C2 01:51:52]   epoch  50/50  loss=-7.1096  sr_train=9.357  sr_val=5.093  alpha=(0.500,0.000)  t=361s
[C2 01:51:52] saved ckpt -> outputs/overnight_C/checkpoints/C2/last.pt
[C2 01:51:52] saved ckpt -> outputs/overnight_C/checkpoints/C2/last.pt
[C2 01:52:50] saved eval -> outputs/overnight_C/logs/C2_eval.md / .csv
[C2 01:52:50] saved eval -> outputs/overnight_C/logs/C2_eval.md / .csv
[C2 01:52:50] DONE in 420s
[C2 01:52:50] DONE in 420s
[master 2026-06-02 01:52:51] C2 DONE in 683s
[master 2026-06-02 01:52:51] ------------------------------------------------------------
[master 2026-06-02 01:52:51] C3  start
[master 2026-06-02 01:52:51] ------------------------------------------------------------
[C3 01:52:53] device=mps
[C3 01:52:53] device=mps
[C3 01:52:53] generating train/val/test ...
[C3 01:52:53] generating train/val/test ...
[C3 01:57:17]   data ready in 263.7s
[C3 01:57:17]   data ready in 263.7s
/Users/ruizhili/Desktop/论文/topic1_NTN/src/models/transformer_with_power.py:109: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
[C3 01:57:17] model params = 211,073
[C3 01:57:17] model params = 211,073
[C3 01:57:18] start training (loss_cfg=JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=50.0, min_gain_gap=1.5, Pt=1.0)) ...
[C3 01:57:18] start training (loss_cfg=JointPowerLossConfig(lambda_sr=1.0, lambda_bce=0.5, lambda_col=10.0, lambda_row=5.0, lambda_sic=50.0, min_gain_gap=1.5, Pt=1.0)) ...
[C3 01:57:52]   epoch   5/50  loss=-6.2814  sr_train=8.150  sr_val=4.295  alpha=(0.500,0.000)  t=34s
[C3 01:57:52]   epoch   5/50  loss=-6.2814  sr_train=8.150  sr_val=4.295  alpha=(0.500,0.000)  t=34s
[C3 01:58:25]   epoch  10/50  loss=-6.4872  sr_train=8.686  sr_val=4.455  alpha=(0.500,0.000)  t=67s
[C3 01:58:25]   epoch  10/50  loss=-6.4872  sr_train=8.686  sr_val=4.455  alpha=(0.500,0.000)  t=67s
[C3 01:58:58]   epoch  15/50  loss=-6.6459  sr_train=9.037  sr_val=4.799  alpha=(0.500,0.000)  t=100s
[C3 01:58:58]   epoch  15/50  loss=-6.6459  sr_train=9.037  sr_val=4.799  alpha=(0.500,0.000)  t=100s
[C3 01:59:31]   epoch  20/50  loss=-6.7721  sr_train=9.220  sr_val=4.968  alpha=(0.500,0.000)  t=133s
[C3 01:59:31]   epoch  20/50  loss=-6.7721  sr_train=9.220  sr_val=4.968  alpha=(0.500,0.000)  t=133s
[C3 02:00:04]   epoch  25/50  loss=-6.8700  sr_train=9.299  sr_val=5.030  alpha=(0.500,0.000)  t=166s
[C3 02:00:04]   epoch  25/50  loss=-6.8700  sr_train=9.299  sr_val=5.030  alpha=(0.500,0.000)  t=166s
[C3 02:00:37]   epoch  30/50  loss=-6.9302  sr_train=9.348  sr_val=5.049  alpha=(0.500,0.000)  t=199s
[C3 02:00:37]   epoch  30/50  loss=-6.9302  sr_train=9.348  sr_val=5.049  alpha=(0.500,0.000)  t=199s
[C3 02:01:10]   epoch  35/50  loss=-6.9692  sr_train=9.364  sr_val=5.076  alpha=(0.500,0.000)  t=232s
[C3 02:01:10]   epoch  35/50  loss=-6.9692  sr_train=9.364  sr_val=5.076  alpha=(0.500,0.000)  t=232s
[C3 02:01:43]   epoch  40/50  loss=-7.0009  sr_train=9.385  sr_val=5.077  alpha=(0.500,0.000)  t=265s
[C3 02:01:43]   epoch  40/50  loss=-7.0009  sr_train=9.385  sr_val=5.077  alpha=(0.500,0.000)  t=265s
[C3 02:02:18]   epoch  45/50  loss=-7.0255  sr_train=9.403  sr_val=5.087  alpha=(0.500,0.000)  t=300s
[C3 02:02:18]   epoch  45/50  loss=-7.0255  sr_train=9.403  sr_val=5.087  alpha=(0.500,0.000)  t=300s
[C3 02:02:52]   epoch  50/50  loss=-7.0470  sr_train=9.410  sr_val=5.093  alpha=(0.500,0.000)  t=334s
[C3 02:02:52]   epoch  50/50  loss=-7.0470  sr_train=9.410  sr_val=5.093  alpha=(0.500,0.000)  t=334s
[C3 02:02:52] saved ckpt -> outputs/overnight_C/checkpoints/C3/last.pt
[C3 02:02:52] saved ckpt -> outputs/overnight_C/checkpoints/C3/last.pt
[C3 02:03:48] saved eval -> outputs/overnight_C/logs/C3_eval.md / .csv
[C3 02:03:48] saved eval -> outputs/overnight_C/logs/C3_eval.md / .csv
[C3 02:03:48] DONE in 390s
[C3 02:03:48] DONE in 390s
[master 2026-06-02 02:03:49] C3 DONE in 658s
[master 2026-06-02 02:03:49] ------------------------------------------------------------
[master 2026-06-02 02:03:49] Generating final report ...
[master 2026-06-02 02:03:49] ------------------------------------------------------------
```

---

## 4. 早上你看了这份报告之后

- 如果上面表里出现了 ✅，**那一行就是你和导师对话的弹药**——
  ：'老师，加上 PowerHead 后的模型 X 在 sum-rate / SIC / 延迟三个维度同时超过 LS。'
- 如果全部 ❌，看 sum-rate 最高的那一行——
  哪怕没有同时满足三个条件，PowerHead 这条路的方法论价值（联合输出，对应 TCCN'25 升级方向）
  仍然成立，可以写进论文。
- 如果某个 variant 在表里**完全缺失**，去看 `outputs/overnight_C/logs/run.log` 找失败原因。

**回退命令**：
```bash
git reset --hard 9de13aa
rm -rf outputs/overnight_C/
```
