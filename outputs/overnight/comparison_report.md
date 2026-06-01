# 一夜实验汇总报告

生成时间：2026-06-02 01:01:44

> 所有新增结果均与现有 `outputs/logs/demo/eval_table.md` 严格隔离，现有产物完全未被修改。如需丢弃本次实验：`git reset --hard be100b7 && rm -rf outputs/overnight/`

---

## 0. 各步状态汇总

| 步骤 | 内容 | 状态 | 输出 |
|---|---|---|---|
| Step 1 | Transformer → LS warm-start | ✅ 完成 (6 行) | `outputs/overnight/logs/step1_warmstart_eval.csv` |
| Step 2 | Transformer + SIC 可微损失 | ✅ 完成 (4 行) | `outputs/overnight/logs/step2_sic_eval.csv` |
| Step 3 | K=8/12/16 scaling | ✅ 完成 (12 行) | `outputs/overnight/logs/step3_scaling.csv` |
| Step 4 | OOD 链路混合比 | ✅ 完成 (9 行) | `outputs/overnight/logs/step4_ood.csv` |

## 1. Step 1：Transformer → LS 热启动

**关键问题**：把 Transformer 的输出当作 Local-Search 的初始点，能否同时打掉导师的两个质疑（精度低于 LS + 时延不显著低于 LS）？

| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |
|---|---|---|---|---|
| Random | 3.785 ± 1.936 | 78.6% | 0.134 | 0.042 |
| Channel-Gap | 3.372 ± 1.420 | 70.1% | 0.048 | 0.122 |
| Local-Search | 4.813 ± 2.321 | 100.0% | 0.003 | 7.703 |
| Transformer (NTN) | 4.357 ± 2.081 | 90.5% | 0.135 | 4.297 |
| Transformer + LS (1 sweep) | 4.777 ± 2.288 | 99.2% | 0.006 | 7.132 |
| Transformer + LS (2 sweeps) | 4.816 ± 2.319 | 100.0% | 0.003 | 9.773 |

配图：`outputs/overnight/figures/fig_warmstart_bar.png`

## 2. Step 2：Transformer + SIC 可微损失（重训）

**关键问题**：SIC 失败率高（0.135）是否能通过显式损失项压下来？

| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |
|---|---|---|---|---|
| Random | 3.785 ± 1.936 | 78.6% | 0.134 | 0.044 |
| Channel-Gap | 3.372 ± 1.420 | 70.1% | 0.048 | 0.128 |
| Local-Search | 4.813 ± 2.321 | 100.0% | 0.003 | 8.003 |
| Transformer + SIC loss (ours) | 4.364 ± 2.084 | 90.7% | 0.133 | 4.350 |

配图：`outputs/overnight/figures/fig_sic_compare.png`, `outputs/overnight/figures/sic_training_curve.png`

## 3. Step 3：K-scaling（K=8/12/16）

**关键问题**：当 K 增大，LS 的 swap 复杂度 O(N³) 是否真的让Transformer 的时延剪刀差打开？

### K = 8, N = 4

| 方法 | sum-rate | 相对 LS | ms/样本 |
|---|---|---|---|
| Random | 3.885 | 80.9% | 0.032 |
| Channel-Gap | 3.643 | 75.9% | 0.090 |
| Local-Search | 4.803 | 100.0% | 2.072 |
| Transformer | 4.481 | 93.3% | 5.465 |

### K = 12, N = 6

| 方法 | sum-rate | 相对 LS | ms/样本 |
|---|---|---|---|
| Random | 3.785 | 78.6% | 0.043 |
| Channel-Gap | 3.372 | 70.1% | 0.124 |
| Local-Search | 4.813 | 100.0% | 7.826 |
| Transformer | 4.349 | 90.4% | 5.076 |

### K = 16, N = 8

| 方法 | sum-rate | 相对 LS | ms/样本 |
|---|---|---|---|
| Random | 3.929 | 77.0% | 0.055 |
| Channel-Gap | 3.405 | 66.8% | 0.163 |
| Local-Search | 5.101 | 100.0% | 20.558 |
| Transformer | 4.532 | 88.8% | 5.558 |

配图：`outputs/overnight/figures/fig_scaling_sumrate.png`, `outputs/overnight/figures/fig_scaling_latency.png`

## 4. Step 4：OOD 链路混合比泛化

**关键问题**：在卫星偏多 (0.7/0.2/0.1) 或 UAV 偏多 (0.1/0.1/0.8) 的链路分布下，模型相对 LS 的差距如何变化？

### ID (0.4/0.3/0.3)

| 方法 | sum-rate | 相对 LS | SIC失败率 |
|---|---|---|---|
| Channel-Gap | 3.410 | 70.3% | 0.048 |
| Local-Search | 4.848 | 100.0% | 0.004 |
| Transformer | 4.444 | 91.7% | 0.135 |

### OOD SatHeavy (0.7/0.2/0.1)

| 方法 | sum-rate | 相对 LS | SIC失败率 |
|---|---|---|---|
| Channel-Gap | 1.538 | 83.1% | 0.049 |
| Local-Search | 1.852 | 100.0% | 0.003 |
| Transformer | 1.728 | 93.3% | 0.189 |

### OOD UAVHeavy (0.1/0.1/0.8)

| 方法 | sum-rate | 相对 LS | SIC失败率 |
|---|---|---|---|
| Channel-Gap | 7.902 | 71.5% | 0.035 |
| Local-Search | 11.058 | 100.0% | 0.000 |
| Transformer | 9.580 | 86.6% | 0.060 |

配图：`outputs/overnight/figures/fig_ood_bar.png`

## 5. 与现有主结果对照（README §7.2 vs 新跑）

现有主结果（READ ONLY）：

| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |
|---|---|---|---|---|
| Random | 3.785 ± 1.936 | 78.6% | 0.134 | 0.044 |
| Channel-Gap | 3.372 ± 1.420 | 70.1% | 0.048 | 0.122 |
| Local-Search | 4.813 ± 2.321 | 100.0% | 0.003 | 7.639 |
| Transformer (ours, no NTN side-info) | 4.183 ± 1.956 | 86.9% | 0.145 | 2.758 |
| Transformer (ours, with NTN tokens) | 4.357 ± 2.081 | 90.5% | 0.135 | 4.780 |

## 6. 早上行动建议

1. **先看 Step 1 结果**：如果 `Transformer + LS (2 sweeps)` 行的 sum-rate ≥ Local-Search 且 ms/样本 < Local-Search，**这一行就能直接打掉导师两条质疑**，是性价比最高的产出。
2. **看 Step 2 的 SIC 失败率**：如果新模型的 SIC 失败率从 0.135 降到 < 0.05，可以独立成一个论文小节（"NTN-aware Transformer 配合 SIC 软损失"）。
3. **看 Step 3 的 latency 图**：如果在 K=16 处 LS 的延迟显著高于 Transformer，剪刀差打开——这是论文里最有说服力的图之一。
4. **看 Step 4 的 OOD 表**：如果 Transformer 在 OOD 分布上相对 LS 比例没怎么掉，说明 NTN token 学到了结构性先验，可以单独成段。

**回退命令**（不满意所有结果时）：
```bash
git reset --hard be100b7
rm -rf outputs/overnight/
```

## 7. 运行时间线（最后 60 行）

```
[step3 00:59:50]   [K=16] eval Local-Search ...
[step3 00:59:50]   [K=16] eval Local-Search ...
[step3 01:00:32]     [K=16] Local-Search: sum_rate=5.101  ms/sample=20.558
[step3 01:00:32]     [K=16] Local-Search: sum_rate=5.101  ms/sample=20.558
[step3 01:00:32]   [K=16] eval Transformer ...
[step3 01:00:32]   [K=16] eval Transformer ...
[step3 01:00:43]     [K=16] Transformer: sum_rate=4.532  ms/sample=5.558
[step3 01:00:43]     [K=16] Transformer: sum_rate=4.532  ms/sample=5.558
[step3 01:00:43]   K=16 finished in 760s
[step3 01:00:43]   K=16 finished in 760s
[step3 01:00:43] saved -> step3_scaling.csv / step3_scaling.md
[step3 01:00:43] saved -> step3_scaling.csv / step3_scaling.md
[step3 01:00:43] saved figures -> fig_scaling_sumrate.png / fig_scaling_latency.png
[step3 01:00:43] saved figures -> fig_scaling_sumrate.png / fig_scaling_latency.png
[master 2026-06-02 01:00:44] Step 3: scaling DONE in 1448s
[master 2026-06-02 01:00:44] ------------------------------------------------------------
[master 2026-06-02 01:00:44] Step 4: OOD  ->  scripts/overnight_step4_ood.py
[master 2026-06-02 01:00:44] ------------------------------------------------------------
[step4 01:00:45] using checkpoint: outputs/overnight/checkpoints/sic/last.pt
[step4 01:00:45] using checkpoint: outputs/overnight/checkpoints/sic/last.pt
/Users/ruizhili/Desktop/论文/topic1_NTN/src/models/transformer_fixed.py:172: UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True
  self.encoder = nn.TransformerEncoder(layer, num_layers=c.n_layers)
[step4 01:00:45] === distribution: ID (0.4/0.3/0.3) ===
[step4 01:00:45] === distribution: ID (0.4/0.3/0.3) ===
[step4 01:00:45]   generating 1000 test samples ...
[step4 01:00:45]   generating 1000 test samples ...
[step4 01:00:53]     Channel-Gap: sum_rate=3.410  sic_fail=0.048
[step4 01:00:53]     Channel-Gap: sum_rate=3.410  sic_fail=0.048
[step4 01:01:01]     Local-Search: sum_rate=4.848  sic_fail=0.004
[step4 01:01:01]     Local-Search: sum_rate=4.848  sic_fail=0.004
[step4 01:01:05]     Transformer: sum_rate=4.444  sic_fail=0.135
[step4 01:01:05]     Transformer: sum_rate=4.444  sic_fail=0.135
[step4 01:01:05] === distribution: OOD SatHeavy (0.7/0.2/0.1) ===
[step4 01:01:05] === distribution: OOD SatHeavy (0.7/0.2/0.1) ===
[step4 01:01:05]   generating 1000 test samples ...
[step4 01:01:05]   generating 1000 test samples ...
[step4 01:01:13]     Channel-Gap: sum_rate=1.538  sic_fail=0.049
[step4 01:01:13]     Channel-Gap: sum_rate=1.538  sic_fail=0.049
[step4 01:01:20]     Local-Search: sum_rate=1.852  sic_fail=0.003
[step4 01:01:20]     Local-Search: sum_rate=1.852  sic_fail=0.003
[step4 01:01:24]     Transformer: sum_rate=1.728  sic_fail=0.189
[step4 01:01:24]     Transformer: sum_rate=1.728  sic_fail=0.189
[step4 01:01:24] === distribution: OOD UAVHeavy (0.1/0.1/0.8) ===
[step4 01:01:24] === distribution: OOD UAVHeavy (0.1/0.1/0.8) ===
[step4 01:01:24]   generating 1000 test samples ...
[step4 01:01:24]   generating 1000 test samples ...
[step4 01:01:32]     Channel-Gap: sum_rate=7.902  sic_fail=0.035
[step4 01:01:32]     Channel-Gap: sum_rate=7.902  sic_fail=0.035
[step4 01:01:40]     Local-Search: sum_rate=11.058  sic_fail=0.000
[step4 01:01:40]     Local-Search: sum_rate=11.058  sic_fail=0.000
[step4 01:01:44]     Transformer: sum_rate=9.580  sic_fail=0.060
[step4 01:01:44]     Transformer: sum_rate=9.580  sic_fail=0.060
[step4 01:01:44] saved -> step4_ood.csv / step4_ood.md
[step4 01:01:44] saved -> step4_ood.csv / step4_ood.md
[step4 01:01:44] saved figure -> fig_ood_bar.png
[step4 01:01:44] saved figure -> fig_ood_bar.png
[master 2026-06-02 01:01:44] Step 4: OOD DONE in 60s
[master 2026-06-02 01:01:44] ------------------------------------------------------------
[master 2026-06-02 01:01:44] Generating final report ...
[master 2026-06-02 01:01:44] ------------------------------------------------------------
```
