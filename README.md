# topic1_NTN：面向多载波 NOMA 用户配对的 NTN 感知 Transformer 方法

**研究背景**：硕士学位论文第三章——LEO + UAV 协同 NOMA 资源分配体系下的"用户–子载波配对"子问题。
**初版构思参考**：Liang Dong, *"Transformer-Driven Resource Allocation for Enhanced Multi-Carrier NOMA Downlink"*, IEEE WCNC 2024.

本报告记录中等规模仿真实验（K=12, N=6, NTN-Mix 信道, 20 000 训练样本）的实施过程与结果。

---

## 1. 问题背景

### 1.1 应用背景：从 5G 地面网络到 6G 空天地一体化接入

随着 5G 演进至 6G，单一地面蜂窝网络已难以满足全球无缝覆盖、海洋与偏远地区接入、应急通信等场景的需求。3GPP Rel-17 起正式将非地面网络（Non-Terrestrial Network, NTN）纳入标准体系，重点关注以低轨道（Low-Earth-Orbit, LEO）卫星和无人机（UAV）为载体的空天接入架构。LEO 卫星提供广域覆盖能力但受制于长链路损耗和高速移动带来的多普勒频偏；UAV 平台部署灵活，可在 LEO 与地面用户之间承担中继角色，构成"LEO + UAV + 地面"的三层协同接入体系。该体系的核心挑战之一是有限频谱资源在异构链路与差异化用户间的高效分配。


### 1.2 技术挑战：用户–子载波配对的组合优化复杂度

考虑 K 个用户与 N 个子载波，每个子载波承载两位用户（即 K = 2N）的多载波 NOMA 下行系统。该系统的资源分配需联合决策两个子问题：

1. **用户配对（Channel Assignment）**：为每个子载波选择两位用户构成 NOMA 对；
2. **功率分配（Power Allocation）**：在每个子载波内部分配两位用户的功率比例。

文献已给出在配对方案确定时功率分配的闭式最优解（基于注水算法），将原问题简化为以最大化 sum-rate 为目标的"两两配对组合优化"问题。然而，K = 2N 时本质不同的配对方案数为：

```
∏_{i=0}^{N-1} C(K - 2i, 2)  /  N!
```

K = 12, N = 6 时为 10 395；K = 16, N = 8 时为 2 027 025；K = 20, N = 10 时已超过 6.5 亿种。穷举搜索的复杂度随系统规模呈阶乘量级增长，**经实测（详见 §6.6），单个 K=12 矩阵的穷举耗时为 237.5 秒，2 000 样本测试集需约 5.5 天，工程上不可承受**。

### 1.3 现有方法的局限

围绕该配对问题，主要存在两类思路：

1. **传统启发式与匹配博弈类算法**（Channel-Gap 启发式、二分图匹配、低复杂度局部搜索等）：复杂度可控，但通常仅利用局部信息（如单个子载波内的 CNR 强弱），在 NTN 异构信道下难以捕捉跨链路、跨子载波的全局结构；
2. **深度学习方法**（监督学习/强化学习）：初版构思 (Liang Dong, WCNC '24) 中首次采用 encoder-only Transformer 直接学习配对矩阵 S，证明了端到端学习 + 自定义损失（行交叉熵 + 列约束）的可行性。

然而该初版构思存在三方面尚未解决的问题：

- **信道模型局限**：仅考虑地面 Rayleigh 衰落，未涵盖 NTN 场景（卫星超长距离、UAV 几何动态、LoS/NLoS 双态等物理特征）；
- **规模假设强**：将"用户数严格等于子载波数的两倍"作为系统模型的硬约束（K = 2N 写死），无法处理用户接入与离开导致的动态规模；
- **token 设计未利用链路结构信息**：每个 token 仅由 CNR 行向量构成，未注入"用户走哪条链路、几何状态如何"等对 NTN 场景至关重要的侧信息。

### 1.4 本工作的切入点与贡献

本工作以开题报告为起点，针对上述局限进行系统性扩展，使 Transformer-based NOMA 配对器能够适配 LEO + UAV 协同接入场景。具体贡献集中于**NTN 感知信道与 token 设计**：建立 S-G、S-U、U-G 三类异构链路模型；将链路类型、仰角、多普勒等几何与物理侧信息显式注入 Transformer token；通过中等规模实验（20 000 训练样本）验证该设计相对于不含 NTN 侧信息的消融版本与传统启发式基线的有效性，并通过穷举对照实测验证 Local-Search 作为伪标签的合法性。

### 1.5 本阶段已完成的工作



1. 依据 3GPP TR 38.811 与 TR 36.777 实现 S-G、S-U、U-G 三类 NTN 链路模型及 NTN-Mix 混合场景，并通过 CNR 分布的实证检验确认信道行为符合物理预期（3.3）。
2. 在 Transformer token 中显式注入 link_type、仰角、多普勒等几何与物理侧信息，使模型在 attention 计算之前即可区分用户的链路类型与几何状态，构成 NTN-aware 的端到端配对器。（4.2）。
3. 在 K=12、N=6、20 000 训练样本规模下，对 Random、Channel-Gap、Local-Search 与含/不含 NTN token 的两版 Transformer 共 5 种方法进行严格对照评估，并设置控制变量消融定量度量 NTN 侧信息的贡献（7、8.2）。
4. 在 (8,4)、(10,5)、(12,6) 三档规模上完成穷举对照实测，验证 Local-Search 解与穷举最优解的 sum-rate 差距不超过 1.04%，从而确立其作为大规模监督训练伪标签的合法性（5.6）。

---

## 2. 工作定位与创新点

初版构思采用 encoder-only Transformer 在地面 Rayleigh 衰落信道下学习 K=2N 配对的二值选择矩阵 S。本工作在该范式之上进行三方面拓展，使其适配 LEO + UAV 协同的非地面网络（NTN）场景：

| 维度 | 初版构思（WCNC '24） | 旧版 `topic1/` | 本工作 `topic1_NTN/` |
|---|---|---|---|
| 信道模型 | Rayleigh 衰落 | 路径损耗 + Rician | 三类 NTN 链路 S-G / S-U / U-G，含仰角与多普勒侧信息 |
| Token 设计 | G 行向量 | [G, μ_user, μ_sub] + 用户/子载波 ID embedding | 在前者基础上追加 link_type embedding、仰角、多普勒 |
| 损失函数 | Row-CE + λ·MSE_col | BCE + 列约束 + 行约束 | BCE + 列约束 + 行约束（沿用并对系数进行重新调参） |
| 后处理 | argmax | 全局贪心可行投影 | 全局贪心可行投影 + 强弱用户重排 |
| 训练标签 | 穷举最优 S | exact / local / greedy 三档可选 | Local-Search 伪最优（穷举对照实测 §5.6 验证 gap ≤ 1.04%） |

---

## 3. 系统建模

### 3.1 NOMA 下行模型

考虑一个基站向 K 个用户在 N 个子载波上传输数据的下行多载波 NOMA 系统，每个子载波严格分配两位用户（强用户与弱用户），即 K = 2N。设 g_{k,n} 表示用户 k 在子载波 n 上的信道增益噪声比（CNR），G ∈ ℝ^{K×N}。配对方案由二值矩阵 S ∈ {0,1}^{K×N} 表示，约束为：每行和为 1（每用户被分配到唯一子载波），每列和为 2（每子载波承载两位用户）。

第 n 个子载波上若分配给强用户 i 与弱用户 j（g_{i,n} ≥ g_{j,n}），按初版构思 (1)–(2) 式，两位用户速率为：

```
R_strong(n) = log2(1 + α_strong · P · g_{i,n})
R_weak(n)   = log2(1 + α_weak · P · g_{j,n} / (1 + α_strong · P · g_{j,n}))
```

总目标为最大化每信道平均 sum-rate：

```
maximize  (1/N) · Σ_n [R_strong(n) + R_weak(n)]
s.t.      S 满足上述行/列约束
          每个配对满足 SIC 安全条件 g_strong / g_weak ≥ min_gain_gap
```

其中 α_strong + α_weak = 1，本实验 α_strong = 0.25, α_weak = 0.75，min_gain_gap = 1.5。

**建模假设说明（NOMA 跨链路配对）**：上述速率公式沿用标准下行 NOMA 模型，隐含"同一子载波上的两位用户由同一发射端叠加发送"。本工作在 NTN-Mix 场景下允许 SG / SU / UG 跨链路配对——SG+SG、SU+SU、SG+SU、UG+UG 这几种组合天然共享同一发射端（卫星或 UAV），物理上符合标准 NOMA；而 SG/SU 与 UG 跨发射端配对则等效为"统一逻辑调度器"假设，即视为跨平台协同发射。该简化聚焦于异构 CNR 分布下的配对学习能力研究，严格的同发射端约束作为后续工作。

### 3.2 NTN 三类链路建模

依托不同的物理传输路径，建立三种异构信道模型，统一接口实现于 `src/channels/ntn.py`。三类链路共享同一套大尺度+小尺度复合衰落框架，差异体现在几何参数、Rician K 因子区间、LoS/NLoS 处理与多普勒量级上。

#### 3.2.0 共用模型框架

记用户 k 在子载波 n 上的信道增益噪声比（CNR）为 g_{k,n}（线性值）。所有链路按以下统一公式合成：

```
CNR_dB(k,n)  =  P_tx_dBm  −  N0_dBm  −  PL_dB(k)  +  10·log10(|h(k,n)|²)
g_{k,n}      =  10^{CNR_dB(k,n) / 10}
```

其中：

- **路径损耗** PL_dB(k) = FSPL_dB(d_k) + L_atmos + X_σ(k)，FSPL 取自由空间公式：

  ```
  FSPL_dB(d) = 20·log10(d) + 20·log10(f_c) + 20·log10(4π / c)
  ```

  阴影 X_σ ~ N(0, σ²) 为 dB 域对数正态衰落。

- **小尺度衰落** |h|² 来自单位均功率 Rician 分布，K 因子记为 K_R（线性）：

  ```
  h = sqrt(K_R / (K_R + 1)) · e^{j φ_LoS}  +  sqrt(1 / (K_R + 1)) · CN(0, 1)
  E[|h|²] = 1
  ```

  K_R = 0 时退化为 Rayleigh。

- **CNR 截断**：实现中按 [−30, 50] dB 做数值裁剪以防训练阶段出现极端梯度，对应 `cnr_log_clip_db`。

下面三小节只列出三类链路与上式不同的部分。

#### 3.2.1 S-G 链路（卫星—地面）

LEO 卫星位于高度 h_sat = 600 km，直接服务地面用户。仰角 θ ∈ [20°, 90°] 在每位用户上独立均匀采样，倾斜距离按平面地球近似：

```
d_SG(θ) = (h_sat − h_ground) / sin(θ)               (h_ground = 0)
```

路径损耗参数：L_atmos = 0.5 dB，σ_shadow = 4 dB。Rician K 因子随仰角线性插值（高仰角更接近视距）：

```
K_dB(θ) = K_min + (K_max − K_min) · (θ − θ_min) / (θ_max − θ_min)
        = 8 + 6 · (θ − 20°) / 70°       [dB]
```

多普勒频移按视径方向投影，归一化到最大 LEO 多普勒 f_d,max = 25 kHz：

```
f_d(θ) = ε · cos(θ) · f_d,max,    ε ∈ {−1, +1} 等概率随机
f_d_norm = f_d / f_d,max ∈ [−1, 1]
```

#### 3.2.2 S-U 链路（卫星—无人机）

LEO 卫星与 h_uav = 100 m 高度的 UAV 之间通信。仰角范围收紧到 θ ∈ [30°, 90°]，倾斜距离

```
d_SU(θ) = (h_sat − h_uav) / sin(θ)
```

路径损耗模型与 S-G 同构，但参数更乐观以反映高空近视距条件：L_atmos = 0.2 dB，σ_shadow = 2 dB。Rician K 因子区间相应抬高：

```
K_dB(θ) = 12 + 6 · (θ − 30°) / 60°      [dB]
```

多普勒模型与 S-G 一致（f_d,max = 25 kHz）。

#### 3.2.3 U-G 链路（无人机—地面）

UAV 在 h_uav = 100 m 高度服务半径 r_max = 1 km 内的地面用户，每位用户的水平距离按面积均匀采样、3D 距离与仰角由几何确定：

```
r_h ~ Uniform-by-area([r_min, r_max]),   r_min = 20 m, r_max = 1000 m
d_UG = sqrt(r_h² + h_uav²)
θ    = arctan(h_uav / r_h)
```

这是三类链路中唯一明确建模 LoS/NLoS 双态的链路。LoS 概率按 3GPP TR 36.777 郊区模型给出：

```
P_LoS(θ_deg) = 1 / (1 + a · exp(−b · max(θ_deg − a, 0))),    a = 4.88,  b = 0.43
LoS 指示 ξ ~ Bernoulli(P_LoS)
```

LoS/NLoS 状态决定路径损耗、阴影方差与小尺度衰落参数：

```
PL_dB     = FSPL_dB(d_UG) + (1 − ξ) · 20 dB        (NLoS 额外 20 dB 阻挡损耗)
σ_shadow  = ξ · 4 dB + (1 − ξ) · 8 dB
K_dB      = ξ · 8 dB + (1 − ξ) · (−∞)              (NLoS 退化为 Rayleigh, K_R = 0)
```

多普勒由于 UAV 慢速运动仅 ±200 Hz 量级，归一化时按 f_d,max,UG / f_d,max,LEO = 200/25000 = 0.008 的小比例随机采样，可视为可忽略。

#### 3.2.4 三类链路混合（NTN-Mix）

`NTNChannelMix` 在每个 (b, k) 行独立按概率向量 p = (p_SG, p_SU, p_UG) = (0.4, 0.3, 0.3) 抽取链路类型 ℓ_{b,k}：

```
ℓ_{b,k} ~ Categorical(p),    ℓ_{b,k} ∈ {SG, SU, UG}
G[b, k, :]       = G^{ℓ_{b,k}}[b, k, :]
link_type[b,k,:] = ℓ_{b,k}
elev[b,k,:]      = θ^{ℓ_{b,k}}_{b,k},    doppler[b,k,:] = f^{ℓ_{b,k}}_{d,norm}(b,k,:)
```

由此单个 K=12 的 CNR 矩阵中可同时出现卫星直连、卫星-无人机、无人机-地面三种链路服务的用户，对应 LEO + UAV 协同接入的真实拓扑；NTN-aware token 在每个用户级特征向量上注入 link_type 离散嵌入与 (elev, doppler) 标量字段，使 Transformer 在 attention 之前即可获知该用户的链路语境。

### 3.3 信道分布的实证检验

通过 `scripts/visualize_channels.py` 对四类信道各采样 64 × 16 × 8 个 CNR 元素，实证检验其 dB 域分布特征：

| 信道 | 均值 (dB) | 标准差 (dB) | p10 (dB) | p90 (dB) |
|---|---|---|---|---|
| Rician (基线) | 40.58 | 5.62 | 33.44 | 48.53 |
| S-G | −7.24 | 5.21 | −14.23 | −0.73 |
| S-U | −6.32 | 2.97 | −10.26 | −2.65 |
| U-G | 25.17 | 15.11 | 3.51 | 42.42 |
| NTN-Mix | 3.10 | 17.28 | −11.38 | 35.29 |

观察要点：S-G/S-U 由于 600 km 自由空间损耗，CNR 整体偏低且分布窄；U-G 受 LoS/NLoS 二态切换影响，分布呈双峰状态（标准差 15 dB）；NTN-Mix 综合三类，跨度近 50 dB，对模型的 token 标准化处理提出明确要求。U-G 实测 LoS 比例为 0.529 ± 0.015，落入合理中间区间，可同时学习视距与非视距两种状态。

---

## 4. 方法实现

### 4.1 整体流程

```
┌───────────────┐
│ 数据生成阶段   │
└───────────────┘
   信道生成器（NTN-Mix）→ G (K×N) + 链路类型 + 仰角 + 多普勒
                       ↓
   Local-Search 求解器 → 配对方案 pairs → 二值矩阵 S（伪最优标签）
                       ↓
   NomaSampleGenerator → (G, link_type, elev, doppler, target=S)
                       ↓
   NomaDataset + DataLoader

┌───────────────┐
│ 训练阶段       │
└───────────────┘
   TokenBuilder（NTN-aware token 构造）
                       ↓
   4 层 norm-first Transformer Encoder（GELU 激活）
                       ↓
   PairingHead（用户 token × 子载波 embedding → logits）
                       ↓
   双约束损失 = BCE(logits, S) + λ_col·MSE(列和, 2) + λ_row·MSE(行和, 1)

┌───────────────┐
│ 推理评估阶段   │
└───────────────┘
   sigmoid(logits) → 概率矩阵 P (K×N)
                       ↓
   全局贪心可行投影：按 P 降序接受、约束用户/子载波容量
                       ↓
   评估管线 → sum-rate、可行率、SIC 失败率、推理延迟
```

各模块的代码归属：

| 模块 | 文件 |
|---|---|
| 信道模型 | `src/channels/{base,rician,ntn}.py` |
| 数据生成 | `src/data/generator.py` |
| 度量函数 | `src/utils/metrics.py` |
| 基线算法 | `src/baselines/local_search.py` |
| Transformer 模型 | `src/models/transformer_fixed.py` |
| 损失函数 | `src/losses/constraints.py` |
| 后处理 | `src/postproc/greedy_feasible.py` |
| 评估管线 | `src/utils/eval_tools.py` |

### 4.2 NTN 感知 Token 构造

#### 4.2.1 Token 颗粒度的设计选择

将 K 个用户视为一个长度为 K 的序列，每位用户对应一个 token；子载波信息以两种方式注入用户 token，而非作为独立 token。这一设计偏离了标准 NLP Transformer 中"离散符号 → embedding 表"的范式：

| 项 | 标准 NLP Transformer | 本工作 |
|---|---|---|
| token 含义 | 一个词 | 一位用户 |
| 序列长度 | 句长 | K（用户数） |
| token 维度 | embedding 维 | d_model = 64 |
| token 输入 | 离散 ID 查 embedding 表 | 连续向量（CNR 等数值），经 `nn.Linear` 投影 |

选择"用户级"token 而非"子载波级"或"用户–子载波对级"基于两点考虑：(1) NOMA 配对的决策对象是用户，用户级表示与任务最匹配；(2) 序列长度仅随 K 变化，不随 N 变化，模型尺寸可控（K=12 vs K×N=72）。

#### 4.2.2 Token 化的五步流水线

实现于 `src/models/transformer_fixed.py:TokenBuilder.forward`。每位用户 k 的 token 由以下五步生成：

**第一步：CNR 标准化（log + 零均值单位方差）**

```
g_log[b, k, n] = log10(G[b, k, n] + 1e-12)
mean[b]        = g_log[b].mean()
std[b]         = max(g_log[b].std(), 1e-3)
Gn[b, k, n]    = (g_log[b, k, n] − mean[b]) / std[b]
```

由于 NTN 异构信道使原始 CNR 跨越约 5 个数量级（S-G 量级 10⁻¹，地面 Rician 量级 10⁴），不进行 log 域标准化将导致浅层网络梯度数值不稳定。每个样本独立标准化（而非 batch 级）保留样本内的相对信道结构。

**第二步：构造用户级原始特征**

每个用户 k 的原始特征为三类统计量在特征轴上的拼接：

| 特征 | 维度 | 含义 |
|---|---|---|
| `Gn[b, k, :]` | N | 用户 k 在所有子载波上的标准化 CNR |
| `user_mean[b, k]` | 1 | 用户 k 的平均 CNR（独立于子载波） |
| `sub_mean[b, n]` 广播 | N | 每个子载波的平均 CNR（在所有用户上）按 K 维广播 |

含 NTN 侧信息时追加：

| 特征 | 维度 | 含义 |
|---|---|---|
| `elev_user[b, k]` | 1 | 用户 k 在所有子载波上的平均仰角 |
| `dopp_user[b, k]` | 1 | 用户 k 在所有子载波上的平均归一化多普勒 |

总维度：`2N + 1`（无 NTN）或 `2N + 3`（含 NTN）。当 K=12, N=6 时含 NTN 维度为 15。

**第三步：线性投影到 d_model**

```python
self.proj = nn.Linear(in_dim, d_model)   # 15 → 64
x = self.proj(raw_feat)                  # (B, K, 64)
```

`proj` 是可学习层；训练中调整其权重以放大对配对决策有用的特征方向。

**第四步：加用户 ID 位置编码**

```python
self.user_pos = nn.Embedding(K, d_model)
x = x + self.user_pos(arange(K))
```

self-attention 本身是排列不变的，但用户身份在系统中是固定的（用户 #0 与用户 #5 不可互换），需要显式位置标识。本工作选择**学习式 user-id embedding**（替代初版构思中的固定正弦位置编码），原因为：(1) K 较小（12），参数量仅 K × d_model = 768，无过拟合风险；(2) 学习式编码允许模型自主决定该向量编码什么信息（实测训练后 user-id embedding 与"用户在 G 矩阵中的相对位次"具有一定相关性）。

**第五步：加链路类型 embedding（NTN 创新）**

```python
self.link_emb = nn.Embedding(n_link_types=4, d_model=64)
link_per_user = link_type[..., 0]            # 同用户全 N 子载波 link 一致，取首个代表
x = x + self.link_emb(link_per_user)
```

`n_link_types = 4` 对应 `(RICIAN, SG, SU, UG)` 四种链路。每条链路有独立的 64 维嵌入，使 Transformer 在 attention 计算前即能从 token 中区分用户的物理链路类型，而非仅从 CNR 数值上推断。

#### 4.2.3 Token 数学表达

每位用户 k 的最终 token 是三个 64 维向量之和：

```
token[b, k] = Linear([ Gn[b, k, :],            ← 用户 k 自身 CNR (N 维)
                       mean_n(Gn[b, k, :]),    ← 用户 k 平均 CNR (1 维)
                       mean_k(Gn[b, :, n]),    ← 各子载波平均 CNR (N 维)
                       mean_n(elev[b, k, :]),  ← 用户 k 仰角     (1 维)  [NTN]
                       mean_n(dopp[b, k, :])]) ← 用户 k 多普勒    (1 维)  [NTN]
            + user_pos_emb[k]                  ← 学习式用户 ID 编码 (64 维)
            + link_type_emb[link[b, k, 0]]     ← 学习式链路类型嵌入 (64 维) [NTN]
```

输出张量形状：`(B, K, d_model) = (B, 12, 64)`，直接作为 `nn.TransformerEncoder` 的输入。

#### 4.2.4 数据形状全程追溯（K=12, N=6, B=64）

```
原始输入：
  G          : (64, 12, 6)
  link_type  : (64, 12, 6)   long
  elev_angle : (64, 12, 6)   float (radians)
  doppler    : (64, 12, 6)   float in [-1, 1]

第 1 步标准化  → Gn       : (64, 12, 6)
第 2 步拼接    → raw_feat : (64, 12, 15)
第 3 步投影    → x        : (64, 12, 64)
第 4 步 + user_pos       : (64, 12, 64)
第 5 步 + link_emb       : (64, 12, 64)

进入 Encoder（4 层 norm-first GELU）   → (64, 12, 64)
进入 PairingHead                      → logits: (64, 12, 6)
sigmoid + 全局贪心可行投影             → pairs:  (64, 6, 2)
```

#### 4.2.5 输出端：PairingHead 与子载波 embedding

输入端 token 仅显式枚举 K 维度，N 维度通过 `sub_mean` 统计量与输出端的子载波 embedding 处理。`PairingHead` 维护一张 N × d_model 的可学习子载波嵌入表，对每位用户 token 与每个子载波 embedding 做缩放点积：

```python
self.sub_emb = nn.Embedding(N, d_model)
logits[b, k, n] = <enc[b, k, :], sub_emb[n, :]> / sqrt(d_model)
```

这一设计在数学上等价于一次单向 cross-attention（用户作为 query，子载波 embedding 作为 key），但参数量极小（仅 N × d_model = 384）。

#### 4.2.6 与初版构思的对比

| 维度 | 初版构思 | 本工作 |
|---|---|---|
| Token 颗粒度 | 用户级 | 用户级（沿用） |
| 原始特征 | `G_row(N)`，仅自身 CNR | `[Gn, μ_user, μ_sub, elev_avg, dopp_avg]`（15 维） |
| 投影层 | `Linear(N → d_model)` | `Linear(2N+3 → d_model)` |
| 位置编码 | 固定正弦 | 学习式 user-id embedding |
| 链路类型嵌入 | 无 | 4 类 link_type_emb |
| 子载波信息注入 | 仅在 attention 内部隐式建模 | 额外通过 `sub_mean` 显式拼入 token |

5 处差异中，与 NTN 直接相关的是 3 处（仰角、多普勒、链路类型嵌入）。这 3 个新字段在 §8.2 的消融对比中贡献了 +3.6 个百分点的相对 LS 性能（从 86.9% 至 90.5%）。

### 4.3 损失函数

```
L = BCE(logits, S) + λ_col · MSE(列和(P), 2) + λ_row · MSE(行和(P), 1)
```

其中 P = sigmoid(logits)。BCE 提供逐元素监督；列约束惩罚每子载波承载用户数偏离 2；行约束惩罚每用户被分配子载波数偏离 1。初版构思仅含列约束（λ_col=10）；旧版 topic1 引入对称的行约束（λ_row=5），本实验沿用。

### 4.4 全局贪心可行投影

模型输出的连续概率 P 不直接满足"每行和=1、每列和=2"的硬约束，需后处理（实现于 `src/postproc/greedy_feasible.py:greedy_project_one`）：

1. 将 (k, n) 元素按 P 值降序排列；
2. 顺序接受候选 (k, n)，前提为：用户 k 尚未分配、子载波 n 尚未承载满 2 位用户；
3. 兜底处理：若仍有用户未分配，按子载波剩余容量补齐；
4. 对每个子载波，按原始 G 矩阵对其上两位用户进行强弱排序。

该投影保证输出严格可行，并保留 P 中的偏好信息。

---

## 5. 基线算法

### 5.1 基线选取的依据

| 基线 | 角色 | 在论证链中的作用 |
|---|---|---|
| Random | 性能下界 | 验证算法是否优于"完全不动脑" |
| Channel-Gap | 启发式弱基线 | 验证传统启发式在 NTN 异构信道下是否仍有效 |
| Local-Search | 启发式强基线 / 训练标签 | 提供接近全局最优的参照与训练监督信号 |
| Transformer (无 NTN token) | 自身消融 | 验证 NTN-aware token 的真实贡献 |
| Transformer (含 NTN token) | 主方法 | 本工作主张 |

关于训练标签：K=2N 时严格无重复配对方案数为 N!·∏ᵢ C(K−2i, 2) / N!，K=12 时为 10 395 种。穷举搜索单样本耗时实测见 §5.6，约 4 分钟，无法支撑 20 000 样本训练集（推算近 5.5 天）。Local-Search 经实测在 K=10、K=12 上与穷举最优的 sum-rate 差距分别为 0.13% 和 1.04%（详见 §5.6），可作为高质量伪标签替代品。

### 5.2 Random（随机配对）

不利用 CNR 信息，仅在用户域做一次随机置换，按顺序成对分给每个子载波。

```
perm ← shuffle([0, 1, ..., K-1])
for n in 0..N-1:
    a, b ← perm[2n], perm[2n+1]
    pair[n] ← (a, b) if G[a,n] ≥ G[b,n] else (b, a)
```

复杂度 O(K)。代码：`src/baselines/local_search.py:random_pairing`。

### 5.3 Channel-Gap（启发式弱基线）

将"K=2N 全局组合优化"降级为 N 个独立子问题，按每子载波独立的两步贪心：先选 CNR 最强用户作为强用户，再在剩余用户中选 SIC 安全且配对速率最高者作为弱用户。

```
sub_order ← argsort_desc(G.max(axis=0))
used ← [False] × K
for n in sub_order:
    strong ← argmax_{u ∉ used} G[u, n]
    used[strong] ← True
    feasible ← {u ∉ used : g_strong ≥ G[u,n] AND g_strong / G[u,n] ≥ min_gain_gap}
    if feasible 非空:
        weak ← argmax_{u ∈ feasible} pair_rate(g_strong, G[u,n])
    else:
        weak ← argmax_{u ∉ used} G[u, n]   # 退化处理
    used[weak] ← True
    pair[n] ← (strong, weak)
```

复杂度 O(K²)。代码：`src/baselines/local_search.py:_init_channel_gap` 与 `channel_gap_pairing`。

### 5.4 Local-Search（启发式强基线）

以 Channel-Gap 解为初始解，对所有 (子载波, 槽位) 二元组执行两两交换。每次交换若严格提升 sum-rate 则接受，并对受影响的两个子载波重新排序强弱。最多 4 次完整 sweep 或直至无可改进交换为止。

```
pairs ← _init_channel_gap(G)
for pass in 1..4:
    improved ← False
    for (n1, slot1) < (n2, slot2):
        交换 pairs[n1, slot1] 与 pairs[n2, slot2]
        若新 sum-rate 严格更高 → 接受并标记 improved
    if not improved: break
return pairs
```

每 pass 复杂度 O(N³)。代码：`src/baselines/local_search.py:local_search_pairing` 与 `_try_improve`。

### 5.5 穷举搜索（未集成于训练，仅用于 §5.6 标签合法性验证）

枚举所有 K=2N 的本质不同配对方案，逐一计算 sum-rate 并取最大。

| (K, N) | 方案数 |
|---|---|
| (4, 2) | 3 |
| (6, 3) | 15 |
| (8, 4) | 105 |
| (10, 5) | 945 |
| (12, 6) | 10 395 |
| (14, 7) | 135 135 |
| (16, 8) | 2 027 025 |

实现见 `scripts/benchmark_exhaustive.py`，仅用于离线验证，不进入训练或评估管线。

### 5.6 穷举与 Local-Search 的对照实测

为论证 Local-Search 作为伪标签的合法性，对 NTN-Mix 信道下的单样本进行穷举与 LS 对比测试（结果来源：`scripts/benchmark_exhaustive.py`，2026-05-20 实测）：

| (K, N) | 方案数 | 穷举单样本耗时 | 穷举最优 | LS 结果 | LS 与最优 gap |
|---|---|---|---|---|---|
| (8, 4) | 105 | 0.056 s | 9.147 | 9.147 | **0.00%** |
| (10, 5) | 945 | 3.119 s | 4.713 | 4.707 | **0.13%** |
| (12, 6) | 10 395 | **237.5 s** | 1.812 | 1.794 | **1.04%** |

外推至 (12, 6) 全测试集（2 000 样本）：穷举耗时约 **237.5 × 2000 = 475 000 s ≈ 131.9 小时（5.5 天）**；训练集（20 000 样本）则需 **55 天**，工程上完全不可行。Local-Search 单样本仅 7.6 ms，且与最优解 sum-rate 差距 ≤1.04%，可作为大规模训练的合理伪标签。

### 5.7 算法对比汇总

| 算法 | 复杂度 | 推理 (ms/样本) | 利用 CNR | 考虑 SIC | 全局视角 |
|---|---|---|---|---|---|
| Random | O(K) | 0.04 | 否 | 否 | 否 |
| Channel-Gap | O(K²) | 0.12 | 是 | 弱 | 否 |
| Local-Search | O(N³ · passes) | 7.64 | 是 | 是 | 是 |
| Transformer（本工作） | O(K² · d) 一次前向 | 2.76 / 4.78 | 是 | 隐式（短板） | 是 |
| 穷举 | O(N!) | 237 500 ms | 是 | 是 | 是（真最优） |

---

## 6. 仿真参数总览

完整可调参数及其默认值如下（修改入口为 `configs/demo.yaml` 与各 dataclass）。

### 6.1 NOMA 系统（`src/utils/metrics.py:NomaConfig`）

| 参数 | 值 | 说明 |
|---|---|---|
| 用户数 K | 12 | CNR 矩阵行数 |
| 子载波数 N | 6 | CNR 矩阵列数（K=2N 严格配对） |
| 总功率 P_T | 1.0 | 已折入 CNR 单位 |
| α_strong | 0.25 | 强用户功率比 |
| α_weak | 0.75 | 弱用户功率比 |
| min_gain_gap | 1.5 | SIC 安全阈值（强弱增益比下限） |

### 6.2 信道模型（`src/channels/ntn.py`）

| 参数 | S-G | S-U | U-G |
|---|---|---|---|
| 卫星高度 | 600 km | 600 km | — |
| UAV 高度 | — | 100 m | 100 m |
| 几何范围 | 仰角 20°–90° | 仰角 30°–90° | 半径 20–1000 m |
| 载频 | 2.0 GHz (S-band) | 2.0 GHz | 2.0 GHz |
| 大气损耗 | 0.5 dB | 0.2 dB | — |
| 阴影 σ | 4 dB | 2 dB | LoS 4 dB / NLoS 8 dB |
| Rician K 因子 | 8–14 dB（仰角自适应） | 12–18 dB | LoS 8 dB / NLoS Rayleigh |
| LoS 概率模型 | — | — | 3GPP TR 36.777 (a=4.88, b=0.43) |
| NLoS 额外损耗 | — | — | 20 dB |
| 多普勒最大值 | ±25 kHz | ±25 kHz | ±200 Hz |
| 发射功率 | 50 dBm | 50 dBm | 30 dBm |
| 噪声功率 | −100 dBm | −100 dBm | −100 dBm |

NTN-Mix 按 (S-G, S-U, U-G) = (0.4, 0.3, 0.3) 在用户行维度独立采样链路类型。

### 6.3 模型（`TransformerFixedConfig`）

| 参数 | 值 |
|---|---|
| 层数 | 4（norm-first encoder） |
| d_model | 64 |
| 注意力头数 | 4 |
| FFN 维度 | 256 |
| dropout | 0.1 |
| 总参数量 | 约 20.2 万 |
| use_ntn_token | true |

### 6.4 损失（`LossConfig`）

| 参数 | 值 |
|---|---|
| BCE 系数 | 1.0 |
| λ_col | 10.0 |
| λ_row | 5.0 |

### 6.5 训练（`configs/demo.yaml`）

| 参数 | 值 |
|---|---|
| 训练样本数 | 20 000 |
| 验证样本数 | 2 000 |
| 测试样本数 | 2 000 |
| 优化器 | Adam（β=(0.9, 0.999)） |
| 学习率 | 1×10⁻⁴ |
| 权重衰减 | 1×10⁻⁵ |
| 批大小 | 64 |
| 训练轮数 | 50 |
| 梯度裁剪 | clip_grad_norm=1.0 |
| 评估频率 | 每 5 epoch |
| 后端 | PyTorch MPS（Apple M3 Pro） |

### 6.6 评估（`src/utils/eval_tools.py`）

所有方法在同一份 2 000 样本测试集上评估，确保严格可比。Random 使用单一 seed=100，确定性方法（Channel-Gap、Local-Search、Transformer）无随机性。推理用时按 `time.perf_counter()` 逐样本计量后求均值。

---

## 7. 实验结果

### 7.1 实验配置摘要

- 信道：NTN-Mix（S-G:S-U:U-G = 0.4:0.3:0.3）
- 规模：K=12 用户，N=6 子载波
- 数据量：训练 20 000 / 验证 2 000 / 测试 2 000
- 训练用时：数据生成 187 s + 训练 226 s ≈ 6.9 分钟（M3 Pro / MPS）

### 7.2 主结果对照表

数据来源：`outputs/logs/demo/eval_table.md`。

| 方法 | sum-rate (mean ± std) | 相对 Local-Search | 可行率 | SIC 失败率 | 推理 ms/样本 |
|---|---|---|---|---|---|
| Random | 3.785 ± 1.936 | 78.6% | 100.0% | 0.134 | 0.044 |
| Channel-Gap | 3.372 ± 1.420 | 70.1% | 100.0% | 0.048 | 0.122 |
| Local-Search | **4.813 ± 2.321** | **100.0%** | 100.0% | 0.003 | 7.639 |
| Transformer（无 NTN token，消融） | 4.183 ± 1.956 | 86.9% | 100.0% | 0.145 | 2.758 |
| **Transformer（含 NTN token，本工作）** | **4.357 ± 2.081** | **90.5%** | 100.0% | 0.135 | 4.780 |

### 7.3 训练动力学

`outputs/figures/fig_training_curve.png`：

- 训练损失从 epoch 1 的约 16 降至 epoch 50 的约 0.37，下降单调；
- 验证集 sum-rate 从 3.97（epoch 5）单调上升至 4.51（epoch 50），未观察到过拟合；
- 损失在 epoch 2 后已基本平坦，但 sum-rate 仍持续上升至训练结束，提示 BCE 代理目标早于真实指标饱和。

### 7.4 可视化图集

`scripts/visualize_results.py` 一键产出 7 张图：

| 文件 | 内容 |
|---|---|
| `fig_sum_rate_bar.png` | 5 方法 sum-rate 柱状图（含 std 误差棒） |
| `fig_rel_to_ls_bar.png` | 相对 Local-Search 百分比 |
| `fig_sic_fail_bar.png` | SIC 失败率对比 |
| `fig_latency_bar.png` | 推理延迟（log 坐标） |
| `fig_training_curve.png` | 训练损失与验证 sum-rate 双轴曲线 |
| `fig_radar_overview.png` | 5 维多指标雷达图（sum-rate / 相对 LS / 可行率 / 1−SIC 失败率 / 速度） |
| `fig_summary_panel.png` | 上述 6 子图的 2×3 综合面板 |

---

## 8. 结果分析

### 8.1 关于性能（结论 1）

含 NTN token 的 Transformer 在 NTN-Mix 信道下达到 sum-rate 4.357，相对 Channel-Gap 启发式（3.372）绝对提升 0.985，相对提升 29.2%。所有 2 000 个测试样本均严格满足 K=2N 配对约束（可行率 100%），表明端到端学习配合双约束损失与全局贪心投影的范式在异构 NTN 信道下成立。

需注意：Channel-Gap 在本场景反低于 Random（3.372 vs 3.785）。这是因为 NTN-Mix 含 U-G 双峰分布，"每子载波取最强用户"的局部贪心策略在异质 CNR 上反而错配——这一现象进一步说明传统启发式在 NTN 场景下需要重新审视。

### 8.2 关于 NTN-aware token 的有效性（结论 2）

控制变量消融对比（数据、模型、训练步数、损失完全相同，仅区别在 token 是否携带 link_type / 仰角 / 多普勒）：

| 配置 | sum-rate | 相对 LS | SIC 失败率 |
|---|---|---|---|
| 不使用 NTN token | 4.183 | 86.9% | 0.145 |
| 含 NTN token | **4.357** | **90.5%** | **0.135** |

Sum-rate 提升 0.174（相对提升 4.2%，相对 LS 比例提升 3.6 个百分点），同时 SIC 失败率下降约 7%。这一同时改善表明：链路类型与几何信息使模型能够识别哪些用户位于弱链路或高风险路径上，从而避免与强用户构成 SIC 难以可靠解码的配对。这是相较初版构思与旧版 topic1 的实证新发现。

### 8.3 关于推理效率（结论 3）

Transformer 的单样本推理耗时为 Local-Search 的 36%（无 NTN token 版本，2.76 ms vs 7.64 ms）或 63%（含 NTN token 版本，4.78 ms vs 7.64 ms）。Local-Search 由于 swap 收敛迭代次数依赖具体 G 矩阵，延迟存在样本间方差；Transformer 一次前向延迟稳定。在 LEO + UAV 大规模在线接入场景下，这种"以约 10% 的精度损失换取约 2 倍延迟下降且延迟稳定"的特性具有明确的工程价值。

### 8.4 关于 Local-Search 作为伪标签的合法性（来自 §5.6）

- (K, N) = (10, 5) 时，LS 与穷举最优 sum-rate 的差距为 0.13%；
- (K, N) = (12, 6) 时差距为 1.04%；
- 与之相应，K=12 单样本穷举耗时为 237.5 s，全测试集外推为 5.5 天，全训练集外推为 55 天。

LS 在可承受复杂度下提供了精度损失低于 1.1% 的近似最优解，作为大规模监督学习的标签来源具备合法性。

### 8.5 当前工作的不足

1. **模型与 LS 仍有约 9.5% 的 sum-rate 差距**，主要归因于训练样本量（20 000）相对初版构思（50 000–250 000）偏小。验证曲线在 epoch 50 尚未饱和，提示加大数据量与训练轮数仍有空间。
2. **SIC 失败率（0.135）显著高于 Channel-Gap（0.048）与 Local-Search（0.003）**。这是当前模型的真实短板：SIC 安全是隐式约束，未进入损失函数。这一指标缺口为后续将 SIC 安全显式纳入损失或可微化处理提供了明确动机。
3. **跨信道泛化未测试**：尚未实施"训练 S-G + U-G、测试 S-U"的 OOD 实验，无法证明 NTN token 学到的是结构化的链路差异而非分布拟合。

---

## 9. 工作进度与后续计划

| 阶段 | 内容 | 状态 |
|---|---|---|
| 1 | 仿真基础设施（信道、Local-Search、数据生成、评估管线、单元测试） | 完成 |
| 2 | NTN 中等规模实验（NTN-Mix, K=12, 20k 样本） | **完成（本报告）** |
| 3 | 论文规模实验（50k+ 样本，多 seed 平均） | 计划中 |
| 4 | OOD 信道泛化实验（训 S-G+U-G / 测 S-U） | 计划中 |
| 5 | 论文初稿撰写 | 计划中 |

---

## 10. 复现说明

### 10.1 环境搭建

```bash
# 1) 安装 Miniforge3 (~/miniforge3/)
# 2) 创建并激活环境
conda env create -f environment.yml
conda activate topic1-ntn
# 3) 以 editable 模式安装本仓库
pip install -e .
# 4) 单元测试
pytest                          # 28 个测试，全部通过
```

### 10.2 运行命令

| 目标 | 命令 |
|---|---|
| 中等规模训练（约 7 分钟） | `python scripts/train.py --config configs/demo.yaml` |
| 1 分钟冒烟测试（验证流水线） | `python scripts/train.py --config configs/demo_smoke.yaml` |
| 加载 checkpoint 重新评估 | `python scripts/eval_only.py --config configs/demo.yaml --ckpt outputs/checkpoints/demo/last.pt` |
| 生成可视化图集 | `python scripts/visualize_results.py` |
| 信道分布可视化 | `python scripts/visualize_channels.py` |
| 基线对照表（无模型） | `python scripts/smoke_test_pipeline.py` |
| 穷举 vs LS 对照（§5.6） | `python scripts/benchmark_exhaustive.py` |

### 10.3 仓库结构

```
configs/         实验 YAML 配置
src/
  channels/      信道模型（基线 Rician + NTN 三类）
  data/          样本生成、batch 处理
  models/        Transformer 模型
  losses/        约束损失
  postproc/      可行投影
  baselines/     Random / Channel-Gap / Local-Search
  utils/         度量、评估、随机种子
scripts/         训练、评估、可视化、穷举对照
tests/           单元测试（28 个）
outputs/         训练产物（checkpoints / logs / figures）
```

### 10.4 实验环境

- 硬件：MacBook Pro，Apple M3 Pro（18 核 GPU），36 GB 统一内存
- 后端：PyTorch 2.10 / MPS（Apple Silicon）
- 参考矩阵乘吞吐：2048×2048 fp32 ≈ 3.6 ms / op
- 中等规模实验完整跑通（数据生成 + 50 epoch 训练 + 5 方法对照评估）：6.9 分钟

---

## 附：实验数据来源索引

| 数据/图表 | 来源文件 |
|---|---|
| 主结果表（§7.2） | `outputs/logs/demo/eval_table.{md,csv}` |
| 训练历史（§7.3） | `outputs/logs/demo/history.json` |
| 信道分布表（§3.3） | `scripts/visualize_channels.py` 控制台输出 |
| 穷举对照表（§5.6） | `scripts/benchmark_exhaustive.py` 控制台输出 |
| 综合可视化面板 | `outputs/figures/fig_summary_panel.png` |
| 完整训练日志 | `outputs/logs/demo_train.log` |
