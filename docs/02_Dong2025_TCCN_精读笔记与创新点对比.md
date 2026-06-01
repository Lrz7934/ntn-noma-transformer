# Dong et al. 2025 TCCN 精读笔记与本工作创新点对比

> **目标**：给汇报和应对导师质疑提供一个"可直接引用、有条目编号"的参考文档。
>
> **范围**：本文档基于 Liang Dong、Jun Huang、Robert W. Heath Jr. 的 IEEE TCCN 2025 期刊论文（16 页全文）以及作者的 WCNC 2024 会议版（6 页全文）原文精读。

---

## 一、论文基本信息

### A. 主推分享论文（TCCN 2025 期刊版）

- **标题**：*Transformer-Based Dynamic Resource Allocation for Multi-Carrier NOMA Systems*
- **作者**：Liang Dong (Senior Member, IEEE), Jun Huang (Senior Member, IEEE), Robert W. Heath Jr. (Fellow, IEEE)
- **期刊**：*IEEE Transactions on Cognitive Communications and Networking*, vol. 12, pp. 4926–4941
- **时间线**：2025 年 7 月 9 日投稿 → 9 月 28 日 + 11 月 11 日两轮 revise → 12 月 7 日 accept → 12 月 17 日在线发表 → 2026 年 1 月 15 日定稿（vol. 12）
- **DOI**：`10.1109/TCCN.2025.3645467`
- **责任编辑**：L. B. Le
- **本地副本**：`/Users/ruizhili/Desktop/论文/topic1_NTN/Transformer-Based_Dynamic_Resource_Allocation_for_Multi-Carrier_NOMA_Systems.pdf`

### B. 你的初版构思来源（WCNC 2024 会议版）

- **标题**：*Transformer-Driven Resource Allocation for Enhanced Multi-Carrier NOMA Downlink*
- **作者**：Liang Dong（独作）
- **会议**：IEEE WCNC 2024，Dubai，UAE，2024.04.21–24
- **DOI**：`10.1109/WCNC57260.2024.10570567`
- **本地副本**：`/Users/ruizhili/Desktop/论文/demo1/Transformer-Driven_Resource_Allocation_for_Enhanced_Multi-Carrier_NOMA_Downlink.pdf`

---

## 二、TCCN 2025 论文主要内容梳理

### 2.1 研究背景与问题定位（§I 引言）

**论文要解决的问题**：MC-NOMA 下行系统中，K 个频道（每频道服务 2 个用户、共 N=2K 个用户）的**用户–子载波配对 + 功率分配联合优化**，目标是最大化 sum-rate，约束是每用户最低速率 + 总功率预算。

**该问题的难度根源**：
- 是一个**混合整数 + 非凸**优化问题，作者明确归类为 NP-hard（引文 [6]）；
- 有效配对方案数 = (2K)! / 2^K = N! / 2^K（K=5, N=10 时已达 113,400 种）；
- 实时性要求高（毫秒级决策）→ 传统迭代/启发式算法不适用。

**对现有方法的批判**（决定了论文的 positioning）：
- **匹配论方法**（matching theory，引文 [10][11]）：可以建模为多对多双边匹配博弈，但**大规模时计算可扩展性差**；
- **DRL 方法**（引文 [16]–[19]）：天然为"累计未来奖励最大化"设计，**资源分配需要瞬时决策**；DRL 训练涉及探索-利用迭代，**不适合实时部署**；
- **Active Inference 方法**（引文 [20]）：仍需迭代信念更新和粒子滤波。

→ 作者由此立论：**Transformer 一次前向直接给出 G→S 的映射，避免迭代**，是这个问题的天然解。

### 2.2 系统模型与优化问题（§II）

**核心定义**：
- **CNR 定义**：$g_{n,k} = |h_{n,k}|^2 / (N_0 B)$（这里 $h$ 不含发射功率，与你 README §3.2 的定义一致）；
- **NOMA 双用户速率公式**（论文式 (1)–(2)）：
  ```
  R_{1,k} = B·log2(1 + p_{1,k}·g_{1,k})                    强用户（高 CNR、低功率）
  R_{2,k} = B·log2(1 + p_{2,k}·g_{2,k} / (1 + p_{1,k}·g_{2,k}))  弱用户（低 CNR、高功率）
  ```
- **配对矩阵约束**：$S \in \{0,1\}^{N \times K}$，行和=1（每用户唯一信道），列和=2（每信道两用户）。

**关键**：他们规定**强用户 g₁,k ≥ g₂,k 且 p₁,k ≤ p₂,k**（与你的代码完全一致）。

**注意（§II 关键贡献之一）**：作者沿用引文 [12]（Zhu et al., JSAC 2017）的结论——**给定信道分配后，最优功率分配存在闭式解**（论文式 (4)–(7)，注水算法 + λ 参数）：
```
p_{1,k} = (g_{2,k}·q_k − A_{2,k} + 1) / (A_{2,k}·g_{2,k})
p_{2,k} = q_k − p_{1,k}
```
其中 A_{n,k} = 2^(R_min/B)，q_k 由 sum 总功率约束的注水解给出。

→ **这就是为什么这类工作的核心创新点都集中在"配对"而非"功率"**：功率有解析解，配对是真正的 NP-hard 部分。

### 2.3 时不变信道下的 Transformer 框架（§III，对应你的当前工作）

#### A. 输入嵌入
- 把 G ∈ ℝ^{N×K} 当作 N 个 token 的序列，每 token 是 K 维实值向量；
- 用全连接层做嵌入：$E = GW + b$，其中 $W \in \mathbb{R}^{K \times d_{model}}$，$b \in \mathbb{R}^{d_{model}}$；
- **注意**：他们的输入仅做 [0,1] 归一化，**没有 log 域处理**，这是因为他们的实验数据本身就是合成 [0,1] 均匀分布。

#### B. 位置编码
- 使用**固定正弦位置编码**（与初版 WCNC '24 一致）；
- $\tilde{E} = E + P$，$P \in \mathbb{R}^{N \times d_{model}}$。

#### C. Encoder-only Transformer
- 标准 Transformer 编码器（多头注意力 + 残差 + LayerNorm + 前馈网络），论文式 (10)–(17)；
- 输出经 softmax + one-hot 得到配对矩阵 $S \in \{0,1\}^{N \times K}$。

#### D. 自定义损失（§III-D，论文式 (18)）
```
Loss = CrossEntropy(S, Ŝ) + λ · MSE_col(S, Ŝ)
```
- 行向 cross-entropy + 列约束 MSE（每列和应等于 2）；
- **没有行约束**——他们用 softmax 自然保证行和=1（每行是概率分布）。
- λ = 10。

#### E. 训练策略
- 用穷举搜索得到的最优 S 作为标签；
- 数据集：50 万样本，70/15/15 划分；
- Adam 优化器 + 学习率 warm-up & decay + early stopping。

#### F. 可扩展性策略（§III-E2，**重要**）
- **矩阵扩展技巧**：用 N×K 训练 → 部署到 (N+2)×(K+1)；
- 在原矩阵中**随机插入一个全 ε 列和两个全 ε 行**（ε 是接近 0 的小正值）来"假装"扩展用户/信道；
- 标签矩阵也做相应扩展（插入 0 行/列）；
- 这是为了应对穷举生成训练标签在大规模下不可行的问题。

#### G. 复杂度分析（§III-F）
- 推理时间复杂度：$O(NKd_{model} + L(N^2 d_{model} + N d_{model}^2))$；
- 训练空间复杂度：$O(L(d_{model}^2 + N^2 + N d_{model}))$；
- 与穷举 O(N!) 对比：N=10 时穷举有 113,400 种方案，Transformer 多项式复杂度。

### 2.4 时变信道下的 Temporal-Aware Transformer（§IV，新贡献）

这是 **TCCN 期刊版相对 WCNC 会议版的核心增量**。

#### A. 时变信道建模（§IV-A）
- **AR-1 模型**：$h_{n,k}(t) = \sqrt{\beta_{n,k}}(\sqrt{1-\tau^2} v_{n,k}(t) + \tau v_{n,k}(t-1))$；
- **τ 由 Jakes 模型给出**：$\tau = J_0(2\pi f_d T_s)$，其中 $f_d = v f_c / c$ 是最大多普勒；
- 30 km/h 城市车速 + 2 GHz 载频 → $f_d = 55.56$ Hz，$T_s = 1$ ms → τ ≈ 0.97（强时间相关）。

#### B. 切换代价（§IV-B，**关键创新**）
新增一个目标项：**switching cost**，即连续时间步之间发生改变的配对数：
```
C_switch(t) = Σ_{n,k} |S_{n,k,t} − S_{n,k,t-1}|
```
优化目标变为：
```
maximize Σ_t [R_sum(t) − λ_s · C_switch(t)]
```
**物理含义**：避免频繁重配对带来的信令、SIC 重配置、功率重分配开销。

引入二值触发器 $\delta_t$：只有当信道变化超过阈值（Frobenius 范数比值 ≥ η）时才允许重新配对，否则保持上一帧的 S。

#### C. 分层时间感知 Transformer（§IV-C）
**这是本论文最深的方法学创新**——两阶段分层注意力：

```
输入: 长度 w 的滑窗 {G_{:,:,t-w+1}, ..., G_{:,:,t}}
   │
   ├── Stage 1: 时间维 self-attention（按用户独立处理）
   │     · 对每个用户 n，提取其时间序列 U_n ∈ ℝ^{w×d_model}
   │     · 加时间正弦位置编码 T
   │     · w 个时间点之间做 self-attention，得到每用户的"时间摘要"
   │
   ├── Stage 2: 用户维 self-attention（跨用户）
   │     · 把 N 个用户的时间摘要堆叠为 Z ∈ ℝ^{N×d_model}
   │     · 加用户位置编码 P
   │     · N 个用户之间做 self-attention，捕捉跨用户依赖
   │
   └── 输出层 + softmax → S^{prob} ∈ ℝ^{N×K}
```

**这种"先时间再用户"的设计的核心动机**：先抓住每个用户自己的信道演化模式，再处理用户间的相互干扰，**避免在跨用户和跨时间这两个维度同时做 attention 带来的耦合**。

#### D. 动态损失函数（§IV-D，论文式 (38)）

```
L = Σ_t CE(S_t, Ŝ_t) + λ_1 · L_struct(Ŝ_t) + λ_2 · L_temp(Ŝ_t, Ŝ_{t-1}, G_t, G_{t-1})
```

三项含义：
1. **Assignment Accuracy**：cross-entropy；
2. **Structural Constraint**（论文式 (39)）：
   ```
   L_struct = Σ_n (Σ_k Ŝ_{n,k} − 1)² + Σ_k (Σ_n Ŝ_{n,k} − 2)²
   ```
   **这是 TCCN 期刊版相对 WCNC 会议版的关键改进——同时加了行约束和列约束**（WCNC 24 只有列约束）。这一点直接被你的 README §4.3 沿用了。
3. **Temporal Stability**（论文式 (40)）：
   ```
   L_temp = ‖Ŝ_t − Ŝ_{t-1}‖_F · exp(−α · ‖G_t − G_{t-1}‖_F / ‖G_{t-1}‖_F)
   ```
   信道变化大时降低惩罚，信道平稳时加重惩罚——惩罚不必要的重配对。

#### E. 训练策略（§IV-E）
- **课程学习**：序列长度从 T_min 渐增到 T_max（让模型先学短期模式再学长期相关）；
- 混合多种衰落场景（Rayleigh + 不同 K 因子的 Rician），加权损失 L = Σ w_f · L_f；
- 修正版 Adam + temporal gradient clipping。

### 2.5 实验结果（§V）

#### A. 时不变实验（§V-A）

**实验配置**：
- N=10, K=5；CNR ~ Uniform([0,1]) **iid 合成数据**；
- B=5MHz，P_T=5W，R_min=5Mbps；
- 50 万样本，d_model=128，h=4，6 层；350k 训练样本 + Adam（lr=1e-4）+ 300 epoch。

**对比基线**（**只有两个朴素神经网络**）：
1. **FCN**（全连接展平）；
2. **U-Net**（把 N×K 矩阵当 2D 图像，编解码器结构）。

**结果**：
- Transformer 测试准确率 ≥ 95%（element-wise on S）；
- 用 transformer 预测 + 简单 fix-up（unassigned users → 容量未满的信道）后，sum-rate 达到穷举最优的 **99.9%**；
- 100 epoch 时频谱效率 6.486 bits/s/Hz。

> ⚠️ **关键观察**：他们**完全没有跟传统启发式算法比较**！只在最后一段提到"common heuristic schemes such as greedy triple selection or two-stage Hungarian assignment can be used as approximate baselines"，但**没有实际跑这些对比**。

#### B. 时变实验（§V-B）

**实验配置（这是论文唯一用真实物理信道的部分）**：
- N=8, K=4；2 GHz 载频；P_T=1W；R_min=2Mbps；
- **3GPP TR 38.901 UMi 城市微小区**（**地面网络**，**不是 NTN**）；
- 200m 半径，50% LoS / 50% NLoS；
- LoS 路损：32.4 + 21·log10(d) + 20·log10(f_c) [dB]；NLoS 加 10 dB；
- LoS shadow σ=4 dB，NLoS σ=7.8 dB；
- AR-1 + 全 Rayleigh 衰落（保守起见，不区分 LoS/NLoS）；
- v=30 km/h, T_s=1ms, τ ≈ 0.97；30 万时间样本（5 分钟观察窗）；
- d_model=128，h=4，2 层时间 attention + 4 层用户 attention，w=6。

**结果**：
- **切换代价 γ 的权衡**：γ=0 时 < 10% 配对保持不变；γ=0.05 时约 75% 保持不变（图 10）；
- 测试准确率 90%+ @ 40 epochs（图 11）；
- **Transformer 预测 + 简单修复 → sum-rate 达穷举最优的 99%**（与时不变情形相当）。

### 2.6 论文核心贡献总结

按论文 §I 与 §VI 自陈：

1. **Encoder-only Transformer 用于时不变信道**：把 NP-hard 的 NOMA 配对降到多项式时间；
2. **时间感知分层 Transformer 用于时变信道**：先时间维、再用户维的两阶段注意力；
3. **结构化损失**：行/列约束损失保证 NOMA 配对结构有效；
4. **时间稳定性损失 + 切换代价机制**：在动态环境中平衡瞬时性能与配对稳定性；
5. **可扩展性策略**：矩阵扩展技巧使 N×K 训练支持 (N+2)×(K+1) 部署。

---

## 三、本工作 vs Dong 论文：详尽差异对比表

为汇报时如果导师问到"复现 vs 创新"，**直接打开此表**。每一项都有 README/代码可索引的证据。

### 3.1 顶层定位差异

| 维度 | Dong WCNC '24 | Dong TCCN '25 | **本工作 topic1_NTN** |
|---|---|---|---|
| 应用场景 | 地面单一蜂窝 | **地面**城市微小区（UMi） | **NTN：LEO 卫星 + UAV + 地面三层异构** |
| 关注的难点 | 静态信道、NP-hard 配对 | **时间动态性**（mobility, fading） | **空间异构性**（多种链路类型并存） |
| 信道是否同质 | 是（Rayleigh） | 是（全 Rayleigh） | **否（S-G/S-U/U-G 三类）** |
| 标准依据 | 无 | 3GPP TR 38.901（地面 5G UMi） | **3GPP TR 38.811（NTN）+ TR 36.777（UAV）** |
| 拓展维度 | — | **时间** | **空间链路类型** |

**结论**：Dong 团队走"时间维度"扩展，本工作走"空间维度"扩展，**两者完全正交**。

### 3.2 信道建模差异

| 项 | Dong WCNC '24 | Dong TCCN '25 | **本工作** |
|---|---|---|---|
| 数据来源 | Rayleigh 合成 + 实验中用 [0,1] 均匀分布 | 时不变：[0,1] 均匀；时变：3GPP UMi | **物理模型驱动**：3 类链路独立物理参数 |
| 几何建模 | 无 | 200m 半径单层圆形小区 | **3D 几何**：LEO 600km / UAV 100m / 地面用户分布 |
| 仰角 / 倾斜距离 | 无 | 无 | **是**（三类链路独立采样）|
| 多普勒频移 | 无 | 仅时变情形：v=30km/h | **是**（LEO ±25kHz vs UAV ±200Hz） |
| 双态 LoS/NLoS | 无 | 50/50 简化 | **U-G 链路按 3GPP TR 36.777 概率模型显式建模** |
| 路损 / 阴影差异化 | 无 | LoS σ=4dB, NLoS σ=7.8dB（单链路） | **三链路独立**：S-G σ=4dB, S-U σ=2dB, U-G LoS σ=4 / NLoS σ=8 |
| Rician K 因子 | 无 | 仅 LoS（理论模型，实验用 Rayleigh） | **仰角自适应** K 因子插值（S-G: 8–14 dB, S-U: 12–18 dB） |
| **CNR 跨度** | [0, 1] 单位区间 | 110+ dB（−38.3 ~ 73.3 dB） | **三类链路实测约 50 dB 跨度**（README §3.3） |

**结论**：本工作的信道模型在**多样性、物理保真度、3GPP 标准合规性**上**全面领先**两篇论文。

### 3.3 Token / 输入特征差异

| 项 | Dong WCNC '24 / TCCN '25 时不变 | Dong TCCN '25 时变 | **本工作** |
|---|---|---|---|
| Token 颗粒度 | 用户级 | 用户级（先时间后用户） | 用户级（沿用） |
| 原始特征 | 仅 CNR 行向量（K 维） | CNR 行向量（K 维） + 时间堆叠（w×K） | **CNR + μ_user + μ_sub + 仰角 + 多普勒**（2N+3 维） |
| 位置编码 | 固定正弦 | 固定正弦（用户 + 时间双编码） | **学习式 user-id embedding** |
| **链路类型嵌入** | **无** | **无** | **4 类 link_type embedding（独立 64 维）★** |
| **几何/物理侧信息** | **无** | **无**（只有 CNR） | **仰角 + 归一化多普勒**显式注入 token ★ |
| CNR 预处理 | [0,1] 归一化 | log + min-max 归一化 | **log + 样本内零均值单位方差**（适配 NTN 5 数量级跨度） |

**结论**：**NTN-aware token（链路类型 + 几何 + 物理侧信息）是本工作的核心方法学创新**，并且有 +3.6pp 相对 LS 性能 / SIC 失败率 −7% 的双指标证据支撑（README §8.2）。

### 3.4 损失函数差异

| 项 | Dong WCNC '24 | Dong TCCN '25 时变 | **本工作** |
|---|---|---|---|
| BCE / CE 主项 | row-wise CE | row-wise CE | **逐元素 BCE**（适配可微输出，便于后续无监督扩展） |
| 列约束 | MSE_col（λ=10） | L_struct 含列约束 | **MSE_col（λ=10）** |
| 行约束 | **无**（softmax 隐式） | **是**（L_struct 加入 sum=1 项） | **是**（λ=5）|
| 时间稳定性损失 | — | 是（L_temp） | 不适用（当前为时不变） |
| **SIC 安全约束** | **无** | **无** | 当前未加（已规划，是下一步改进项） |

**结论**：损失函数主体沿用 TCCN '25 的"双约束"设计（这一点上是骨架借鉴），但 BCE 替代 row-wise CE 给后续可微化优化留了接口。

### 3.5 训练标签差异

| 项 | Dong WCNC '24 | Dong TCCN '25 | **本工作** |
|---|---|---|---|
| 标签来源 | 穷举搜索 | 穷举搜索（时不变） + 滑窗最优（时变） | **Local-Search 伪标签** |
| 适用规模 | (8,4)、(10,5) | (10,5)、(8,4) | **(12,6)** |
| **标签合法性论证** | **无**（直接当 ground truth） | **无** | **三档穷举对照实测验证 LS gap ≤ 1.04%（§5.6）** |
| 大规模时的解法 | 矩阵扩展技巧 | 矩阵扩展 + 课程学习 | **直接用 LS 生成更大规模标签** |

**结论**：本工作的标签策略**不同**——他们用穷举（小规模可行），你用 LS（更接近实际部署规模），且做了**穷举对照实测**论证 LS 的合法性。这一项独立可发表。

### 3.6 评估指标与基线差异（**这是最容易被忽略但最关键的差异**）

| 项 | Dong WCNC '24 | Dong TCCN '25 | **本工作** |
|---|---|---|---|
| **核心评估指标** | **元素级准确率**（S 矩阵元素是否匹配标签） | 元素级准确率 + sum-rate / 穷举最优比 | **sum-rate 绝对值 + 相对 LS 百分比** |
| 是否评估 SIC 安全率 | **无** | **无** | **是**（本工作独有指标） |
| 是否评估可行率 | **无** | **是**（outage probability，但需手动 fix-up） | **是**（双约束损失 + 全局贪心投影确保 100%） |
| 推理时延评估 | **无** | 提及但无具体 ms 数据 | **是**（所有方法 ms/样本 实测） |
| **传统启发式基线对比** | **无** | **§V-A 末段一句"can be used"，未实际比较** ‼ | **是**（Random / Channel-Gap / Local-Search 三档完整对比） |
| 神经网络基线 | 无 | FCN + U-Net | 含/不含 NTN token 的 Transformer 消融 |
| 后处理 | 无（直接 argmax） | 简单 fix-up（重新分配） | **全局贪心可行投影 + 强弱用户重排** |

**结论 ★★★**：
- Dong 论文**根本没有跟传统启发式（贪心、Local-Search、匹配博弈）做实际对比**；
- 你的工作**反而做了三档启发式 + Transformer 消融的完整对照**；
- **这意味着——单论"实验严谨性"，你的实验设计比 Dong 的 IEEE 顶级期刊版还要扎实**。这是一个非常强的反质疑武器。

---

## 四、本工作三大创新点的最终定调

> 用于汇报时回应"是不是复现"的核心论证。

### 4.1 创新点 ① ：信道场景的本质扩展（最强、最难反驳）

**Dong 论文**：单一信道（Rayleigh / UMi 城市微小区），**地面网络**，单链路类型。

**本工作**：**首次在 Transformer-based NOMA 配对框架下系统建模 NTN 三类异构链路**：
- S-G（卫星–地面，600 km，仰角 20°–90°，K 因子 8–14 dB）；
- S-U（卫星–UAV，仰角 30°–90°，K 因子 12–18 dB）；
- U-G（UAV–地面，3GPP TR 36.777 LoS 概率模型 + LoS/NLoS 双态）；
- 链路混合（NTN-Mix，0.4/0.3/0.3 概率）；
- 3GPP TR 38.811 + TR 36.777 双标准合规。

**铁证**：README §3.2 + §3.3，`src/channels/ntn.py`，`outputs/figures/channels_overview.png`。

**反质疑话术**：
> *"老师，Dong 那两篇论文的信道设定本质上都是同质单分布的——WCNC '24 用 [0,1] 均匀分布合成 CNR，TCCN '25 时变实验用 3GPP UMi 全 Rayleigh，**整本期刊论文里"链路类型"根本不是一个变量**。我做的事情是把'链路类型'从 1 维（CNR 数值大小）升级到 (CNR, link_type, 几何, LoS/NLoS) 这个多维异构空间——这不是参数改动，是问题设定本身的扩展，且场景符合 3GPP NTN R17+ 标准定义的真实部署。"*

### 4.2 创新点 ② ：NTN-aware Token 设计（方法论本质创新）

**Dong 论文**：Token 仅由 CNR 行向量（K 维）+ 固定正弦位置编码构成；time-varying 版加了时间维堆叠。

**本工作**：在 Token 中**显式注入物理链路语境**：
- `link_type` 离散嵌入（4 类，每类独立 64 维）；
- 平均仰角（标量字段）；
- 平均归一化多普勒（标量字段）；
- 学习式 user-id embedding（替代固定正弦）。

**铁证**：README §4.2 五步流水线、§8.2 控制变量消融表（NTN token +3.6pp 相对 LS 性能、SIC 失败率 −7%）。

**反质疑话术**：
> *"Dong 的 token 在同质信道下只用 CNR 是合理的——CNR 数值本身就足够区分用户优劣；但 NTN 场景下 CNR 跨 5 个数量级，单纯 CNR 数值推断不出'这个用户走的是哪条链路'。我把 link_type 作为离散嵌入显式注入 token，让 self-attention 在 attention 计算之前就能获知物理链路语境。**消融实验显示这条改动让相对 LS 性能从 86.9% 提升到 90.5%（+3.6 pp），SIC 失败率从 0.145 降到 0.135（−7%）**。这两个指标同时改善（而 SIC 失败率没出现在损失函数里）说明模型从 link_type embedding 中学到了'哪些链路上配对风险高'的结构化先验，不是单纯参数容量增加。"*

### 4.3 创新点 ③ ：实验严谨性的全面提升

**Dong 论文（TCCN '25）的实验缺口**：
- 没有跟传统启发式做实际对比（仅一句"can be used as baseline"）；
- 没有 SIC 安全率指标；
- 没有 sum-rate 跨方法比较的明确数字；
- 训练标签直接当 ground truth，没有合法性论证；
- 没有推理时延的具体 ms 数据。

**本工作**：
- **5 方法完整对照**：Random / Channel-Gap / Local-Search / Transformer 消融两版（含/不含 NTN token）；
- **5 维评估指标**：sum-rate / 相对 LS / 可行率 / SIC 失败率 / 推理 ms（README §7.2）；
- **LS 伪标签合法性穷举对照实测**：(8,4)/(10,5)/(12,6) 三档，gap ≤ 1.04%（README §5.6）；
- **跨链路配对的建模假设说明**：明确"统一逻辑调度器"的简化与后续扩展方向（README §3.1）。

**反质疑话术**：
> *"Dong 的 TCCN 期刊版只跟 FCN 和 U-Net 这两个朴素神经网络比，**整本论文里没有一处实际跑过传统启发式（贪心、匹配博弈、Local-Search）做对照**。我的工作做了 Random、Channel-Gap、Local-Search 三档启发式的完整对照评估，并且实测了 (8,4)/(10,5)/(12,6) 三档的穷举 vs LS 对比，证明 LS 与全局最优的差距 ≤ 1.04%。从'实验对照的完整度'这个维度看，本工作的实验设计比 IEEE 顶级期刊版还要扎实。"*

---

## 五、汇报时如何把这三个创新点立起来

### 建议的 2 分钟陈述（背下来）

> *"老师，我先说清楚和这篇 TCCN 的关系：架构骨架——encoder-only Transformer + 行/列约束损失 + K=2N 严格配对——确实借鉴自 Dong 团队的 WCNC '24 / TCCN '25 这条线，这在我开题报告里也明确写了。但本工作不是复现，是面向 NTN 场景的方法论扩展，差异在三个维度上是实质性的——*
>
> *第一，信道场景：Dong 那两篇论文的信道设定本质上都是同质单分布的，时不变实验用 [0,1] 均匀合成，时变实验用 3GPP UMi 全 Rayleigh，'链路类型'根本不是变量。本工作建模了 NTN 三类异构链路（S-G、S-U、U-G）+ NTN-Mix 评测协议，符合 3GPP TR 38.811 和 TR 36.777 双标准。*
>
> *第二，Token 设计：Dong 的 token 只用 CNR 行向量；本工作首次在 Transformer-NOMA 框架中注入 link_type 离散嵌入 + 仰角 + 多普勒等几何/物理侧信息，消融实验给出了 +3.6 个百分点相对 LS 性能、SIC 失败率 −7% 的双指标证据。*
>
> *第三，实验严谨度：Dong TCCN 期刊版只跟 FCN 和 U-Net 比，全文没有实际跑过传统启发式做对照。本工作做了 Random、Channel-Gap、Local-Search 三档对比，并通过 (8,4)/(10,5)/(12,6) 三档穷举对照实测验证了 LS 伪标签 gap ≤ 1.04% 的合法性。*
>
> *所以——骨架借鉴是站在巨人肩膀上，但扩展维度（NTN 异构）和方法学创新（NTN-aware token）以及实验完整度都是本工作独立的贡献。"*

### 如果导师追问"那 TCCN 期刊版的 dynamic 那条线你打算怎么对接？"

> *"老师，那是我毕设第二个工作点的方向——把 Dong 的时间维扩展和我的空间维扩展合起来做'NTN 时空联合的动态资源分配'。Dong 那条线是同质信道、动态时间；我这条线是异构信道、静态时间；两条线交叉点是异构信道 + 动态时间，正好是真实 LEO 过顶（每 5–10 分钟一次仰角变化 + 多普勒漂移）的物理场景。这就是为什么我现在选他的 TCCN '25 做分享——它给我的第二个工作点提供了直接的方法论参考。"*

---

## 六、Dong 团队后续工作的演化提示（备查）

为了让你掌握全局视野，作者团队从 2024 至今的演化时间线：

| 时间 | 论文 | 会议/期刊 | 核心增量 |
|---|---|---|---|
| 2024.04 | Transformer-Driven RA for Multi-Carrier NOMA | IEEE WCNC | 起点：encoder-only Transformer + CE+列约束损失 |
| 2024.05 | Leveraging Transformers for Enhanced RA | IEEE ICMLCN | ML 视角增强版（D2D 场景） |
| 2025.03 | Diffusion Probabilistic Models for RA | IEEE WCNC | 从 Transformer 转向 Diffusion |
| 2025.06 | Deep Diffusion for RA in MC-NOMA | IEEE ICC | Diffusion 扩展版 |
| 2025.06 | Transformer-Enhanced SIC for NOMA | IEEE ICC | SIC 解码侧 Transformer |
| **2025.12** | **Transformer-Based Dynamic RA for NOMA** | **IEEE TCCN** | **本文档主推：动态信道 + 分层时间 attention + 切换代价** |

**两个值得借鉴的方向**：
1. **Diffusion 替代 Transformer**（2025.03、2025.06 两篇）——可作为你毕设的"未来工作"方向；
2. **SIC 解码侧 Transformer**（2025.06 ICC 那篇）——直接对接你 README §8.5 提到的"SIC 失败率高"的短板。

---

## 七、文档索引

`docs/` 目录已整理的材料：

| 文件 | 用途 |
|---|---|
| `01_导师质疑分析与汇报材料.md` | 应对导师质疑的全套话术、4 角度论证、5 创新点防御体系 |
| `02_Dong2025_TCCN_精读笔记与创新点对比.md` | **本文档**：TCCN '25 精读 + 与本工作的差异详尽对比 |
| `附录A_TCCN25_全文文本.txt` | TCCN '25 论文 16 页提取的全文文本（pdfplumber 抽取） |
| `附录B_WCNC24_全文文本.txt` | WCNC '24 论文 6 页提取的全文文本 |

`references/` 目录保留：原始 PDF 文本提取产物（用于后续二次精读）。

---

*文档生成日期：2026-06-01*
*建议汇报前阅读顺序：本文档 §三、§四、§五 → 01 文档 §五（创新点防御） → 反复脱稿话术 §五。*
