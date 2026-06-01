# docs 目录索引

毕设第一个工作点（NTN 场景下基于 Transformer 的 NOMA 用户配对）的所有汇报与防御材料统一收纳。

## 文档清单

| 编号 | 文件 | 用途 | 何时读 |
|---|---|---|---|
| 01 | [01_导师质疑分析与汇报材料.md](./01_导师质疑分析与汇报材料.md) | 应对导师两类核心质疑的话术 + 4 角度论证 + 5 创新点防御 | **每次汇报前 1 小时通读** |
| 02 | [02_Dong2025_TCCN_精读笔记与创新点对比.md](./02_Dong2025_TCCN_精读笔记与创新点对比.md) | TCCN '25 论文逐节精读 + 与本工作的 6 维差异对比 + 创新点定调 | **汇报前一天通读** |
| A | [附录A_TCCN25_全文文本.txt](./附录A_TCCN25_全文文本.txt) | TCCN '25 论文 16 页 pdfplumber 抽取的全文文本 | 备查、二次精读 |
| B | [附录B_WCNC24_全文文本.txt](./附录B_WCNC24_全文文本.txt) | WCNC '24 会议版 6 页全文文本 | 备查 |

## 主线问题与对应文档

### 问题 1：导师质疑"做法上时延没有提升、准确率不如启发式强基线"

→ 文档 01 §一（直面质疑）+ §二（4 角度论证）+ §六（一句话总结）。

**关键回应路径**：
- 角度①：当前是 feasibility study，可行率 100% + NTN-token 消融 +3.6pp 已经是独立贡献；
- 角度②：K=12 是开发态，K=16/20 + OOD 才是论证规模；
- 角度③：性能差距是 roadmap 入口（LS 不是天花板，无监督微调可越过）；
- 角度④：SIC 失败率高是损失设计问题，加可微 SIC 损失即可。

### 问题 2：导师质疑"是不是在复现 Dong 论文"

→ 文档 01 §五（5 创新点防御）+ 文档 02 §四（创新点最终定调）+ 文档 02 §五（汇报话术）。

**关键回应路径**：
- 信道场景：Dong 单一同质信道 vs 本工作 3 类 NTN 异构链路 + NTN-Mix；
- Token 设计：Dong 仅 CNR vs 本工作注入 link_type / 仰角 / 多普勒（消融 +3.6pp）；
- 实验严谨度：Dong TCCN 期刊版没跟启发式实际对比 vs 本工作 3 档启发式 + 穷举对照实测。

### 问题 3：本周需要分享一篇启发性论文

→ 文档 02 §一（论文基本信息）+ §二（论文主要内容梳理）。

**推荐分享论文**：
> *Transformer-Based Dynamic Resource Allocation for Multi-Carrier NOMA Systems*
> Liang Dong, Jun Huang, Robert W. Heath Jr.
> **IEEE TCCN, vol. 12, pp. 4926–4941, December 2025.**
> DOI: `10.1109/TCCN.2025.3645467`

理由：
- 通信 + NOMA + Transformer + 6 个月内最新 + IEEE 旗舰期刊（IF≈7）；
- Heath 是 IEEE Fellow（图灵奖级影响力），权威性满分；
- **第一作者就是本工作引用的初版构思来源**——同一研究脉络的最新整合，呈现完整演化关系。

## 配套源数据索引

| 数据 | 位置 |
|---|---|
| 主结果表（5 方法对照） | `outputs/logs/demo/eval_table.{md,csv}` |
| 训练历史 | `outputs/logs/demo/history.json` |
| 信道分布检验 | `outputs/figures/channels_overview.png` |
| sum-rate 柱状图 | `outputs/figures/fig_sum_rate_bar.png` |
| 相对 LS 柱状图 | `outputs/figures/fig_rel_to_ls_bar.png` |
| SIC 失败率 | `outputs/figures/fig_sic_fail_bar.png` |
| 推理延迟 | `outputs/figures/fig_latency_bar.png` |
| 综合面板 | `outputs/figures/fig_summary_panel.png` |
| 穷举对照实测 | `scripts/benchmark_exhaustive.py` 控制台输出 |
| Dong 2025 TCCN 论文 PDF | `Transformer-Based_Dynamic_Resource_Allocation_for_Multi-Carrier_NOMA_Systems.pdf`（项目根） |
| Dong 2024 WCNC 论文 PDF | `/Users/ruizhili/Desktop/论文/demo1/Transformer-Driven_Resource_Allocation_for_Enhanced_Multi-Carrier_NOMA_Downlink.pdf` |

## 推荐使用流程

**汇报前 1 周**：把文档 02 通读一遍，对 Dong 论文的方法、实验、贡献做到能不看材料口述。

**汇报前 1 天**：再读文档 01 + 文档 02 §四、§五，把"3 个创新点"和"2 分钟陈述"背到流利。

**汇报当天**：随身带一份打印的文档 02 §三（差异对比表），如果导师追问可以直接翻给他看。

**汇报后**：根据导师反馈，更新文档 01 末尾的"导师实际提问与应答"日志（建议自己补一节）。

---

*文档生成日期：2026-06-01*
