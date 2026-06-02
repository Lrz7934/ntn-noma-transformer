"""Overnight Step 5: aggregate everything into a single comparison report.

Reads:
  outputs/logs/demo/eval_table.csv            (existing baseline; READ ONLY)
  outputs/overnight/logs/step{1,2,3,4}_*.csv  (new results)
  outputs/overnight/logs/run.log              (timeline)

Writes:
  outputs/overnight/comparison_report.md
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

OUT_DIR = Path("outputs/overnight")
REPORT = OUT_DIR / "comparison_report.md"

EXISTING_CSV = Path("outputs/logs/demo/eval_table.csv")
STEP1_CSV = OUT_DIR / "logs" / "step1_warmstart_eval.csv"
STEP2_CSV = OUT_DIR / "logs" / "step2_sic_eval.csv"
STEP3_CSV = OUT_DIR / "logs" / "step3_scaling.csv"
STEP4_CSV = OUT_DIR / "logs" / "step4_ood.csv"
RUN_LOG = OUT_DIR / "logs" / "run.log"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _fmt(v, n=3) -> str:
    if v is None or v == "":
        return "—"
    try:
        f = float(v)
        return f"{f:.{n}f}"
    except (TypeError, ValueError):
        return str(v)


def main() -> int:
    lines: list[str] = []
    lines.append(f"# 一夜实验汇总报告\n\n")
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    lines.append("> 所有新增结果均与现有 `outputs/logs/demo/eval_table.md` 严格隔离，")
    lines.append("现有产物完全未被修改。如需丢弃本次实验：")
    lines.append("`git reset --hard be100b7 && rm -rf outputs/overnight/`\n\n")

    lines.append("---\n\n## 0. 各步状态汇总\n\n")
    status_rows = [
        ("Step 1", "Transformer → LS warm-start", STEP1_CSV),
        ("Step 2", "Transformer + SIC 可微损失", STEP2_CSV),
        ("Step 3", "K=8/12/16 scaling", STEP3_CSV),
        ("Step 4", "OOD 链路混合比", STEP4_CSV),
    ]
    lines.append("| 步骤 | 内容 | 状态 | 输出 |\n|---|---|---|---|\n")
    for sid, sname, csv_path in status_rows:
        if csv_path.exists():
            n = len(_read_csv(csv_path))
            lines.append(f"| {sid} | {sname} | ✅ 完成 ({n} 行) | `{csv_path.relative_to(Path.cwd()) if csv_path.is_absolute() else csv_path}` |\n")
        else:
            lines.append(f"| {sid} | {sname} | ❌ 缺失/失败 | — |\n")
    lines.append("\n")

    # ----------- Step 1 table ------------------------------------------------
    s1 = _read_csv(STEP1_CSV)
    existing = _read_csv(EXISTING_CSV)
    lines.append("## 1. Step 1：Transformer → LS 热启动\n\n")
    lines.append("**关键问题**：把 Transformer 的输出当作 Local-Search 的初始点，")
    lines.append("能否同时打掉导师的两个质疑（精度低于 LS + 时延不显著低于 LS）？\n\n")
    if s1:
        lines.append("| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |\n|---|---|---|---|---|\n")
        for r in s1:
            rel = "—"
            try:
                rel = f"{float(r['rel_to_local_search']) * 100:.1f}%"
            except Exception:
                pass
            lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} ± {_fmt(r['sum_rate_std'])} "
                         f"| {rel} | {_fmt(r['sic_fail_rate'])} | {_fmt(r['inference_ms_per_sample'])} |\n")
        lines.append("\n配图：`outputs/overnight/figures/fig_warmstart_bar.png`\n\n")
    else:
        lines.append("（Step 1 未产出结果，请查看 `run.log`）\n\n")

    # ----------- Step 2 table ------------------------------------------------
    s2 = _read_csv(STEP2_CSV)
    lines.append("## 2. Step 2：Transformer + SIC 可微损失（重训）\n\n")
    lines.append("**关键问题**：SIC 失败率高（0.135）是否能通过显式损失项压下来？\n\n")
    if s2:
        lines.append("| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |\n|---|---|---|---|---|\n")
        for r in s2:
            rel = "—"
            try:
                rel = f"{float(r['rel_to_local_search']) * 100:.1f}%"
            except Exception:
                pass
            lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} ± {_fmt(r['sum_rate_std'])} "
                         f"| {rel} | {_fmt(r['sic_fail_rate'])} | {_fmt(r['inference_ms_per_sample'])} |\n")
        lines.append("\n配图：`outputs/overnight/figures/fig_sic_compare.png`, ")
        lines.append("`outputs/overnight/figures/sic_training_curve.png`\n\n")
    else:
        lines.append("（Step 2 未产出结果，请查看 `run.log`）\n\n")

    # ----------- Step 3 table ------------------------------------------------
    s3 = _read_csv(STEP3_CSV)
    lines.append("## 3. Step 3：K-scaling（K=8/12/16）\n\n")
    lines.append("**关键问题**：当 K 增大，LS 的 swap 复杂度 O(N³) 是否真的让"
                 "Transformer 的时延剪刀差打开？\n\n")
    if s3:
        # group by K
        from collections import defaultdict
        by_K = defaultdict(list)
        for r in s3:
            by_K[int(r["K"])].append(r)
        for K in sorted(by_K.keys()):
            lines.append(f"### K = {K}, N = {K // 2}\n\n")
            lines.append("| 方法 | sum-rate | 相对 LS | ms/样本 |\n|---|---|---|---|\n")
            for r in by_K[K]:
                rel = "—"
                try:
                    rel = f"{float(r['rel_to_local_search']) * 100:.1f}%"
                except Exception:
                    pass
                lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} "
                             f"| {rel} | {_fmt(r['inference_ms_per_sample'])} |\n")
            lines.append("\n")
        lines.append("配图：`outputs/overnight/figures/fig_scaling_sumrate.png`, ")
        lines.append("`outputs/overnight/figures/fig_scaling_latency.png`\n\n")
    else:
        lines.append("（Step 3 未产出结果，请查看 `run.log`）\n\n")

    # ----------- Step 4 table ------------------------------------------------
    s4 = _read_csv(STEP4_CSV)
    lines.append("## 4. Step 4：OOD 链路混合比泛化\n\n")
    lines.append("**关键问题**：在卫星偏多 (0.7/0.2/0.1) 或 UAV 偏多 (0.1/0.1/0.8) "
                 "的链路分布下，模型相对 LS 的差距如何变化？\n\n")
    if s4:
        from collections import defaultdict
        by_d = defaultdict(list)
        for r in s4:
            by_d[r["distribution"]].append(r)
        for d in by_d:
            lines.append(f"### {d}\n\n")
            lines.append("| 方法 | sum-rate | 相对 LS | SIC失败率 |\n|---|---|---|---|\n")
            for r in by_d[d]:
                rel = "—"
                try:
                    rel = f"{float(r['rel_to_local_search']) * 100:.1f}%"
                except Exception:
                    pass
                lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} "
                             f"| {rel} | {_fmt(r['sic_fail_rate'])} |\n")
            lines.append("\n")
        lines.append("配图：`outputs/overnight/figures/fig_ood_bar.png`\n\n")
    else:
        lines.append("（Step 4 未产出结果，请查看 `run.log`）\n\n")

    # ----------- 新旧对照 -----------------------------------------------------
    lines.append("## 5. 与现有主结果对照（README §7.2 vs 新跑）\n\n")
    if existing:
        lines.append("现有主结果（READ ONLY）：\n\n")
        lines.append("| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |\n|---|---|---|---|---|\n")
        for r in existing:
            rel = "—"
            try:
                rel = f"{float(r['rel_to_local_search']) * 100:.1f}%"
            except Exception:
                pass
            lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} ± {_fmt(r['sum_rate_std'])} "
                         f"| {rel} | {_fmt(r['sic_fail_rate'])} | {_fmt(r['inference_ms_per_sample'])} |\n")
        lines.append("\n")
    else:
        lines.append("（未找到 `outputs/logs/demo/eval_table.csv`）\n\n")

    # ----------- 早上行动建议 -------------------------------------------------
    lines.append("## 6. 早上行动建议\n\n")
    lines.append("1. **先看 Step 1 结果**：如果 `Transformer + LS (2 sweeps)` 行的 "
                 "sum-rate ≥ Local-Search 且 ms/样本 < Local-Search，"
                 "**这一行就能直接打掉导师两条质疑**，是性价比最高的产出。\n")
    lines.append("2. **看 Step 2 的 SIC 失败率**：如果新模型的 SIC 失败率从 0.135 降到"
                 " < 0.05，可以独立成一个论文小节"
                 "（\"NTN-aware Transformer 配合 SIC 软损失\"）。\n")
    lines.append("3. **看 Step 3 的 latency 图**：如果在 K=16 处 LS 的延迟显著高于 "
                 "Transformer，剪刀差打开——这是论文里最有说服力的图之一。\n")
    lines.append("4. **看 Step 4 的 OOD 表**：如果 Transformer 在 OOD 分布上"
                 "相对 LS 比例没怎么掉，说明 NTN token 学到了结构性先验，"
                 "可以单独成段。\n\n")
    lines.append("**回退命令**（不满意所有结果时）：\n```bash\n")
    lines.append("git reset --hard be100b7\n")
    lines.append("rm -rf outputs/overnight/\n")
    lines.append("```\n\n")

    # ----------- 运行时间线 ---------------------------------------------------
    lines.append("## 7. 运行时间线（最后 60 行）\n\n```\n")
    if RUN_LOG.exists():
        tail = RUN_LOG.read_text().splitlines()[-60:]
        lines.append("\n".join(tail) + "\n")
    lines.append("```\n")

    REPORT.write_text("".join(lines))
    print(f"[report] saved -> {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
