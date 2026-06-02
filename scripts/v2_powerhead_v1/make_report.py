"""Aggregate overnight-C results into a single comparison_report_C.md."""
from __future__ import annotations

import csv
import time
from pathlib import Path

OUT_DIR = Path("outputs/overnight_C")
REPORT = OUT_DIR / "comparison_report_C.md"
RUN_LOG = OUT_DIR / "logs" / "run.log"

# Source of truth: existing overnight results (warm-start / LS / etc.) and
# the new C1/C2/C3 csvs.
EXISTING = Path("outputs/overnight/logs/step1_warmstart_eval.csv")


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _fmt(v, n=3) -> str:
    if v == "" or v is None:
        return "—"
    try:
        return f"{float(v):.{n}f}"
    except Exception:
        return str(v)


def _rel(r) -> str:
    try:
        return f"{float(r['rel_to_local_search']) * 100:.1f}%"
    except Exception:
        return "—"


def main() -> None:
    lines = []
    lines.append("# 一夜 C 方案（PowerHead 联合输出）汇总报告\n\n")
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    lines.append("> 本次实验在 Transformer 输出头之外新增 PowerHead，让模型同时输出"
                 "**配对矩阵 + 每个用户/子载波的功率分配系数 α_strong**。\n")
    lines.append("> 训练损失改为可微 sum-rate（最大化）+ BCE 锚（稳定）+ 行列约束。\n")
    lines.append("> 与现有 `outputs/overnight/` 完全隔离；如需丢弃：")
    lines.append("`git reset --hard 9de13aa && rm -rf outputs/overnight_C/`\n\n")

    # ---------- variant tables ----------
    lines.append("## 1. 三个变体各自结果\n\n")
    for var in ("C1", "C2", "C3"):
        csvf = OUT_DIR / "logs" / f"{var}_eval.csv"
        descs = {
            "C1": "保守：lambda_sr=0.2, lambda_bce=1.0, 无 SIC 损失",
            "C2": "标准：lambda_sr=1.0, lambda_bce=0.5, 无 SIC 损失",
            "C3": "激进：lambda_sr=1.0, lambda_bce=0.5, lambda_sic=50",
        }
        lines.append(f"### {var} — {descs[var]}\n\n")
        rows = _read(csvf)
        if not rows:
            lines.append("❌ 该变体未产出结果。\n\n")
            continue
        lines.append("| 方法 | sum-rate | 相对 LS | SIC失败率 | ms/样本 |\n")
        lines.append("|---|---|---|---|---|\n")
        for r in rows:
            lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} ± {_fmt(r['sum_rate_std'])} "
                         f"| {_rel(r)} | {_fmt(r['sic_fail_rate'])} | {_fmt(r['inference_ms_per_sample'])} |\n")
        lines.append("\n")
        lines.append(f"训练曲线: `outputs/overnight_C/figures/{var}_training_curve.png`\n\n")

    # ---------- the killer comparison ----------
    lines.append("## 2. 关键对比：能否综合碾压 LS？\n\n")
    lines.append("**目标**：sum-rate ≥ LS（4.813）AND SIC ≤ LS（0.003）AND 延迟 < LS（7.70 ms）。\n\n")

    lines.append("| 方法（来源）| sum-rate | SIC失败率 | 延迟 (ms) | 综合碾压 LS？ |\n")
    lines.append("|---|---|---|---|---|\n")

    # LS reference
    ls_sr, ls_sic, ls_ms = 4.813, 0.003, 7.70
    lines.append(f"| Local-Search（基准） | {ls_sr:.3f} | {ls_sic:.3f} | {ls_ms:.2f} | — |\n")

    # warm-start results from previous run
    s1 = _read(EXISTING)
    for r in s1:
        if "Transformer" in r["method"]:
            sr = float(r["sum_rate_mean"])
            si = float(r["sic_fail_rate"])
            ms = float(r["inference_ms_per_sample"])
            crush = "✅" if (sr >= ls_sr and si <= ls_sic and ms < ls_ms) else "❌"
            lines.append(f"| {r['method']} (Step 1) | {sr:.3f} | {si:.3f} | {ms:.2f} | {crush} |\n")

    # all C variants
    for var in ("C1", "C2", "C3"):
        rows = _read(OUT_DIR / "logs" / f"{var}_eval.csv")
        for r in rows:
            if "Transformer+α" in r["method"]:
                sr = float(r["sum_rate_mean"])
                si = float(r["sic_fail_rate"])
                ms = float(r["inference_ms_per_sample"])
                crush = "✅" if (sr >= ls_sr and si <= ls_sic and ms < ls_ms) else "❌"
                lines.append(f"| {r['method']} | {sr:.3f} | {si:.3f} | {ms:.2f} | {crush} |\n")
    lines.append("\n")

    lines.append("**判读规则**：✅ = 同时满足三个条件（精度持平或更高 + SIC 持平或更低 + 延迟严格更低）。\n\n")

    # ---------- run log tail ----------
    lines.append("## 3. 运行时间线（最后 80 行）\n\n```\n")
    if RUN_LOG.exists():
        tail = RUN_LOG.read_text().splitlines()[-80:]
        lines.append("\n".join(tail) + "\n")
    lines.append("```\n\n")

    lines.append("---\n\n")
    lines.append("## 4. 早上你看了这份报告之后\n\n")
    lines.append("- 如果上面表里出现了 ✅，**那一行就是你和导师对话的弹药**——\n")
    lines.append("  ：'老师，加上 PowerHead 后的模型 X 在 sum-rate / SIC / 延迟三个维度同时超过 LS。'\n")
    lines.append("- 如果全部 ❌，看 sum-rate 最高的那一行——\n")
    lines.append("  哪怕没有同时满足三个条件，PowerHead 这条路的方法论价值（联合输出，对应 TCCN'25 升级方向）\n")
    lines.append("  仍然成立，可以写进论文。\n")
    lines.append("- 如果某个 variant 在表里**完全缺失**，去看 `outputs/overnight_C/logs/run.log` 找失败原因。\n")
    lines.append("\n")
    lines.append("**回退命令**：\n```bash\ngit reset --hard 9de13aa\nrm -rf outputs/overnight_C/\n```\n")

    REPORT.write_text("".join(lines))
    print(f"[report] saved -> {REPORT}")


if __name__ == "__main__":
    main()
