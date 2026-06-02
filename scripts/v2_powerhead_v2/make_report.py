"""Aggregate overnight-C2 results into comparison_report_C2.md."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

OUT_DIR = Path("outputs/overnight_C2")
REPORT = OUT_DIR / "comparison_report_C2.md"


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _fmt(v, n=3):
    try:
        return f"{float(v):.{n}f}"
    except Exception:
        return str(v) if v else "—"


def _rel(r):
    try:
        return f"{float(r['rel_to_local_search']) * 100:.1f}%"
    except Exception:
        return "—"


def main():
    lines = []
    lines.append("# Overnight-C2: PowerHead with NOMA-compliant α range\n\n")
    lines.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    lines.append("> 修正了 C 方案的 BUG：α 上界限制在 [0.45, 0.30, 0.45] 三档，"
                 "保证 α_strong < α_weak 的 NOMA 合规假设。\n")
    lines.append("> 关键诊断指标：**α_std**。如果接近 0 说明模型仍崩到常数；"
                 "显著大于 0 说明模型在做动态分配。\n\n")

    # alpha statistics per variant
    lines.append("## 1. α 学习诊断（看模型有没有学到动态分配）\n\n")
    lines.append("| 变体 | α 范围 | 最终 α mean | 最终 α std | 评价 |\n|---|---|---|---|---|\n")
    for var, rng in [("C1p", "[0.05, 0.45]"), ("C2p", "[0.05, 0.30]"), ("C3p", "[0.05, 0.45] + SIC=50")]:
        hist_path = OUT_DIR / "logs" / f"{var}_history.json"
        if not hist_path.exists():
            lines.append(f"| {var} | {rng} | — | — | ❌ 缺失 |\n")
            continue
        h = json.loads(hist_path.read_text())
        am = h["alpha_mean"][-1] if h["alpha_mean"] else float("nan")
        ast = h["alpha_std"][-1] if h["alpha_std"] else float("nan")
        if ast > 0.05:
            verdict = "✅ 学到动态分配"
        elif ast > 0.01:
            verdict = "⚠️ 弱动态"
        else:
            verdict = "❌ 仍崩到常数"
        lines.append(f"| {var} | {rng} | {am:.4f} | {ast:.4f} | {verdict} |\n")
    lines.append("\n")

    # per-variant results
    lines.append("## 2. 各变体详细结果\n\n")
    for var in ("C1p", "C2p", "C3p"):
        csvf = OUT_DIR / "logs" / f"{var}_eval.csv"
        lines.append(f"### {var}\n\n")
        rows = _read(csvf)
        if not rows:
            lines.append("❌ 缺失\n\n")
            continue
        lines.append("| 方法 | sum-rate | 相对 LS(α=0.25) | SIC失败率 | ms/样本 |\n|---|---|---|---|---|\n")
        for r in rows:
            lines.append(f"| {r['method']} | {_fmt(r['sum_rate_mean'])} ± {_fmt(r['sum_rate_std'])} "
                         f"| {_rel(r)} | {_fmt(r['sic_fail_rate'])} | {_fmt(r['inference_ms_per_sample'])} |\n")
        lines.append(f"\n训练曲线：`outputs/overnight_C2/figures/{var}_training_curve.png`\n\n")

    # killer table
    lines.append("## 3. 关键对比：综合性能 vs LS(α=0.25)\n\n")
    lines.append("**目标**：sum-rate ≥ 4.813 AND SIC ≤ 0.003 AND 延迟 < 7.70 ms\n\n")
    lines.append("| 方法 | sum-rate | SIC | ms | 综合碾压？ |\n|---|---|---|---|---|\n")

    ls_sr, ls_sic, ls_ms = 4.813, 0.003, 7.70
    lines.append(f"| Local-Search (α=0.25) 基准 | {ls_sr:.3f} | {ls_sic:.3f} | {ls_ms:.2f} | — |\n")

    # warm-start results from previous overnight
    s1 = _read(Path("outputs/overnight/logs/step1_warmstart_eval.csv"))
    for r in s1:
        if "Transformer + LS" in r["method"]:
            sr = float(r["sum_rate_mean"]); si = float(r["sic_fail_rate"])
            ms = float(r["inference_ms_per_sample"])
            crush = "✅" if (sr >= ls_sr and si <= ls_sic and ms < ls_ms) else "❌"
            lines.append(f"| {r['method']} (no power) | {sr:.3f} | {si:.3f} | {ms:.2f} | {crush} |\n")

    # C2 corrected results
    for var in ("C1p", "C2p", "C3p"):
        rows = _read(OUT_DIR / "logs" / f"{var}_eval.csv")
        for r in rows:
            if "Transformer+α" in r["method"] or "LS pairs + learned α" in r["method"]:
                sr = float(r["sum_rate_mean"]); si = float(r["sic_fail_rate"])
                ms = float(r["inference_ms_per_sample"])
                crush = "✅" if (sr >= ls_sr and si <= ls_sic and ms < ls_ms) else "❌"
                lines.append(f"| {r['method']} | {sr:.3f} | {si:.3f} | {ms:.2f} | {crush} |\n")
    lines.append("\n")
    lines.append("**判读规则**：✅ = sum-rate ≥ 4.813 且 SIC ≤ 0.003 且 ms < 7.70。\n\n")

    # interpretation aid
    lines.append("## 4. 怎么读这份报告\n\n")
    lines.append("1. **先看第 1 节 α_std**——这是诊断模型是否真的学到动态分配。\n"
                 "   - 如果 α_std > 0.05：模型确实在按子载波动态调整 α，提升是真实的。\n"
                 "   - 如果 α_std < 0.01：模型只是把 α 推到某个固定值，提升来自'换了 α 常数'。\n")
    lines.append("2. **看 'LS pairs + learned α' 行**：这一行的 sum-rate 应该接近 'Transformer+α (model)' 的 sum-rate；\n"
                 "   - 如果两者很接近，说明提升主要来自 α，不来自神经网络的配对决策\n"
                 "   - 如果 Transformer 行明显更高，说明神经网络做了更好的配对\n")
    lines.append("3. **如果有 ✅ 出现**：这才是真正可向导师汇报的综合碾压数字。\n\n")

    REPORT.write_text("".join(lines))
    print(f"saved -> {REPORT}")

    # Also generate the all-methods bar chart (same style as
    # outputs/overnight/figures/fig_sic_compare_all.png).
    try:
        import subprocess, sys
        subprocess.run(
            [sys.executable, "scripts/v2_powerhead_v2/plot_bars.py"],
            check=False,
        )
    except Exception as e:
        print(f"plot_bars failed: {e}")


if __name__ == "__main__":
    main()
