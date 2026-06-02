# Scripts layout

Scripts are organised by version. Each subdirectory corresponds to one git
tag and contains the scripts that produced that version's results.

## Layout

```
scripts/
  # General-purpose, not tied to a specific version
  train.py                       Training entry (v0 baseline framework, reusable)
  eval_only.py                   Evaluation entry (v0 baseline framework)
  benchmark_exhaustive.py        Exhaustive-search comparison (used for §5.6 validation)
  smoke_test_pipeline.py         Pipeline smoke test
  visualize_channels.py          Channel CNR distribution plots
  visualize_results.py           Training-history / result plots
  plot_all_methods.py            Cross-version aggregate plot (reads CSVs from v0..v4)

  v1_overnight_warmstart/        Tag v1-overnight-warmstart (+ v1.1-overnight-replot)
    step1_warmstart.py           Transformer + LS warm-start evaluation
    step2_train_sic.py           SIC soft loss training
    step3_scaling.py             K=8/12/16 scaling
    step4_ood.py                 OOD link-mix evaluation
    make_report.py               Aggregate Step 1-4 report
    run_all.sh                   Master driver
    replot_sic.py                v1.1: all-methods SIC compare figure

  v2_powerhead_v1/               Tag v2-powerhead-v1 (FAILED, alpha hit 0.50)
    train_power.py               TransformerWithPower training (C1/C2/C3 variants)
    make_report.py
    run_all.sh

  v2_powerhead_v2/               Tag v2-powerhead-v2 (FAILED, NOMA-compliant alpha)
    train_power.py               TransformerWithPower with alpha in [0.05, 0.45] etc.
    make_report.py
    plot_bars.py
    run_all.sh

  v3_alpha_sweep/                Tag v3-alpha-sweep
    alpha_sweep.py               Fixed-alpha sweep diagnostic (no training)

  v4_sic_repair/                 Tag v4-sic-repair (CURRENT MAIN LINE)
    eval_sic_repair.py           SIC-aware light repair evaluation
```

## How to run

All scripts can be invoked from the project root (NOT from the script's
directory). They use `Path(__file__).resolve().parent.parent.parent` to find
the project root and add it to `sys.path`.

Examples:

```bash
# v4 main result
python scripts/v4_sic_repair/eval_sic_repair.py

# v3 alpha sweep
python scripts/v3_alpha_sweep/alpha_sweep.py

# v1 overnight pipeline
bash scripts/v1_overnight_warmstart/run_all.sh

# Aggregate plot across all versions
python scripts/plot_all_methods.py
```

## Which version produced which results

| Output directory                  | Produced by               | Tag                       |
|-----------------------------------|---------------------------|---------------------------|
| `outputs/checkpoints/demo/`       | `scripts/train.py`        | v0-baseline               |
| `outputs/logs/demo/`              | `scripts/eval_only.py`    | v0-baseline               |
| `outputs/figures/fig_*.png`       | `scripts/visualize_*.py`  | v0-baseline               |
| `outputs/overnight/`              | `scripts/v1_*/run_all.sh` | v1-overnight-warmstart    |
| `outputs/overnight_C/`            | `scripts/v2_powerhead_v1/run_all.sh` | v2-powerhead-v1 |
| `outputs/overnight_C2/`           | `scripts/v2_powerhead_v2/run_all.sh` | v2-powerhead-v2 |
| `outputs/alpha_sweep/`            | `scripts/v3_alpha_sweep/alpha_sweep.py` | v3-alpha-sweep |
| `outputs/sic_repair/`             | `scripts/v4_sic_repair/eval_sic_repair.py` | v4-sic-repair |

## Old paths (pre-reorganisation, June 2)

If you encounter docstrings or report files referencing old paths like
`scripts/overnight_step1_warmstart.py`, those are pre-2026-06-02 names. The
mapping is:

| Old path                                    | New path                                            |
|---------------------------------------------|-----------------------------------------------------|
| `scripts/overnight_step{1,2,3,4}_*.py`      | `scripts/v1_overnight_warmstart/step{1,2,3,4}_*.py` |
| `scripts/overnight_make_report.py`          | `scripts/v1_overnight_warmstart/make_report.py`     |
| `scripts/overnight_run_all.sh`              | `scripts/v1_overnight_warmstart/run_all.sh`         |
| `scripts/overnight_replot_sic.py`           | `scripts/v1_overnight_warmstart/replot_sic.py`      |
| `scripts/overnight_c_*.{py,sh}`             | `scripts/v2_powerhead_v1/*.{py,sh}`                 |
| `scripts/overnight_c2_*.{py,sh}`            | `scripts/v2_powerhead_v2/*.{py,sh}`                 |
| `scripts/alpha_sweep.py`                    | `scripts/v3_alpha_sweep/alpha_sweep.py`             |
| `scripts/eval_sic_repair.py`                | `scripts/v4_sic_repair/eval_sic_repair.py`          |

Use `git log --follow <new-path>` to see the full pre-rename history.
