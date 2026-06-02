#!/usr/bin/env bash
# Overnight-C master: train C1 -> C2 -> C3 in sequence, then build report.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
mkdir -p outputs/overnight_C/logs
LOG="outputs/overnight_C/logs/run.log"
PY="$HOME/miniforge3/envs/topic1-ntn/bin/python"

ts() { date "+%Y-%m-%d %H:%M:%S"; }
note() { echo "[master $(ts)] $*" | tee -a "$LOG"; }

CAFF=""
if command -v caffeinate >/dev/null 2>&1; then CAFF="caffeinate -i"; fi

note "============================================================"
note "Overnight-C run START   |   pwd=$ROOT"
note "Strategy: 3 PowerHead variants (C1 conservative, C2 standard, C3 aggressive)"
note "============================================================"

run_variant () {
    local var="$1"
    note "------------------------------------------------------------"
    note "$var  start"
    note "------------------------------------------------------------"
    local t0=$(date +%s)
    $CAFF "$PY" scripts/v2_powerhead_v1/train_power.py --variant "$var" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    local dt=$(( $(date +%s) - t0 ))
    if [ $rc -eq 0 ]; then
        note "$var DONE in ${dt}s"
    else
        note "$var FAILED (rc=$rc) after ${dt}s — continuing"
    fi
}

run_variant C1
run_variant C2
run_variant C3

note "------------------------------------------------------------"
note "Generating final report ..."
note "------------------------------------------------------------"
"$PY" scripts/v2_powerhead_v1/make_report.py 2>&1 | tee -a "$LOG"

note "Committing overnight-C results to git ..."
git add -A 2>&1 | tee -a "$LOG"
git -c user.email="local@snapshot" -c user.name="local-snapshot" \
    commit -m "overnight-C: PowerHead joint pair+power exploration (C1/C2/C3)" 2>&1 | tee -a "$LOG" || true
git log --oneline -5 2>&1 | tee -a "$LOG"

note "============================================================"
note "Overnight-C run COMPLETE"
note "  Report: outputs/overnight_C/comparison_report_C.md"
note "============================================================"
