#!/usr/bin/env bash
# Overnight master script: Step 1 -> 2 -> 3 -> 4 -> report.
# Each step is allowed to fail independently — we always continue to the next.
# Wrapped in caffeinate to prevent macOS from sleeping during long training.

set -u   # do NOT use set -e; we want to continue on per-step failure.

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
mkdir -p outputs/overnight/logs
LOG="outputs/overnight/logs/run.log"

# Use the topic1-ntn conda env's python directly (we're not necessarily in
# an activated shell when launched in background).
PY="$HOME/miniforge3/envs/topic1-ntn/bin/python"
if [ ! -x "$PY" ]; then
    echo "[master ERROR] python not found at $PY" | tee -a "$LOG"
    exit 1
fi

ts() { date "+%Y-%m-%d %H:%M:%S"; }
note() { echo "[master $(ts)] $*" | tee -a "$LOG"; }

note "============================================================"
note "Overnight run START   |   pwd=$ROOT"
note "============================================================"

# Make sure macOS does not sleep while training.
CAFF=""
if command -v caffeinate >/dev/null 2>&1; then
    CAFF="caffeinate -i"
    note "using caffeinate to prevent sleep"
fi

run_step () {
    local name="$1"
    local script="$2"
    note "------------------------------------------------------------"
    note "$name  ->  $script"
    note "------------------------------------------------------------"
    local t0=$(date +%s)
    $CAFF "$PY" "$script" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    local dt=$(( $(date +%s) - t0 ))
    if [ $rc -eq 0 ]; then
        note "$name DONE in ${dt}s"
    else
        note "$name FAILED (rc=$rc) after ${dt}s — continuing to next step"
    fi
}

run_step "Step 1: warm-start"   scripts/v1_overnight_warmstart/step1_warmstart.py
run_step "Step 2: SIC loss"     scripts/v1_overnight_warmstart/step2_train_sic.py
run_step "Step 3: scaling"      scripts/v1_overnight_warmstart/step3_scaling.py
run_step "Step 4: OOD"          scripts/v1_overnight_warmstart/step4_ood.py

note "------------------------------------------------------------"
note "Generating final report ..."
note "------------------------------------------------------------"
"$PY" scripts/v1_overnight_warmstart/make_report.py 2>&1 | tee -a "$LOG"

# Final git snapshot.
note "Committing overnight results to git ..."
git add -A 2>&1 | tee -a "$LOG"
git -c user.email="local@snapshot" -c user.name="local-snapshot" \
    commit -m "overnight-run: warm-start + sic-loss + scaling + ood" 2>&1 | tee -a "$LOG" || true
git log --oneline -3 2>&1 | tee -a "$LOG"

note "============================================================"
note "Overnight run COMPLETE"
note "  Report: outputs/overnight/comparison_report.md"
note "============================================================"
