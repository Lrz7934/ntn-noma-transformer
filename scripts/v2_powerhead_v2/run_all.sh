#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/overnight_C2/logs
LOG="outputs/overnight_C2/logs/run.log"
PY="$HOME/miniforge3/envs/topic1-ntn/bin/python"

ts() { date "+%Y-%m-%d %H:%M:%S"; }
note() { echo "[master $(ts)] $*" | tee -a "$LOG"; }

CAFF=""
command -v caffeinate >/dev/null 2>&1 && CAFF="caffeinate -i"

note "============================================================"
note "Overnight-C2 START (NOMA-compliant alpha)"
note "============================================================"

run_variant () {
    local var="$1"
    note "------------ $var ------------"
    local t0=$(date +%s)
    $CAFF "$PY" scripts/v2_powerhead_v2/train_power.py --variant "$var" 2>&1 | tee -a "$LOG"
    local rc=${PIPESTATUS[0]}
    local dt=$(( $(date +%s) - t0 ))
    [ $rc -eq 0 ] && note "$var DONE in ${dt}s" || note "$var FAILED (rc=$rc) in ${dt}s"
}

run_variant C1p
run_variant C2p
run_variant C3p

note "------------ generating report ------------"
"$PY" scripts/v2_powerhead_v2/make_report.py 2>&1 | tee -a "$LOG"

note "------------ git commit ------------"
git add -A 2>&1 | tee -a "$LOG"
git -c user.email="local@snapshot" -c user.name="local-snapshot" \
    commit -m "overnight-C2: PowerHead with NOMA-compliant alpha (C1p/C2p/C3p)" 2>&1 | tee -a "$LOG" || true

note "============================================================"
note "Overnight-C2 COMPLETE — report: outputs/overnight_C2/comparison_report_C2.md"
note "============================================================"
