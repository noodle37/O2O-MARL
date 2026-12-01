#!/bin/bash
# Put the final readouts of the offline-preference experiment together once
# every collection has finished.
#
# The rules that are applied here were written down before the formal
# collection started (see
# documentation/experiment_reports/offline_preference_teammate_validity_plan.md),
# so this script only carries them out; nothing can be changed after seeing the
# numbers.
#
# Two things are produced:
#   * logs/prefval/summary.json / summary.md -- the hypotheses H0 to H3 for the
#     three maps and the two arms;
#   * logs/prefval/stages.json / stages.md -- how the answer moves as the
#     teammates of 5m_vs_6m move further away.
#
# Usage:
#   nohup bash scripts/launch_prefval_summary_when_ready.sh > logs/prefval/summary_wait.log 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export PYTHONUNBUFFERED=1

PY=/home/jxy/miniconda3/envs/multiAgentRL/bin/python
LOGS=logs/prefval
ROOT=checkpoints/prefval
POLL_SECONDS="${POLL_SECONDS:-120}"

log() { echo "=== [$(date '+%F %T')] $* ==="; }

busy() {
    # Any collection or driver that still has work to do.
    ps -eo args | grep -q "[r]un_prefval.py" && return 0
    ps -eo args | grep -q "[l]aunch_prefval.sh" && return 0
    ps -eo args | grep -q "[l]aunch_prefval_6h_when_ready.sh" && return 0
    ps -eo args | grep -q "[l]aunch_prefval_stages_when_ready.sh" && return 0
    return 1
}

log "waiting for every collection to finish"
while busy; do
    log "a collection is still running; waiting"
    sleep "$POLL_SECONDS"
done

# The 6h_vs_8z directory carries the stage it was measured at, so it has to be
# found rather than named.
sixh_ovmse="$(ls -d "$ROOT"/main_6h_vs_8z_ovmse_* 2>/dev/null | head -1)"
sixh_pure="$(ls -d "$ROOT"/main_6h_vs_8z_pure_online_* 2>/dev/null | head -1)"

conditions=(
    "5m_vs_6m:ovmse:$ROOT/main_5m_vs_6m_ovmse"
    "5m_vs_6m:pure_online:$ROOT/main_5m_vs_6m_pure_online"
    "2s3z:ovmse:$ROOT/main_2s3z_ovmse"
    "2s3z:pure_online:$ROOT/main_2s3z_pure_online"
)
if [ -n "$sixh_ovmse" ]; then conditions+=("6h_vs_8z:ovmse:$sixh_ovmse"); fi
if [ -n "$sixh_pure" ]; then conditions+=("6h_vs_8z:pure_online:$sixh_pure"); fi

args=()
for c in "${conditions[@]}"; do
    dir="${c##*:}"
    if [ -n "$(ls "$dir"/points_*.jsonl 2>/dev/null)" ]; then
        args+=(--condition "$c")
    else
        log "condition '$c' has no data; it is left out of the summary"
    fi
done

if [ "${#args[@]}" -eq 0 ]; then
    log "no condition has any data; nothing to summarise"
    exit 1
fi

log "summarising ${#args[@]} condition(s)"
"$PY" scripts/summarize_prefval.py "${args[@]}" \
    --out-json "$LOGS/summary.json" --out-md "$LOGS/summary.md"
log "summary finished rc=$?"

log "analysing the online-stage comparison"
"$PY" scripts/analyze_prefval_stages.py \
    --root "$ROOT" \
    --out-json "$LOGS/stages.json" --out-md "$LOGS/stages.md"
log "stage analysis finished rc=$?"

log "the readouts are in $LOGS/summary.md and $LOGS/stages.md"
