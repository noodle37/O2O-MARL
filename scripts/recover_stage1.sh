#!/usr/bin/env bash
# Recovery run for stage 1 (the two branch-game experiments).
#
# The first attempt of stage 1 died at 2026-11-29 04:06 because several maps
# were relaunched at the same time and two of them picked the same port: pysc2
# binds port 0 to find a free port and closes the socket before the game binds
# it, so a concurrent launch can steal that port.  The measurement now retries
# a failed relaunch and writes its records as they are produced, so this script
# only has to repeat the same measurement and then run the two analyses.
#
# The settings are the ones of the plan: 96 probe states, 8 repetitions per
# condition.  The worker count is only a parallelism choice; six workers per
# experiment leave CPU headroom next to the training jobs of the main pipeline.
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=${SC2PATH:-/home/jxy/StarCraftII}
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

PY=/home/jxy/miniconda3/envs/marlr/bin/python
ROOT=logs/exp_pipeline
STATUS=$ROOT/status.jsonl
TEACHER=checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt
TEAM_CKPT=checkpoints/exp_teammate_5m_vs_6m/seed1/ovmse_paper_online_ovmse_seed1.pt
N_STATES=${N_STATES:-96}
REPS=${REPS:-8}
WORKERS=${WORKERS:-6}

log() { echo "[$(date '+%F %T')] $*"; }
status() {
  printf '{"ts":"%s","stage":"%s","state":"%s","detail":"%s"}\n' \
    "$(date -Iseconds)" "$1" "$2" "${3:-}" >> "$STATUS"
}

mkdir -p "$ROOT" logs/exp1_teammate_action_swap logs/exp2_critic_release

log "stage 1 recovery: exp1 (GPU 0) and exp2 (GPU 1), $N_STATES states, $REPS reps"
status 1 start "exp1 + exp2 (recovery run)"

CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_exp1_teammate_action_swap.py \
  --config configs/5m_vs_6m.yaml \
  --offline-ckpt "$TEACHER" \
  --online-ckpt "$TEAM_CKPT" \
  --n-states "$N_STATES" --reps "$REPS" --workers "$WORKERS" --device cuda \
  --out logs/exp1_teammate_action_swap/raw.jsonl \
  > "$ROOT/stage1_exp1.log" 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=1 "$PY" scripts/run_exp2_critic_release.py \
  --config configs/5m_vs_6m.yaml \
  --offline-ckpt "$TEACHER" \
  --online-ckpt "$TEAM_CKPT" \
  --n-states "$N_STATES" --reps "$REPS" --workers "$WORKERS" --device cuda \
  --out logs/exp2_critic_release/raw.jsonl \
  > "$ROOT/stage1_exp2.log" 2>&1 &
P2=$!

failed=0
wait "$P1" || failed=1
wait "$P2" || failed=1

if [[ $failed -eq 0 ]]; then
  "$PY" scripts/analyze_exp1_teammate_action_swap.py \
    --raw logs/exp1_teammate_action_swap/raw.jsonl \
    --out logs/exp1_teammate_action_swap > "$ROOT/stage1_exp1_analysis.log" 2>&1
  "$PY" scripts/analyze_exp2_critic_release.py \
    --raw logs/exp2_critic_release/raw.jsonl \
    --out logs/exp2_critic_release > "$ROOT/stage1_exp2_analysis.log" 2>&1
  status 1 done "exp1 + exp2 measured and analysed (recovery run)"
  log "stage 1 recovery: done"
else
  status 1 failed "the recovery run of one of the measurements failed"
  log "stage 1 recovery: FAILED, see $ROOT/stage1_exp1.log and $ROOT/stage1_exp2.log"
fi
