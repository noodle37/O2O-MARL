#!/usr/bin/env bash
# OVMSE "no SE" (per-agent independent epsilon-greedy) on 5m_vs_6m, CFCQL Medium.
# Reuses offline checkpoint ovmse_paper_seed1_best.pt (seed 1).
# Runs online 3M env steps, then the 640-episode greedy evaluation.
# Usage: nohup bash scripts/launch_online_20261218_ovmse_indep_eps_5m_vs_6m.sh > logs/.../launcher.out 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="${GPU:-1}"
CFG="configs/online_20261218_ovmse_indep_eps_5m_vs_6m.yaml"
RUN_DIR="checkpoints/online_20261218/ovmse_indep_eps/5m_vs_6m/seed1"
LOG_DIR="logs/online_20261218/ovmse_indep_eps_5m_vs_6m"
OFFLINE_CKPT="checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1_best.pt"
FINAL_CKPT="$RUN_DIR/ovmse_paper_online_ovmse_seed1.pt"
EVAL_OUT="$RUN_DIR/eval640_online_final.jsonl"

mkdir -p "$RUN_DIR" "$LOG_DIR"
log() { echo "=== [$(date '+%F %T')] $*"; }

log "gpu=$GPU cfg=$CFG start_ckpt=$OFFLINE_CKPT"
if [[ ! -f "$OFFLINE_CKPT" ]]; then
  log "[FAIL] missing offline checkpoint: $OFFLINE_CKPT"
  exit 3
fi

if [[ ! -f "$FINAL_CKPT" ]]; then
  log "online start: 3,000,000 env steps"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$CFG" phase=online \
    > "$LOG_DIR/online.out" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$LOG_DIR/online.rc"
  log "online exit rc=$rc"
  if [[ $rc -ne 0 ]]; then
    tail -20 "$LOG_DIR/online.out" | cut -c1-240
    exit $rc
  fi
else
  log "online skipped: final checkpoint exists ($FINAL_CKPT)"
fi

if [[ ! -s "$EVAL_OUT" ]] || ! tail -n 1 "$EVAL_OUT" | grep -q '"win_rate"'; then
  log "eval640 start: $FINAL_CKPT"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_640.py --config "$CFG" \
    --checkpoint "$FINAL_CKPT" \
    --episodes 640 --chunk 32 \
    --out "$EVAL_OUT" \
    --tag "ovmse_indep_eps_5m_vs_6m_seed1_online_final" \
    > "$LOG_DIR/eval640.out" 2>&1
  rc=$?
  printf '%s\n' "$rc" > "$LOG_DIR/eval640.rc"
  log "eval640 exit rc=$rc"
  if [[ $rc -ne 0 ]]; then
    tail -20 "$LOG_DIR/eval640.out" | cut -c1-240
    exit $rc
  fi
else
  log "eval640 skipped: output exists ($EVAL_OUT)"
fi

log "ALL DONE RUN_DIR=$RUN_DIR"
