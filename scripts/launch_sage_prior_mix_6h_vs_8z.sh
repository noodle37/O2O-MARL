#!/usr/bin/env bash
# SAGE global-KL arm with prior-guided exploration on 6h_vs_8z.
#
#   config : configs/sage_val_prior_mix_6h_vs_8z.yaml
#   gpu    : CUDA_VISIBLE_DEVICES=4
#   outputs: logs/sage_prior_mix_6h_vs_8z/6h_vs_8z_seed<seed>.out
#             checkpoints/sage_val_prior_mix_6h_vs_8z/seed1/online.jsonl
#
# Usage:
#   nohup bash scripts/launch_sage_prior_mix_6h_vs_8z.sh > logs/sage_prior_mix_6h_vs_8z/master.log 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/o2o-marl/bin/python}"
GPU="${GPU:-4}"
MAP="${MAP:-6h_vs_8z}"
SEED="${SEED:-1}"
LOG_DIR="${LOG_DIR:-logs/sage_prior_mix_6h_vs_8z}"
CONFIG="${CONFIG:-configs/sage_val_prior_mix_${MAP}.yaml}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

out="$LOG_DIR/${MAP}_seed${SEED}.out"
pid_file="$LOG_DIR/${MAP}_seed${SEED}.pid"

if [[ ! -f "$CONFIG" ]]; then
  log "FATAL: missing config $CONFIG"
  exit 2
fi

if [[ -f "$pid_file" ]]; then
  running_pid=$(cat "$pid_file")
  if kill -0 "$running_pid" 2>/dev/null; then
    log "[skip] $MAP already running (pid $running_pid)"
    exit 0
  fi
fi

log "prior-mix online start: gpu=$GPU seed=$SEED map=$MAP config=$CONFIG"

CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$CONFIG" phase=online > "$out" 2>&1 &
pid=$!
echo "$pid" > "$pid_file"
log "  $MAP pid=$pid"

wait "$pid"
rc=$?
echo "$rc" > "$LOG_DIR/${MAP}_seed${SEED}.rc"
if [[ $rc -ne 0 ]]; then
  log "[failed] $MAP exited with code $rc (see $out)"
else
  log "[done] $MAP"
fi
exit $rc
