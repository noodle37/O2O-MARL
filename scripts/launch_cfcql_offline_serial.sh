#!/usr/bin/env bash
# Serial offline CFCQL pretraining on a single GPU.
#
#   maps : 3s_vs_5z, 5m_vs_6m, 6h_vs_8z (SMAC, CFCQL vault, Medium split)
#   gpu  : CUDA_VISIBLE_DEVICES=4, one card only
#   order: one map at a time; the next map starts only after the previous
#          python process exits
#   steps: t_max 10,000,000 per map (CFCQL paper, arXiv:2309.12696, SMAC
#          training-step cap 1e7), set in each config
#
# Outputs:
#   logs/cfcql_offline_serial/<map>_seed<seed>.out   per-map stdout/stderr
#   logs/cfcql_offline_serial/master.log               this script's log
#   checkpoints/cfcql_offline_<map>/seed<seed>/        offline.jsonl,
#                                                      ovmse_paper_seed<seed>_best.pt,
#                                                      ovmse_paper_seed<seed>.pt
#
# Usage:
#   nohup bash scripts/launch_cfcql_offline_serial.sh > logs/cfcql_offline_serial/master.log 2>&1 &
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
MAPS="${MAPS:-3s_vs_5z 5m_vs_6m 6h_vs_8z}"
SEED="${SEED:-1}"
LOG_DIR="${LOG_DIR:-logs/cfcql_offline_serial}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

log "serial offline CFCQL start: gpu=$GPU seed=$SEED maps='$MAPS'"

for map in $MAPS; do
  config="configs/cfcql_offline_${map}.yaml"
  out="$LOG_DIR/${map}_seed${SEED}.out"
  pid_file="$LOG_DIR/${map}_seed${SEED}.pid"
  rc_file="$LOG_DIR/${map}_seed${SEED}.rc"
  final="checkpoints/cfcql_offline_${map}/seed${SEED}/ovmse_paper_seed${SEED}.pt"

  if [[ ! -f "$config" ]]; then
    log "FATAL: missing config $config"
    exit 2
  fi
  if [[ -f "$final" ]]; then
    log "[skip] $map already finished: $final"
    continue
  fi
  if [[ -f "$pid_file" ]]; then
    running_pid=$(cat "$pid_file")
    if kill -0 "$running_pid" 2>/dev/null; then
      log "[skip] $map already running (pid $running_pid)"
      continue
    fi
  fi

  log "[start] $map -> $out"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$config" phase=offline > "$out" 2>&1 &
  pid=$!
  echo "$pid" > "$pid_file"
  wait "$pid"
  rc=$?
  echo "$rc" > "$rc_file"
  if [[ $rc -ne 0 ]]; then
    log "FATAL: $map exited with code $rc, stopping the queue (see $out)"
    exit $rc
  fi
  log "[done] $map"
done

log "serial offline CFCQL finished"
