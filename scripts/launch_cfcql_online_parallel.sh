#!/usr/bin/env bash
# Parallel online OVMSE runs on a single GPU.
#
#   maps : 3s_vs_5z, 5m_vs_6m, 6h_vs_8z (SMAC, CFCQL vault, Medium split)
#   gpu  : CUDA_VISIBLE_DEVICES=4, all three maps share this one card
#   order: all maps start at the same time, one python process each
#   steps: online t_max 3,000,000 env steps per map (online.t_max in the
#          config); the offline base is the best checkpoint of the finished
#          10M offline run, checkpoints/cfcql_offline_<map>/seed1/
#          ovmse_paper_seed1_best.pt
#
# Outputs:
#   logs/cfcql_online_parallel/<map>_seed<seed>.out   per-map stdout/stderr
#   logs/cfcql_online_parallel/<map>_seed<seed>.pid   the python pid
#   logs/cfcql_online_parallel/<map>_seed<seed>.rc    the exit code
#   logs/cfcql_online_parallel/master.log             this script's log
#   checkpoints/cfcql_online_<map>/seed1/             online.jsonl and the
#                                                     online checkpoints
#
# Usage:
#   nohup bash scripts/launch_cfcql_online_parallel.sh > logs/cfcql_online_parallel/master.log 2>&1 &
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
LOG_DIR="${LOG_DIR:-logs/cfcql_online_parallel}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

log "parallel online OVMSE start: gpu=$GPU seed=$SEED maps='$MAPS'"

pids=()
for map in $MAPS; do
  config="configs/cfcql_online_${map}.yaml"
  out="$LOG_DIR/${map}_seed${SEED}.out"
  pid_file="$LOG_DIR/${map}_seed${SEED}.pid"

  if [[ ! -f "$config" ]]; then
    log "FATAL: missing config $config"
    exit 2
  fi
  base="checkpoints/cfcql_offline_${map}/seed${SEED}/ovmse_paper_seed${SEED}_best.pt"
  if [[ ! -f "$base" ]]; then
    log "FATAL: missing offline base $base"
    exit 2
  fi
  if [[ -f "$pid_file" ]]; then
    running_pid=$(cat "$pid_file")
    if kill -0 "$running_pid" 2>/dev/null; then
      log "[skip] $map already running (pid $running_pid)"
      continue
    fi
  fi

  log "[start] $map -> $out"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$config" phase=online > "$out" 2>&1 &
  pid=$!
  echo "$pid" > "$pid_file"
  pids+=("$pid")
  log "  $map pid=$pid"
done

if [[ ${#pids[@]} -eq 0 ]]; then
  log "nothing to run"
  exit 0
fi

log "waiting for ${#pids[@]} process(es)"

failed=0
for i in "${!pids[@]}"; do
  map=$(echo "$MAPS" | cut -d" " -f$((i + 1)))
  pid="${pids[$i]}"
  wait "$pid"
  rc=$?
  echo "$rc" > "$LOG_DIR/${map}_seed${SEED}.rc"
  if [[ $rc -ne 0 ]]; then
    log "[failed] $map exited with code $rc (see $LOG_DIR/${map}_seed${SEED}.out)"
    failed=1
  else
    log "[done] $map"
  fi
done

log "parallel online OVMSE finished (failed=$failed)"
exit $failed
