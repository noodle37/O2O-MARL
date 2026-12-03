#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
LOG_DIR="${LOG_DIR:-logs/sage}"
mkdir -p "$LOG_DIR"

run_one() {
  local map="$1"
  local gpu="$2"
  local tag="sage_${map}_seed1"
  local final="checkpoints/sage_${map}/seed1/sage_online_seed1.pt"
  if [[ -f "$final" ]]; then
    echo "[skip] $tag already finished: $final"
    return 0
  fi
  echo "[start] $(date '+%F %T') tag=$tag gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "configs/sage_${map}.yaml" phase=offline
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "configs/sage_${map}.yaml" phase=online
}

run_one 2s3z 0 > "$LOG_DIR/sage_2s3z_seed1.out" 2>&1 &
pid_2s3z=$!
echo "$pid_2s3z" > "$LOG_DIR/sage_2s3z_seed1.pid"
run_one 6h_vs_8z 0 > "$LOG_DIR/sage_6h_vs_8z_seed1.out" 2>&1 &
pid_6h=$!
echo "$pid_6h" > "$LOG_DIR/sage_6h_vs_8z_seed1.pid"
run_one 5m_vs_6m 1 > "$LOG_DIR/sage_5m_vs_6m_seed1.out" 2>&1 &
pid_5m=$!
echo "$pid_5m" > "$LOG_DIR/sage_5m_vs_6m_seed1.pid"
echo "[launched] 2s3z pid=$pid_2s3z gpu=0; 6h_vs_8z pid=$pid_6h gpu=0; 5m_vs_6m pid=$pid_5m gpu=1"

status=0
wait "$pid_2s3z" || status=1
wait "$pid_6h" || status=1
wait "$pid_5m" || status=1
exit "$status"
