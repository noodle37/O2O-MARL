#!/usr/bin/env bash
# SAGE v2 full offline->online chains.
#   GPU 0: 2s3z
#   GPU 1: 5m_vs_6m, then 6h_vs_8z
# Usage: bash scripts/launch_sage_v2.sh
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/marl_code/bin/python}"
LOG_DIR="${LOG_DIR:-logs/sage_v2}"
mkdir -p "$LOG_DIR"

run_chain() {
  local gpu=$1 map=$2
  local config="configs/sage_cfcql_${map}.yaml"
  local tag="sage_v2_${map}_seed1"
  local final="checkpoints/sage_cfcql_${map}/seed1/sage_online_seed1.pt"
  if [[ -f "$final" ]]; then
    echo "[skip] $tag already finished: $final"
    return 0
  fi
  echo "[start] $(date '+%F %T') tag=$tag gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$config" phase=offline
  local rc=$?
  echo "[phase] $(date '+%F %T') tag=$tag offline rc=$rc"
  if [[ $rc -ne 0 ]]; then
    echo "[fail] $tag offline failed rc=$rc"
    return $rc
  fi
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$config" phase=online
  rc=$?
  echo "[done] $(date '+%F %T') tag=$tag online rc=$rc"
  return $rc
}

case "${1:-}" in
  lane0)
    run_chain 0 2s3z
    exit $?
    ;;
  lane1)
    run_chain 1 5m_vs_6m && run_chain 1 6h_vs_8z
    exit $?
    ;;
esac

nohup bash "$0" lane0 > "$LOG_DIR/lane0_2s3z.out" 2>&1 &
echo $! > "$LOG_DIR/lane0.pid"
echo "[launch] lane0 (gpu0: 2s3z) pid=$(cat "$LOG_DIR/lane0.pid") output=$LOG_DIR/lane0_2s3z.out"

nohup bash "$0" lane1 > "$LOG_DIR/lane1_5m_6h.out" 2>&1 &
echo $! > "$LOG_DIR/lane1.pid"
echo "[launch] lane1 (gpu1: 5m_vs_6m -> 6h_vs_8z) pid=$(cat "$LOG_DIR/lane1.pid") output=$LOG_DIR/lane1_5m_6h.out"
