#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/multiAgentRL/bin/python}"
MAPS="${MAPS:-2s3z 5m_vs_6m 6h_vs_8z}"
GPUS="${GPUS:-0 1 3}"
LOG_DIR="${LOG_DIR:-logs/sage_cfcql}"
mkdir -p "$LOG_DIR"

map_count=$(wc -w <<< "$MAPS")
gpu_count=$(wc -w <<< "$GPUS")
if [[ "$map_count" -ne "$gpu_count" ]]; then
  echo "MAPS and GPUS must contain the same number of entries" >&2
  exit 2
fi

index=1
for map in $MAPS; do
  gpu=$(cut -d' ' -f"$index" <<< "$GPUS")
  config="configs/sage_cfcql_${map}.yaml"
  tag="sage_cfcql_${map}_seed1"
  output="$LOG_DIR/${tag}.out"
  pid_file="$LOG_DIR/${tag}.pid"
  final="checkpoints/sage_cfcql_${map}/seed1/sage_online_seed1.pt"
  if [[ -f "$final" ]]; then
    echo "[skip] $tag already finished: $final"
    index=$((index + 1))
    continue
  fi
  command="$PY train.py --config $config phase=offline && $PY train.py --config $config phase=online"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" bash -c "$command" > "$output" 2>&1 &
  pid=$!
  echo "$pid" > "$pid_file"
  echo "[start] $(date '+%F %T') tag=$tag gpu=$gpu pid=$pid output=$output"
  index=$((index + 1))
done
