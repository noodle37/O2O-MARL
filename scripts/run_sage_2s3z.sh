#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="${GPU:-0}"
FINAL="checkpoints/sage_2s3z/seed1/sage_online_seed1.pt"

if [[ -f "$FINAL" ]]; then
  echo "[skip] sage_2s3z_seed1 already finished: $FINAL"
  exit 0
fi

echo "[start] $(date '+%F %T') tag=sage_2s3z_seed1 gpu=$GPU"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config configs/sage_2s3z.yaml phase=offline
CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config configs/sage_2s3z.yaml phase=online
