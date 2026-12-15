#!/usr/bin/env bash
# 640-episode greedy evaluation of the offline checkpoints trained BEFORE the
# 2026-12-07 correctness fixes (f932efb, 8925c49), under the same protocol as
# scripts/eval640_cfcql_offline_rerun_20261207.sh: 640 episodes, 20 chunks of
# 32, Wilson 95% CI, environment seed EVAL_SEED (default 1) for every job.
#
#   3s_vs_5z  checkpoints/ovmse_3s_vs_5z_medium/seed1/offline
#   5m_vs_6m  checkpoints/run3m_20261106/ovmse/medium/offline
#   6h_vs_8z  checkpoints/ovmse_6h_vs_8z_3seeds_20261106/seed{1,2,3}/offline
#
# Usage: bash scripts/eval640_old_offline_20261207.sh <gpu> <job> [<job> ...]
#   job = <tag>|<map>|<checkpoint path>
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="$1"; shift
OUT=checkpoints/eval640_old_offline_20261207
LOGS=logs/eval640_old_offline_20261207
EVAL_SEED="${EVAL_SEED:-1}"
mkdir -p "$OUT" "$LOGS"

cfg_for() {
  case "$1" in
    3s_vs_5z) echo configs/ovmse_3s_vs_5z_medium.yaml ;;
    5m_vs_6m) echo configs/ovmse_offline_5m_vs_6m_medium.yaml ;;
    6h_vs_8z) echo configs/ovmse_6h_vs_8z_medium.yaml ;;
  esac
}

for job in "$@"; do
  tag="$(printf '%s' "$job" | cut -d'|' -f1)"
  map="$(printf '%s' "$job" | cut -d'|' -f2)"
  ckpt="$(printf '%s' "$job" | cut -d'|' -f3)"
  out="$OUT/$tag.jsonl"
  echo "=== [$(date '+%F %T')] START gpu=$GPU tag=$tag env_seed=$EVAL_SEED ckpt=$ckpt"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_640.py \
    --config "$(cfg_for "$map")" "seed=$EVAL_SEED" \
    --checkpoint "$ckpt" \
    --episodes 640 --chunk 32 \
    --out "$out" \
    --tag "$tag" \
    > "$LOGS/$tag.out" 2>&1
  echo "=== [$(date '+%F %T')] DONE $tag rc=$?"
done
