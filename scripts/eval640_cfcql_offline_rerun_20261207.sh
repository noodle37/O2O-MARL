#!/usr/bin/env bash
# 640-episode greedy evaluation of the 2026-12-07 CFCQL offline rerun checkpoints.
# Same protocol as scripts/eval_640.py users elsewhere in the repo: 640 episodes,
# 20 chunks of 32, Wilson 95% CI on the win rate.
#
# Usage: bash scripts/eval640_cfcql_offline_rerun_20261207.sh <gpu> <job> [<job> ...]
#   job = <map>:<final|best>[:<seed>], map in {3s_vs_5z, 5m_vs_6m, 6h_vs_8z}
#
# The third field selects which seed's checkpoint is evaluated (default 1).
# The environment seed is EVAL_SEED (default 1) for every job, so all
# checkpoints are scored on the same 640 scenarios.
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

ROOT=checkpoints/cfcql_offline_rerun_20261207
LOGS=logs/cfcql_offline_rerun_20261207
OUT="$ROOT/eval640"
mkdir -p "$OUT"

cfg_for () {
  case "$1" in
    3s_vs_5z) echo configs/ovmse_3s_vs_5z_medium.yaml ;;
    5m_vs_6m) echo configs/ovmse_offline_5m_vs_6m_medium.yaml ;;
    6h_vs_8z) echo configs/ovmse_6h_vs_8z_medium.yaml ;;
  esac
}

EVAL_SEED="${EVAL_SEED:-1}"

for job in "$@"; do
  map="$(printf '%s' "$job" | cut -d: -f1)"
  label="$(printf '%s' "$job" | cut -d: -f2)"
  ckpt_seed="$(printf '%s' "$job" | cut -d: -f3)"
  ckpt_seed="${ckpt_seed:-1}"
  case "$label" in
    final) ckpt="$ROOT/$map/seed$ckpt_seed/offline/ovmse_paper_seed${ckpt_seed}.pt" ;;
    best)  ckpt="$ROOT/$map/seed$ckpt_seed/offline/ovmse_paper_seed${ckpt_seed}_best.pt" ;;
    *) echo "unknown label $label"; exit 2 ;;
  esac
  out="$OUT/${map}_${label}_seed${ckpt_seed}.jsonl"
  echo "=== [$(date '+%F %T')] START gpu=$GPU $map $label seed$ckpt_seed env_seed=$EVAL_SEED ckpt=$ckpt"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_640.py \
    --config "$(cfg_for "$map")" "seed=$EVAL_SEED" \
    --checkpoint "$ckpt" \
    --episodes 640 --chunk 32 \
    --out "$out" \
    --tag "${map}_offline_${label}_seed${ckpt_seed}" \
    > "$LOGS/eval640_${map}_${label}_seed${ckpt_seed}.out" 2>&1
  echo "=== [$(date '+%F %T')] DONE $map $label seed$ckpt_seed rc=$?"
done
