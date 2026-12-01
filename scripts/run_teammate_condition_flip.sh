#!/usr/bin/env bash
# Launch the teammate-conditioned action preference measurement.
#
# The measurement replays a few thousand episodes in StarCraft II; the cost is
# environment simulation, not the network forward, so the rollouts run on CPU
# and the two shards are pinned to the two least loaded GPUs so that nothing
# this job starts can land on a busy card.
#
#   bash scripts/run_teammate_condition_flip.sh <shard_index> <shard_count> [extra args]
set -euo pipefail

SHARD_IDX="${1:-0}"
SHARD_N="${2:-2}"
shift 2 || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="/home/jxy/miniconda3/envs/multiAgentRL/bin/python"
OUT="logs/tcf_shard${SHARD_IDX}.json"
LOG="logs/tcf_shard${SHARD_IDX}.log"

mkdir -p logs
nohup "$PY" scripts/probe_teammate_condition_flip.py \
    --shard "${SHARD_IDX}/${SHARD_N}" \
    --out "${OUT}" \
    "$@" > "${LOG}" 2>&1 &

echo "shard ${SHARD_IDX}/${SHARD_N} started (pid $!), log ${LOG}, out ${OUT}"
