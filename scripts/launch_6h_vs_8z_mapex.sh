#!/usr/bin/env bash
# MaPEX on 6h_vs_8z: per-seed offline pretraining -> online MaPEX fine-tuning.
#
# Why this batch exists: MaROAD already has seeds 1/2/3 finished on this map,
# MaPEX only has seed1 (checkpoints/mapex_6h_vs_8z/seed1). This batch fills
# MaPEX seed2 and seed3 with exactly the seed1 recipe, so the two algorithms
# end up on the same number of seeds for the cross-algorithm comparison.
#
# Per seed the chain is:
#   offline  train.py --config configs/mapex_6h_vs_8z.yaml phase=offline \
#            learner_type=ovmse_paper save_best_checkpoint=true
#            -> ovmse_paper_seed<N>_best.pt + behaviour/behaviour.pt
#   online   train.py --config configs/mapex_6h_vs_8z.yaml phase=online
#            -> mapex_online_full_td_seed<N>.pt + online.jsonl
#
# The offline stage is the OVMSE-paper pretrain (same learner the seed1 chain
# used), so the online MaPEX run starts from that seed's own offline weights.
#
# Seeds run in parallel on one GPU; the two stages inside a seed are sequential.
# Every stage is skipped when its artifact already exists, so the script can be
# re-run to resume an interrupted batch.
#
# Usage:
#   nohup bash scripts/launch_6h_vs_8z_mapex.sh > logs/6h_vs_8z_mapex_master.log 2>&1 &
#
# Overrides: SEEDS GPU ROOT LOGS OFFLINE_TMAX ONLINE_TMAX
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/multiAgentRL/bin/python}"
SEEDS="${SEEDS:-2 3}"
GPU="${GPU:-2}"
STAMP="$(date +%Y%m%d_%H%M%S)"
ROOT="${ROOT:-checkpoints/mapex_6h_vs_8z}"
LOGS="${LOGS:-logs/6h_vs_8z_mapex_${STAMP}}"
OFFLINE_TMAX="${OFFLINE_TMAX:-10000000}"
ONLINE_TMAX="${ONLINE_TMAX:-3000000}"
BATCH="${BATCH:-128}"
BUFFER="${BUFFER:-5000}"
TEST_INTERVAL="${TEST_INTERVAL:-10000}"
NUM_EVAL="${NUM_EVAL:-32}"
VAULT_DIR="vaults/cfcql/smac_v1/6h_vs_8z.vlt"

mkdir -p "$ROOT" "$LOGS"
STATUS="$ROOT/job_status.jsonl"

log() { echo "=== [$(date '+%F %T')] $*" | tee -a "$LOGS/master.log"; }
status() { printf '%s\n' "$1" >> "$STATUS"; }

log "code HEAD: $(git rev-parse --short HEAD)"
log "seeds=[$SEEDS] gpu=$GPU"
log "budgets offline_tmax=$OFFLINE_TMAX online_tmax=$ONLINE_TMAX batch=$BATCH test_interval=$TEST_INTERVAL"
log "root=$ROOT logs=$LOGS"

if [[ ! -f "$VAULT_DIR/Medium/metadata.json" ]]; then
  log "FATAL: CFCQL vault missing for 6h_vs_8z: $VAULT_DIR"
  log "run scripts/fetch_cfcql_6h_medium.py (or scripts/launch_6h_vs_8z_road_macal.sh) first"
  exit 2
fi
log "[vault] present: $VAULT_DIR"

run_seed() {  # $1 = seed
  local seed="$1"
  local base="$ROOT/seed${seed}"
  local off="$base/offline"
  local on="$base/online"
  local best="$off/ovmse_paper_seed${seed}_best.pt"
  local final="$on/mapex_online_full_td_seed${seed}.pt"
  local tag="mapex_seed${seed}"
  mkdir -p "$off" "$on"

  if [[ -f "$final" ]]; then
    log "[$tag] skip (finished: $final)"
    return 0
  fi

  # ---------------------------------------------------------------- offline --
  if [[ ! -f "$best" ]]; then
    status "{\"job\":\"$tag\",\"phase\":\"offline\",\"gpu\":\"$GPU\",\"seed\":$seed,\"start\":\"$(date -Iseconds)\"}"
    log "[$tag] offline start gpu=$GPU dir=$off"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config configs/mapex_6h_vs_8z.yaml \
      phase=offline \
      learner_type=ovmse_paper \
      save_best_checkpoint=true \
      "seed=$seed" \
      "task.dataset=Medium" \
      "t_max=$OFFLINE_TMAX" \
      "batch_size=$BATCH" "buffer_size=$BUFFER" \
      "test_interval=$TEST_INTERVAL" "num_eval_episodes=$NUM_EVAL" \
      "checkpoint_dir=$off" \
      "behaviour_cache_dir=$off/behaviour" \
      "log_path=$off/offline.jsonl" \
      "system_name=MaPEX 6h_vs_8z seed$seed offline" \
      > "$LOGS/${tag}_offline.out" 2>&1
    local rc=$?
    log "[$tag] offline done rc=$rc"
    status "{\"job\":\"$tag\",\"phase\":\"offline\",\"rc\":$rc,\"end\":\"$(date -Iseconds)\"}"
    if (( rc != 0 )); then
      return "$rc"
    fi
  else
    log "[$tag] reuse offline best $best"
  fi

  if [[ ! -f "$best" ]]; then
    local found
    found="$(find "$off" -maxdepth 1 -name "ovmse_paper_seed*_best.pt" | head -1)"
    [[ -n "$found" ]] || { log "[$tag] FATAL: no offline best under $off"; return 1; }
    best="$found"
  fi

  # ----------------------------------------------------------------- online --
  status "{\"job\":\"$tag\",\"phase\":\"online\",\"gpu\":\"$GPU\",\"seed\":$seed,\"start\":\"$(date -Iseconds)\"}"
  log "[$tag] online start gpu=$GPU from=$best dir=$on"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config configs/mapex_6h_vs_8z.yaml \
    phase=online \
    "seed=$seed" \
    "task.dataset=Medium" \
    "online.t_max=$ONLINE_TMAX" "t_max=$ONLINE_TMAX" \
    "batch_size=$BATCH" "buffer_size=$BUFFER" \
    "test_interval=$TEST_INTERVAL" "num_eval_episodes=$NUM_EVAL" \
    "checkpoint_dir=$on" \
    "online.checkpoint_dir=$on" \
    "checkpoint_path=$best" \
    "behaviour_cache_dir=$off/behaviour" \
    "log_path=$on/online.jsonl" \
    "online.log_path=$on/online.jsonl" \
    "system_name=MaPEX 6h_vs_8z seed$seed" \
    > "$LOGS/${tag}_online.out" 2>&1
  local rc=$?
  log "[$tag] online done rc=$rc"
  status "{\"job\":\"$tag\",\"phase\":\"online\",\"rc\":$rc,\"end\":\"$(date -Iseconds)\"}"
  return "$rc"
}

pids=()
tags=()
for seed in $SEEDS; do
  ( run_seed "$seed" ) & pids+=("$!"); tags+=("mapex_seed${seed}")
done

log "launched ${#pids[@]} job(s): ${tags[*]}"
fail=0
for idx in "${!pids[@]}"; do
  if wait "${pids[$idx]}"; then
    log "[done] ${tags[$idx]}"
  else
    rc=$?
    log "[FAIL] ${tags[$idx]} exit=$rc (see $LOGS/${tags[$idx]}_*.out)"
    fail=1
  fi
done

log "all jobs finished fail=$fail"
status "{\"job\":\"master\",\"state\":\"finished\",\"fail\":$fail,\"end\":\"$(date -Iseconds)\"}"
exit "$fail"
