#!/usr/bin/env bash
# Second batch of the 2026-12-07 CFCQL offline pretraining rerun (code HEAD
# f932efb): two more seeds per map, same recipe and budget as
# scripts/launch_cfcql_offline_rerun_20261207.sh (10,000,000 offline steps,
# CFCQL Medium, learner ovmse_paper, use_ovm=false).
#
# seed 1 already exists under <map>/seed1; this batch writes <map>/seed<SEED>
# for SEEDS="2 3", so nothing is overwritten.  Logs go to
# logs/cfcql_offline_rerun_20261207/<map>/seed<SEED>/offline.{jsonl,out,rc},
# which keeps them apart from the seed 1 logs in <map>/offline.*.
#
# SCHEDULING: one offline process per card (the offline CFCQL stage peaks at
# ~6.2 GB of VRAM on an 11 GB card).  Each card runs its own serial queue and
# the two queues run at the same time.  The queues are balanced by the seed 1
# wall-clock times (6h_vs_8z ~67 min, 5m_vs_6m ~35 min, 3s_vs_5z ~20 min).
#
# Usage:
#   setsid nohup bash scripts/launch_cfcql_offline_rerun_20261207_seeds23.sh \
#     > logs/cfcql_offline_rerun_20261207/orchestrator_seeds23.out 2>&1 &
#
# Options: SEEDS="2 3"  T_MAX=10000000  PY=<python>
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
ROOT="${ROOT:-checkpoints/cfcql_offline_rerun_20261207}"
LOGS="${LOGS:-logs/cfcql_offline_rerun_20261207}"
T_MAX="${T_MAX:-10000000}"

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*"; }

cfg_for() {
  case "$1" in
    3s_vs_5z) echo configs/ovmse_3s_vs_5z_medium.yaml ;;
    5m_vs_6m) echo configs/ovmse_offline_5m_vs_6m_medium.yaml ;;
    6h_vs_8z) echo configs/ovmse_6h_vs_8z_medium.yaml ;;
  esac
}

# run_job <map> <seed> <gpu>
run_job() {
  local map="$1" seed="$2" gpu="$3"
  local cfg ckpt_dir log_dir marker
  cfg="$(cfg_for "$map")"
  ckpt_dir="$ROOT/$map/seed$seed/offline"
  log_dir="$LOGS/$map/seed$seed"
  marker="$ckpt_dir/ovmse_paper_seed$seed.pt"
  mkdir -p "$ckpt_dir" "$log_dir"
  if [[ -f "$marker" ]]; then
    log "[skip] $map seed$seed already finished: $marker"
    return 0
  fi
  log "[start] $map seed$seed gpu=$gpu cfg=$cfg t_max=$T_MAX ckpt=$ckpt_dir log=$log_dir"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$cfg" \
    phase=offline \
    "seed=$seed" \
    "t_max=$T_MAX" \
    "checkpoint_dir=$ckpt_dir" \
    "behaviour_cache_dir=$ckpt_dir/behaviour" \
    "checkpoint_path=$marker" \
    "log_path=$log_dir/offline.jsonl" \
    > "$log_dir/offline.out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$log_dir/offline.rc"
  log "[exit] $map seed$seed gpu=$gpu rc=$rc"
  return $rc
}

# worker <gpu> <map:seed> ...
worker() {
  local gpu="$1"; shift
  local job map seed
  for job in "$@"; do
    map="${job%%:*}"; seed="${job##*:}"
    run_job "$map" "$seed" "$gpu"
  done
  log "gpu$gpu queue done"
}

log "code HEAD: $(git rev-parse --short HEAD)"
log "python: $PY"
log "ROOT=$ROOT LOGS=$LOGS T_MAX=$T_MAX"

worker 0 6h_vs_8z:2 3s_vs_5z:2 5m_vs_6m:3 &
pid0=$!
worker 1 6h_vs_8z:3 3s_vs_5z:3 5m_vs_6m:2 &
pid1=$!

wait "$pid0"
wait "$pid1"

for map in 3s_vs_5z 5m_vs_6m 6h_vs_8z; do
  for seed in 2 3; do
    log "[status] $map seed$seed rc=$(cat "$LOGS/$map/seed$seed/offline.rc" 2>/dev/null || echo missing)"
  done
done
log "all seed 2/3 offline pretraining reruns finished"
