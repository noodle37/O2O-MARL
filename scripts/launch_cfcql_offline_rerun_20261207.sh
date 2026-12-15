#!/usr/bin/env bash
# CFCQL offline pretraining rerun after the 2026-12-07 correctness fixes
# (f932efb "Fix last-step TD target on timed-out episodes",
#  8925c49 "Fix label/episode misalignment and stale bootstrap successor").
#
# Same budget as the previous offline pretraining runs: 10,000,000 offline
# steps, seed 1, CFCQL Medium, learner ovmse_paper (offline phase runs with
# use_ovm=false, i.e. plain CFCQL).
#
#   3s_vs_5z  configs/ovmse_3s_vs_5z_medium.yaml            (previous run:
#             checkpoints/ovmse_3s_vs_5z_medium/seed1/offline)
#   6h_vs_8z  configs/ovmse_6h_vs_8z_medium.yaml            (previous run:
#             checkpoints/ovmse_6h_vs_8z_3seeds_20261106/seed1/offline)
#   5m_vs_6m  configs/ovmse_offline_5m_vs_6m_medium.yaml    (previous run:
#             checkpoints/run3m_20261106/ovmse/medium/offline)
#
# Weights go to checkpoints/cfcql_offline_rerun_20261207/<map>/seed1/offline,
# logs (jsonl + stdout + rc) go to logs/cfcql_offline_rerun_20261207/<map>.
# The behaviour (BC) cache is retrained inside the new weights directory.
#
# SCHEDULING: two cards, one offline process per card (the offline CFCQL stage
# peaks at ~6.2 GB of VRAM, so two on one 11 GB card would OOM).  3s_vs_5z
# starts on GPU 0, 6h_vs_8z on GPU 1, and 5m_vs_6m starts on whichever card
# frees up first.
#
# Usage:
#   setsid nohup bash scripts/launch_cfcql_offline_rerun_20261207.sh \
#     > logs/cfcql_offline_rerun_20261207/orchestrator.out 2>&1 &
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
SEED="${SEED:-1}"
T_MAX="${T_MAX:-10000000}"

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*"; }

# run_job <tag> <gpu> <config>
run_job() {
  local tag="$1" gpu="$2" cfg="$3"
  local ckpt_dir="$ROOT/$tag/seed$SEED/offline"
  local log_dir="$LOGS/$tag"
  local marker="$ckpt_dir/ovmse_paper_seed$SEED.pt"
  mkdir -p "$ckpt_dir" "$log_dir"
  if [[ -f "$marker" ]]; then
    log "[skip] $tag already finished: $marker"
    return 0
  fi
  log "[start] $tag gpu=$gpu cfg=$cfg t_max=$T_MAX ckpt=$ckpt_dir log=$log_dir"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$cfg" \
    phase=offline \
    "seed=$SEED" \
    "t_max=$T_MAX" \
    "checkpoint_dir=$ckpt_dir" \
    "behaviour_cache_dir=$ckpt_dir/behaviour" \
    "checkpoint_path=$ckpt_dir/ovmse_paper_seed$SEED.pt" \
    "log_path=$log_dir/offline.jsonl" \
    > "$log_dir/offline.out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$log_dir/offline.rc"
  log "[exit] $tag gpu=$gpu rc=$rc"
  return $rc
}

log "code HEAD: $(git rev-parse --short HEAD)"
log "python: $PY"
log "ROOT=$ROOT LOGS=$LOGS SEED=$SEED T_MAX=$T_MAX"

# Stage 1: one process per card.
run_job 3s_vs_5z 0 configs/ovmse_3s_vs_5z_medium.yaml &
pid_3s=$!
run_job 6h_vs_8z 1 configs/ovmse_6h_vs_8z_medium.yaml &
pid_6h=$!

# Stage 2: 5m_vs_6m takes whichever card freed up first.
wait -n -p freed_pid
if [[ "$freed_pid" == "$pid_3s" ]]; then
  gpu_free=0
else
  gpu_free=1
fi
log "stage 1 slot free on gpu$gpu_free (pid $freed_pid)"
run_job 5m_vs_6m "$gpu_free" configs/ovmse_offline_5m_vs_6m_medium.yaml
log "stage 2 done"

wait "$pid_3s" 2>/dev/null
wait "$pid_6h" 2>/dev/null

for tag in 3s_vs_5z 6h_vs_8z 5m_vs_6m; do
  log "[status] $tag rc=$(cat "$LOGS/$tag/offline.rc" 2>/dev/null || echo missing)"
done
log "all offline pretraining reruns finished"
