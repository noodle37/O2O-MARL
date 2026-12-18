#!/usr/bin/env bash
# Phase-1 2x2 factorial screening for QFKL x DA-Top2 (1,000,000 env steps).
# 3s_vs_5z Arm 1 already exists (checkpoints/joint_ablation_20261217/
# indep_top2_3s_vs_5z/seed1, area 0.2442) and is not rerun.
# Seven new arms are queued over two GPUs; each GPU runs its queue serially
# (one training job per GPU, matching the ~1h per 1M-step solo rate).
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
ROOT="${ROOT:-checkpoints/qfkl_datop2_20261218}"
LOG_DIR="${LOG_DIR:-logs/qfkl_datop2_20261218}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"
SEED="${SEED:-1}"

mkdir -p "${LOG_DIR}"

log() { echo "[$(date '+%F %T')] $*"; }

run_arm() {
  local name="$1" scenario="$2" gpu="$3" overrides="$4"
  local config="configs/online_20261218_qfkl_datop2_${scenario}.yaml"
  local dir="${ROOT}/${name}/seed${SEED}"
  local out="${LOG_DIR}/${name}_seed${SEED}.out"
  local rcfile="${LOG_DIR}/${name}_seed${SEED}.rc"
  local final="${dir}/sage_globalkl_online_seed${SEED}.pt"
  if [[ -f "$final" ]]; then
    log "[$name seed$SEED] skip: $final already exists"
    return 0
  fi
  mkdir -p "$dir"
  local ov=()
  if [[ -n "$overrides" ]]; then
    read -r -a ov <<< "$overrides"
  fi
  log "[$name seed$SEED] start gpu=$gpu scenario=$scenario overrides='$overrides'"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$config" \
    phase=online seed="$SEED" t_max="$TMAX" test_interval="$TEST_INTERVAL" \
    num_eval_episodes="$EVAL_EPISODES" eval_env_seed="$EVAL_ENV_SEED" \
    checkpoint_dir="$dir" log_path="${dir}/online.jsonl" \
    system_name="${name}_seed${SEED}" "${ov[@]}" > "$out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$rcfile"
  log "[$name seed$SEED] exit rc=$rc"
}

queue_gpu() {
  local gpu="$1"
  shift
  log "gpu${gpu} queue: $*"
  for entry in "$@"; do
    IFS='|' read -r name scenario overrides <<< "$entry"
    run_arm "$name" "$scenario" "$gpu" "$overrides"
  done
  log "gpu${gpu} queue finished"
}

QUEUE0=(
  "arm1_global_indep_top2_5m_vs_6m|5m_vs_6m|"
  "arm2_qfkl_indep_top2_5m_vs_6m|5m_vs_6m|sage.kl_quality_weight=true"
  "arm2_qfkl_indep_top2_3s_vs_5z|3s_vs_5z|sage.kl_quality_weight=true"
  "arm3_global_da_top2_3s_vs_5z|3s_vs_5z|sage.explore_mode=da_indep_top2"
)
QUEUE1=(
  "arm3_global_da_top2_5m_vs_6m|5m_vs_6m|sage.explore_mode=da_indep_top2"
  "arm4_qfkl_da_top2_5m_vs_6m|5m_vs_6m|sage.kl_quality_weight=true sage.explore_mode=da_indep_top2"
  "arm4_qfkl_da_top2_3s_vs_5z|3s_vs_5z|sage.kl_quality_weight=true sage.explore_mode=da_indep_top2"
)

log "launching 7 arms: gpu0=4 jobs, gpu1=3 jobs, t_max=$TMAX interval=$TEST_INTERVAL eval_env_seed=$EVAL_ENV_SEED"
queue_gpu 0 "${QUEUE0[@]}" &
p0=$!
queue_gpu 1 "${QUEUE1[@]}" &
p1=$!
wait "$p0"
wait "$p1"
log "all arms finished"
