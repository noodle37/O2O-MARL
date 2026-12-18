#!/usr/bin/env bash
# 10,000-step pilot of the four 5m_vs_6m arms (QFKL x DA-Top2), seed 1.
# 2 jobs per GPU, 4 jobs running concurrently, launched with nohup.
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
ROOT="${ROOT:-checkpoints/qfkl_datop2_20261218_10k}"
LOG_DIR="${LOG_DIR:-logs/qfkl_datop2_20261218_10k}"
TMAX="${TMAX:-10000}"
TEST_INTERVAL="${TEST_INTERVAL:-2000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"
SEED="${SEED:-1}"
SCENARIO="${SCENARIO:-5m_vs_6m}"
CONFIG="configs/online_20261218_qfkl_datop2_${SCENARIO}.yaml"

mkdir -p "${LOG_DIR}"

log() { echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/launcher.out"; }

launch() {
  local name="$1" gpu="$2"
  shift 2
  local ov=("$@")
  local dir="${ROOT}/${name}/seed${SEED}"
  local out="${LOG_DIR}/${name}_seed${SEED}.out"
  local pidfile="${LOG_DIR}/${name}_seed${SEED}.pid"
  mkdir -p "$dir"
  log "launch ${name} gpu=${gpu} t_max=${TMAX} interval=${TEST_INTERVAL} overrides='${ov[*]}'"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PY" train.py --config "$CONFIG" \
    phase=online seed="$SEED" t_max="$TMAX" test_interval="$TEST_INTERVAL" \
    num_eval_episodes="$EVAL_EPISODES" eval_env_seed="$EVAL_ENV_SEED" \
    checkpoint_dir="$dir" log_path="${dir}/online.jsonl" \
    system_name="${name}_seed${SEED}" "${ov[@]}" > "$out" 2>&1 < /dev/null &
  echo "$!" > "$pidfile"
}

launch "arm1_global_indep_top2_${SCENARIO}" 0
launch "arm2_qfkl_indep_top2_${SCENARIO}" 0 sage.kl_quality_weight=true
launch "arm3_global_da_top2_${SCENARIO}" 1 sage.explore_mode=da_indep_top2
launch "arm4_qfkl_da_top2_${SCENARIO}" 1 sage.kl_quality_weight=true sage.explore_mode=da_indep_top2
log "all 4 jobs launched"
