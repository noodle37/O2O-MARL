#!/usr/bin/env bash
# Paired short experiment on 5m_vs_6m, seed 1, 1,000,000 env steps:
#   GPU 0: matched_random_count   (state-dependent exploration count)
#   GPU 1: state_independent_count (fixed time-window count distribution)
# Both use the same protocol, offline base, candidate set and within-count draw.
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
LOG_DIR="${LOG_DIR:-logs/joint_count_control_20261218}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"

mkdir -p "${LOG_DIR}"

launch() {
  local name="$1" gpu="$2" config="$3"
  local dir="checkpoints/joint_count_control_20261218/${name}/seed1"
  local out="${LOG_DIR}/${name}_seed1.out"
  local rcfile="${LOG_DIR}/${name}_seed1.rc"
  local pidfile="${LOG_DIR}/${name}_seed1.pid"
  mkdir -p "${dir}"
  echo "[$(date '+%F %T')] launch ${name} gpu=${gpu} t_max=${TMAX} interval=${TEST_INTERVAL} eval_env_seed=${EVAL_ENV_SEED}"
  (
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" train.py --config "${config}" \
      phase=online seed=1 t_max="${TMAX}" test_interval="${TEST_INTERVAL}" \
      num_eval_episodes="${EVAL_EPISODES}" eval_env_seed="${EVAL_ENV_SEED}" \
      checkpoint_dir="${dir}" log_path="${dir}/online.jsonl" \
      system_name="${name}_seed1" > "${out}" 2>&1
    rc=$?
    printf '%s\n' "${rc}" > "${rcfile}"
    echo "[$(date '+%F %T')] exit ${name} rc=${rc}" >> "${LOG_DIR}/launcher.out"
  ) &
  local pid=$!
  echo "${pid}" > "${pidfile}"
  echo "[$(date '+%F %T')] pid=${pid} -> ${out}"
}

launch matched_random_count_5m_vs_6m 0 configs/sage_val_global_matched_random_count_5m_vs_6m.yaml
launch state_independent_count_5m_vs_6m 1 configs/sage_val_global_state_independent_count_5m_vs_6m.yaml
wait
