#!/usr/bin/env bash
# Single-seed (seed 1) state-independent exploration-count control on 3s_vs_5z.
# Same protocol as matched_random_count_3s_vs_5z, GPU 1, 1,000,000 env steps.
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
CONFIG="${CONFIG:-configs/sage_val_global_state_independent_count_3s_vs_5z.yaml}"
OFFLINE_BASE="${OFFLINE_BASE:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt}"
BEHAVIOUR_CACHE="${BEHAVIOUR_CACHE:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/behaviour}"
NAME="state_independent_count_3s_vs_5z"
SEED=1
GPU="${GPU:-1}"
DIR="${DIR:-checkpoints/joint_count_control_20261218/${NAME}/seed${SEED}}"
LOG_DIR="${LOG_DIR:-logs/joint_count_control_20261218}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"
OUT="${LOG_DIR}/${NAME}_seed${SEED}.out"
RCFILE="${LOG_DIR}/${NAME}_seed${SEED}.rc"

mkdir -p "${DIR}" "${LOG_DIR}"
if [[ ! -f "${OFFLINE_BASE}" ]]; then
  echo "[$(date '+%F %T')] FATAL: missing offline base ${OFFLINE_BASE}" >&2
  exit 2
fi

log() { echo "[$(date '+%F %T')] $*"; }
log "[${NAME} seed${SEED}] start gpu=${GPU} t_max=${TMAX} interval=${TEST_INTERVAL} eval_env_seed=${EVAL_ENV_SEED}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" train.py --config "${CONFIG}" \
  phase=online seed="${SEED}" \
  t_max="${TMAX}" test_interval="${TEST_INTERVAL}" num_eval_episodes="${EVAL_EPISODES}" \
  eval_env_seed="${EVAL_ENV_SEED}" \
  checkpoint_path="${OFFLINE_BASE}" behaviour_cache_dir="${BEHAVIOUR_CACHE}" \
  checkpoint_dir="${DIR}" log_path="${DIR}/online.jsonl" \
  system_name="${NAME}_seed${SEED}" \
  sage.kl_mode=global sage.explore_mode=joint \
  sage.joint_state_independent_count=true \
  sage.joint_random_within_count=false \
  sage.joint_q_weight=1.0 sage.joint_unc_mode=disagree sage.joint_unc_beta=0.5 \
  > "${OUT}" 2>&1
rc=$?
printf '%s\n' "${rc}" > "${RCFILE}"
log "[${NAME} seed${SEED}] exit rc=${rc}"
exit "${rc}"
