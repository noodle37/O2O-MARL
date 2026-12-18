#!/usr/bin/env bash
# Auto-continuing 1M-step queue for the QFKL x DA-Top2 phase-1 matrix.
# Runs 2 concurrent training jobs on each of gpu0 and gpu1 (4 jobs total).
# Each slot claims the next unfinished arm atomically; finished arms are
# skipped (final checkpoint exists), and a slot continues with the next arm
# as soon as its current job exits.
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
ROOT="${ROOT:-checkpoints/qfkl_datop2_20261218}"
LOG_DIR="${LOG_DIR:-logs/qfkl_datop2_20261218}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"
SEED="${SEED:-1}"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-2}"

mkdir -p "${LOG_DIR}/claims"

log() { echo "[$(date '+%F %T')] $*" >> "${LOG_DIR}/launcher.out"; }

ARMS=(
  "arm2_qfkl_indep_top2_3s_vs_5z|3s_vs_5z|sage.kl_quality_weight=true"
  "arm3_global_da_top2_3s_vs_5z|3s_vs_5z|sage.explore_mode=da_indep_top2"
  "arm4_qfkl_da_top2_3s_vs_5z|3s_vs_5z|sage.kl_quality_weight=true sage.explore_mode=da_indep_top2"
  "arm2_qfkl_indep_top2_5m_vs_6m|5m_vs_6m|sage.kl_quality_weight=true"
  "arm3_global_da_top2_5m_vs_6m|5m_vs_6m|sage.explore_mode=da_indep_top2"
  "arm4_qfkl_da_top2_5m_vs_6m|5m_vs_6m|sage.kl_quality_weight=true sage.explore_mode=da_indep_top2"
)

claim_arm() {
  local entry name
  for entry in "${ARMS[@]}"; do
    name="${entry%%|*}"
    if [[ -f "${ROOT}/${name}/seed${SEED}/sage_globalkl_online_seed${SEED}.pt" ]]; then
      continue
    fi
    if mkdir "${LOG_DIR}/claims/${name}" 2>/dev/null; then
      echo "${entry}"
      return 0
    fi
  done
  return 1
}

slot_worker() {
  local gpu="$1" slot="$2" entry name scenario overrides config dir out rcfile rc
  local ov=()
  while true; do
    if ! entry="$(claim_arm)"; then
      log "slot gpu${gpu}-${slot}: no arms left, exit"
      return 0
    fi
    IFS='|' read -r name scenario overrides <<< "${entry}"
    config="configs/online_20261218_qfkl_datop2_${scenario}.yaml"
    dir="${ROOT}/${name}/seed${SEED}"
    out="${LOG_DIR}/${name}_seed${SEED}.out"
    rcfile="${LOG_DIR}/${name}_seed${SEED}.rc"
    mkdir -p "${dir}"
    ov=()
    if [[ -n "${overrides}" ]]; then
      read -r -a ov <<< "${overrides}"
    fi
    log "slot gpu${gpu}-${slot}: start ${name} scenario=${scenario} overrides='${overrides}'"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PY}" train.py --config "${config}" \
      phase=online seed="${SEED}" t_max="${TMAX}" test_interval="${TEST_INTERVAL}" \
      num_eval_episodes="${EVAL_EPISODES}" eval_env_seed="${EVAL_ENV_SEED}" \
      checkpoint_dir="${dir}" log_path="${dir}/online.jsonl" \
      system_name="${name}_seed${SEED}" "${ov[@]}" > "${out}" 2>&1 < /dev/null
    rc=$?
    printf '%s\n' "${rc}" > "${rcfile}"
    log "slot gpu${gpu}-${slot}: exit ${name} rc=${rc}"
  done
}

log "=== auto queue start: ${SLOTS_PER_GPU} slots per gpu on gpu0/gpu1, t_max=${TMAX} interval=${TEST_INTERVAL} ==="
for gpu in 0 1; do
  for slot in $(seq 1 "${SLOTS_PER_GPU}"); do
    slot_worker "${gpu}" "${slot}" &
  done
done
wait
log "=== auto queue complete ==="
