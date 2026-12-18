#!/usr/bin/env bash
# Launch KL-support-boundary joint exploration online training via nohup.
# Default: 5m_vs_6m and 3s_vs_5z in parallel on GPU 0, 3M env steps each.
# Optional arguments select scenarios, e.g.:
#   scripts/launch_kl_boundary_20261218.sh 3s_vs_5z
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="${GPU:-0}"
TMAX="${TMAX:-3000000}"

launch() {
  local scenario="$1"
  local config="$2"
  local logdir="logs/online_20261218_kl_boundary/${scenario}"
  local out="${logdir}/train.out"
  local pidfile="${logdir}/train.pid"
  local rcfile="${logdir}/train.rc"
  local suppidfile="${logdir}/train.supervisor.pid"
  mkdir -p "${logdir}" "checkpoints/online_20261218_kl_boundary/${scenario}/seed1"
  CUDA_VISIBLE_DEVICES="${GPU}" nohup bash scripts/run_supervised.sh \
    "${pidfile}" "${out}" "${rcfile}" -- \
    "${PY}" train.py --config "${config}" phase=online seed=1 t_max="${TMAX}" \
    > /dev/null 2>&1 < /dev/null &
  local sup_pid=$!
  echo "${sup_pid}" > "${suppidfile}"
  echo "[$(date '+%F %T')] launched ${scenario} supervisor=${sup_pid} gpu=${GPU} log=${out}"
}

if [ "$#" -gt 0 ]; then
  scenarios=("$@")
else
  scenarios=("5m_vs_6m" "3s_vs_5z")
fi

for scenario in "${scenarios[@]}"; do
  case "${scenario}" in
    5m_vs_6m) config="configs/online_20261218_kl_boundary_5m_vs_6m.yaml" ;;
    3s_vs_5z) config="configs/online_20261218_kl_boundary_3s_vs_5z.yaml" ;;
    *) echo "unknown scenario: ${scenario}" >&2; exit 2 ;;
  esac
  launch "${scenario}" "${config}"
done
