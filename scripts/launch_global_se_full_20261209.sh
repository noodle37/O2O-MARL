#!/usr/bin/env bash
# Global KL + sequential exploration (SAGE variant globalkl, kl_mode global,
# sequential_explore true), full 3,000,000-step online budget, one arm per GPU.
#
#   configs/sage_val_global_se_3s_vs_5z.yaml  -> gpu0
#   configs/sage_val_global_se_6h_vs_8z.yaml  -> gpu1
#
# Same protocol as the finished 5m_vs_6m arm: t_max 3000000, no stop_at, 32
# evaluation episodes every 10,000 steps.
#
# Usage:
#   bash scripts/launch_global_se_full_20261209.sh run      # start both detached (default)
#   bash scripts/launch_global_se_full_20261209.sh status   # print state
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
LOG_DIR="${LOG_DIR:-logs/global_se_full_20261209}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# gpu | tag | config | final checkpoint
JOBS=(
  "0|sage_val_global_se_3s_vs_5z|configs/sage_val_global_se_3s_vs_5z.yaml|checkpoints/sage_val_global_se_3s_vs_5z/seed1/sage_globalkl_online_seed1.pt"
  "1|sage_val_global_se_6h_vs_8z|configs/sage_val_global_se_6h_vs_8z.yaml|checkpoints/sage_val_global_se_6h_vs_8z/seed1/sage_globalkl_online_seed1.pt"
)

run() {
  local entry gpu tag config final pid
  for entry in "${JOBS[@]}"; do
    IFS='|' read -r gpu tag config final <<< "$entry"
    if [[ -f "$final" ]]; then
      log "[$tag] skip: $final already exists"
      continue
    fi
    log "[$tag] start gpu=$gpu config=$config"
    CUDA_VISIBLE_DEVICES="$gpu" setsid nohup "$PY" train.py --config "$config" \
      > "$LOG_DIR/$tag.out" 2>&1 &
    pid=$!
    echo "$pid" > "$LOG_DIR/$tag.pid"
    log "[$tag] detached pid=$pid log=$LOG_DIR/$tag.out"
  done
}

status() {
  local entry gpu tag config final pid
  for entry in "${JOBS[@]}"; do
    IFS='|' read -r gpu tag config final <<< "$entry"
    pid=$(cat "$LOG_DIR/$tag.pid" 2>/dev/null || echo -)
    local state="pending"
    if [[ -f "$final" ]]; then
      state="done"
    elif [[ "$pid" != "-" ]] && kill -0 "$pid" 2>/dev/null; then
      state="running pid=$pid"
    elif [[ "$pid" != "-" ]]; then
      state="exited pid=$pid"
    fi
    printf '%-34s gpu=%s %s\n' "$tag" "$gpu" "$state"
  done
  echo "=== gpu ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
}

case "${1:-run}" in
  run) run ;;
  status) status ;;
  *) echo "usage: $0 [run|status]" >&2; exit 2 ;;
esac
