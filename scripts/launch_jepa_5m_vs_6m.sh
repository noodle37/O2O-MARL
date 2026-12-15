#!/usr/bin/env bash
# CFCQL + Offline JEPA (1M offline) -> QMIX + Global Forward KL + Adaptive JEPA (3M online)
# on SMAC 5m_vs_6m, GPU 1, detached with nohup (algorithm V1.1).
#
# Usage:
#   bash scripts/launch_jepa_5m_vs_6m.sh smoke   # short end-to-end check (offline + online + planner)
#   bash scripts/launch_jepa_5m_vs_6m.sh run     # launch offline 1M -> online 3M on GPU 1 (default)
#   bash scripts/launch_jepa_5m_vs_6m.sh status  # print progress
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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="${GPU:-1}"
SEED="${SEED:-1}"
OFFLINE_CFG="${OFFLINE_CFG:-configs/jepa_offline_5m_vs_6m.yaml}"
ONLINE_CFG="${ONLINE_CFG:-configs/jepa_globalkl_5m_vs_6m.yaml}"
OFF_T_MAX="${OFF_T_MAX:-1000000}"
ON_T_MAX="${ON_T_MAX:-3000000}"
ROOT="${ROOT:-checkpoints/jepa_5m_vs_6m}"
LOGS="${LOGS:-logs/jepa_5m_vs_6m}"
OFF_CKPT_DIR="$ROOT/seed$SEED/offline"
ON_CKPT_DIR="$ROOT/seed$SEED/online"
OFF_FINAL="$OFF_CKPT_DIR/jepa_offline_seed$SEED.pt"
ON_FINAL="$ON_CKPT_DIR/jepa_online_seed$SEED.pt"

mkdir -p "$LOGS" "$OFF_CKPT_DIR" "$ON_CKPT_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

run_pipeline() {
  if [[ -f "$OFF_FINAL" ]]; then
    log "[offline] skip: $OFF_FINAL already exists"
  else
    log "[offline] start gpu=$GPU cfg=$OFFLINE_CFG t_max=$OFF_T_MAX"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$OFFLINE_CFG" \
      phase=offline seed="$SEED" t_max="$OFF_T_MAX" \
      checkpoint_dir="$OFF_CKPT_DIR" \
      behaviour_cache_dir="$OFF_CKPT_DIR/behaviour" \
      checkpoint_path="$OFF_CKPT_DIR/ovmse_paper_seed$SEED.pt" \
      log_path="$LOGS/offline.jsonl" \
      > "$LOGS/offline.out" 2>&1
    local rc=$?
    printf '%s\n' "$rc" > "$LOGS/offline.rc"
    log "[offline] exit rc=$rc"
    if (( rc != 0 )); then
      return "$rc"
    fi
  fi

  if [[ -f "$ON_FINAL" ]]; then
    log "[online] skip: $ON_FINAL already exists"
    return 0
  fi
  log "[online] start gpu=$GPU cfg=$ONLINE_CFG t_max=$ON_T_MAX"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$ONLINE_CFG" \
    phase=online seed="$SEED" t_max="$ON_T_MAX" \
    checkpoint_path="$OFF_CKPT_DIR/ovmse_paper_seed$SEED.pt" \
    jepa.checkpoint_path="$OFF_FINAL" \
    checkpoint_dir="$ON_CKPT_DIR" \
    log_path="$LOGS/online.jsonl" \
    > "$LOGS/online.out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$LOGS/online.rc"
  log "[online] exit rc=$rc"
  return "$rc"
}

smoke() {
  local sroot="${SMOKE_DIR:-logs/smoke_jepa_5m_vs_6m}"
  local soff="$sroot/offline"
  local son="$sroot/online"
  mkdir -p "$soff" "$son"
  log "[smoke] offline 400 steps on gpu=$GPU"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$OFFLINE_CFG" \
    phase=offline seed="$SEED" t_max=400 \
    test_interval=200 num_eval_episodes=2 \
    batch_size=8 batch_size_run=1 \
    system.max_behaviour_filled_steps=100 \
    checkpoint_dir="$soff" \
    behaviour_cache_dir="$soff/behaviour" \
    checkpoint_path="$soff/ovmse_paper_seed$SEED.pt" \
    log_path="$sroot/offline.jsonl" \
    > "$sroot/offline.out" 2>&1
  local rc=$?
  if (( rc != 0 )); then
    log "[smoke] FAIL offline rc=$rc"
    tail -20 "$sroot/offline.out" | cut -c1-240
    return "$rc"
  fi
  log "[smoke] online 1200 steps on gpu=$GPU"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$ONLINE_CFG" \
    phase=online seed="$SEED" t_max=1200 \
    test_interval=600 num_eval_episodes=2 \
    batch_size=8 batch_size_run=2 buffer_size=20 \
    jepa.batch_size=16 \
    planner.eval_episodes=2 planner.eval_every=1 \
    checkpoint_path="$soff/ovmse_paper_seed$SEED.pt" \
    jepa.checkpoint_path="$soff/jepa_offline_seed$SEED.pt" \
    checkpoint_dir="$son" \
    log_path="$sroot/online.jsonl" \
    > "$sroot/online.out" 2>&1
  rc=$?
  if (( rc != 0 )); then
    log "[smoke] FAIL online rc=$rc"
    tail -30 "$sroot/online.out" | cut -c1-240
    return "$rc"
  fi
  log "[smoke] PASS (logs in $sroot)"
  return 0
}

status() {
  echo "=== checkpoints ==="
  ls -la "$OFF_CKPT_DIR" "$ON_CKPT_DIR" 2>/dev/null
  echo "=== offline log ==="
  tail -5 "$LOGS/offline.out" 2>/dev/null
  echo "=== online log ==="
  tail -10 "$LOGS/online.out" 2>/dev/null
  echo "=== gpu $GPU ==="
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-200 || echo none
}

case "${1:-run}" in
  smoke) smoke ;;
  orchestrate) run_pipeline ;;
  status) status ;;
  run)
    setsid nohup bash "$0" orchestrate > "$LOGS/orchestrator.out" 2>&1 &
    echo $! > "$LOGS/orchestrator.pid"
    log "started pid=$(cat "$LOGS/orchestrator.pid") gpu=$GPU log=$LOGS/orchestrator.out"
    ;;
  *) echo "usage: $0 [smoke|run|status]" >&2; exit 2 ;;
esac
