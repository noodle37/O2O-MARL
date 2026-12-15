#!/usr/bin/env bash
# OVMSE online on 5m_vs_6m with timeouts treated as TD terminals (2026-12-11).
#
# One arm, seed 1, starting from
#   checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1.pt
#   config : configs/online_20261211_ovmse_timeout_terminal_5m_vs_6m.yaml
#
# The arm repeats configs/online_20261210_ovmse_epsn_5m_vs_6m.yaml; the only
# difference is the timeout semantics.  envs/smacv1.py no longer passes
# continuing_episode=True, so info["episode_limit"] is absent and
# td_terminated_flag returns 1.0 on a timeout: the last step of a timed-out
# episode has target r instead of r + gamma * Q(s').
#
# Usage:
#   bash scripts/launch_online_20261211_timeout_terminal.sh smoke   # short run
#   bash scripts/launch_online_20261211_timeout_terminal.sh run     # detached (default)
#   bash scripts/launch_online_20261211_timeout_terminal.sh status  # print progress
#
# A job whose final checkpoint already exists is skipped, so the arm can be
# restarted.  Its exit code is recorded in
# logs/online_20261211_ovmse_timeout_terminal_5m_vs_6m/<tag>.rc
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
GPU="${GPU:-0}"
TAG="ovmse_timeout_terminal_5m_vs_6m"
CFG="configs/online_20261211_ovmse_timeout_terminal_5m_vs_6m.yaml"
FINAL="checkpoints/online_20261211_ovmse_timeout_terminal/5m_vs_6m/seed1/ovmse_paper_online_ovmse_seed1.pt"
LOG_DIR="${LOG_DIR:-logs/online_20261211_ovmse_timeout_terminal_5m_vs_6m}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_online_20261211_timeout_terminal}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

launch_one() {
  local gpu="$1" outdir="$2"
  shift 2
  if [[ -f "$FINAL" ]]; then
    log "[$TAG] skip: $FINAL already exists"
    return 0
  fi
  mkdir -p "$outdir"
  log "[$TAG] start gpu=$gpu config=$CFG"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$CFG" "$@" \
    > "$outdir/$TAG.out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$outdir/$TAG.rc"
  log "[$TAG] exit rc=$rc"
  return 0
}

smoke() {
  mkdir -p "$SMOKE_DIR"
  launch_one "$GPU" "$SMOKE_DIR" \
    t_max=1200 online.t_max=1200 \
    test_interval=600 online.test_interval=600 \
    num_eval_episodes=2 \
    batch_size=8 batch_size_run=1 buffer_size=20 \
    "checkpoint_dir=$SMOKE_DIR/$TAG" \
    "log_path=$SMOKE_DIR/$TAG/online.jsonl"
  local rc
  rc=$(cat "$SMOKE_DIR/$TAG.rc" 2>/dev/null || echo missing)
  if [[ "$rc" != "0" ]]; then
    log "[smoke] FAIL rc=$rc"
    tail -15 "$SMOKE_DIR/$TAG.out" 2>/dev/null | cut -c1-240
    return 1
  fi
  log "[smoke] PASS"
}

status() {
  local rc state
  rc=$(cat "$LOG_DIR/$TAG.rc" 2>/dev/null || echo -)
  if [[ -f "$FINAL" ]]; then state="done"; elif [[ "$rc" != "-" ]]; then state="exited rc=$rc"; else state="pending/running"; fi
  printf '%-36s %s\n' "$TAG" "$state"
  tail -3 "$LOG_DIR/$TAG.out" 2>/dev/null | cut -c1-200
}

case "${1:-run}" in
  smoke) smoke ;;
  run)
    setsid nohup bash "$0" run-detached > "$LOG_DIR/orchestrator.out" 2>&1 &
    echo $! > "$LOG_DIR/orchestrator.pid"
    log "arm started pid=$(cat "$LOG_DIR/orchestrator.pid") log=$LOG_DIR/orchestrator.out"
    ;;
  run-detached) launch_one "$GPU" "$LOG_DIR" ;;
  status) status ;;
  *) echo "usage: $0 [smoke|run|status]" >&2; exit 2 ;;
esac
