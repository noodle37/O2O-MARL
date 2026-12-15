#!/usr/bin/env bash
# JEPA on two SMAC maps with the same budgets as the other algorithms:
#   offline  10,000,000 filled steps  (configs/ovmse_3s_vs_5z_medium.yaml and
#                                          configs/ovmse_offline_5m_vs_6m_medium.yaml: t_max 10000000)
#   online   3,000,000 env steps      (configs/online_20261207_globalkl_*.yaml: t_max 3000000)
#
# Offline stage runs on two cards in parallel:
#   GPU 0 -> 3s_vs_5z
#   GPU 1 -> 5m_vs_6m
# Online stage runs both maps on GPU 1 (sequential by default, so the two
# processes never share the 11 GB card; set ONLINE_MODE=parallel to run them
# concurrently after checking free VRAM).
#
# The orchestrator is detached with setsid nohup, so closing the terminal does
# not stop the pipeline. Every stage writes its exit code to a .rc file and is
# skipped when its final checkpoint already exists, so the script can be
# re-invoked to resume after a crash.
#
# Usage:
#   bash scripts/launch_jepa_two_maps.sh smoke    # short end-to-end check on both maps
#   bash scripts/launch_jepa_two_maps.sh run      # launch the full pipeline detached
#   bash scripts/launch_jepa_two_maps.sh status   # progress of every stage
#   bash scripts/launch_jepa_two_maps.sh monitor  # follow the orchestrator log
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
SEED="${SEED:-1}"
OFF_T_MAX="${OFF_T_MAX:-10000000}"
ON_T_MAX="${ON_T_MAX:-3000000}"
ROOT="${ROOT:-checkpoints/jepa_10m}"
LOGS="${LOGS:-logs/jepa_10m}"
GPU_3S="${GPU_3S:-0}"
GPU_5M="${GPU_5M:-1}"
ONLINE_GPU="${ONLINE_GPU:-1}"
ONLINE_MODE="${ONLINE_MODE:-sequential}"

MAP_3S="3s_vs_5z"
MAP_5M="5m_vs_6m"

offline_cfg() {
  case "$1" in
    "$MAP_3S") echo "configs/jepa_offline_10m_3s_vs_5z.yaml" ;;
    "$MAP_5M") echo "configs/jepa_offline_10m_5m_vs_6m.yaml" ;;
    *) echo "unknown map $1" >&2; exit 2 ;;
  esac
}

online_cfg() {
  case "$1" in
    "$MAP_3S") echo "configs/jepa_online_3s_vs_5z.yaml" ;;
    "$MAP_5M") echo "configs/jepa_online_5m_vs_6m.yaml" ;;
    *) echo "unknown map $1" >&2; exit 2 ;;
  esac
}

log() { echo "[$(date '+%F %T')] $*"; }

offline_stage() {
  local map="$1" gpu="$2"
  local ck="$ROOT/$map/seed$SEED/offline"
  local lg="$LOGS/$map"
  mkdir -p "$ck" "$lg"
  local cfcql_final="$ck/ovmse_paper_seed$SEED.pt"
  local jepa_final="$ck/jepa_offline_seed$SEED.pt"
  if [[ -f "$cfcql_final" && -f "$jepa_final" ]]; then
    log "[offline $map] skip: final checkpoints already exist"
    echo 0 > "$lg/offline.rc"
    return 0
  fi
  log "[offline $map] start gpu=$gpu t_max=$OFF_T_MAX cfg=$(offline_cfg "$map")"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$(offline_cfg "$map")" \
    phase=offline seed="$SEED" t_max="$OFF_T_MAX" \
    checkpoint_dir="$ck" \
    behaviour_cache_dir="$ck/behaviour" \
    checkpoint_path="$cfcql_final" \
    log_path="$lg/offline.jsonl" \
    > "$lg/offline.out" 2>&1
  local rc=$?
  echo "$rc" > "$lg/offline.rc"
  log "[offline $map] exit rc=$rc"
  return $rc
}

online_stage() {
  local map="$1" gpu="$2"
  local ck="$ROOT/$map/seed$SEED/offline"
  local on="$ROOT/$map/seed$SEED/online"
  local lg="$LOGS/$map"
  mkdir -p "$on" "$lg"
  local final="$on/jepa_online_seed$SEED.pt"
  if [[ -f "$final" ]]; then
    log "[online $map] skip: $final already exists"
    echo 0 > "$lg/online.rc"
    return 0
  fi
  if [[ ! -f "$ck/ovmse_paper_seed$SEED.pt" || ! -f "$ck/jepa_offline_seed$SEED.pt" ]]; then
    log "[online $map] SKIP: offline checkpoints missing under $ck"
    echo 2 > "$lg/online.rc"
    return 2
  fi
  log "[online $map] start gpu=$gpu t_max=$ON_T_MAX cfg=$(online_cfg "$map")"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$(online_cfg "$map")" \
    phase=online seed="$SEED" t_max="$ON_T_MAX" \
    checkpoint_path="$ck/ovmse_paper_seed$SEED.pt" \
    jepa.checkpoint_path="$ck/jepa_offline_seed$SEED.pt" \
    checkpoint_dir="$on" \
    log_path="$lg/online.jsonl" \
    > "$lg/online.out" 2>&1
  local rc=$?
  echo "$rc" > "$lg/online.rc"
  log "[online $map] exit rc=$rc"
  return $rc
}

orchestrate() {
  mkdir -p "$LOGS"
  log "=== JEPA two-map pipeline: offline $OFF_T_MAX steps, online $ON_T_MAX steps ==="
  log "    offline: $MAP_3S on GPU $GPU_3S | $MAP_5M on GPU $GPU_5M (parallel)"
  log "    online : both maps on GPU $ONLINE_GPU (mode=$ONLINE_MODE)"
  log "    code HEAD: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

  log "[stage 1] offline (both maps in parallel)"
  offline_stage "$MAP_3S" "$GPU_3S" &
  local pid_3s=$!
  offline_stage "$MAP_5M" "$GPU_5M" &
  local pid_5m=$!
  wait "$pid_3s"; local rc_3s=$?
  wait "$pid_5m"; local rc_5m=$?
  log "[stage 1] offline rc: $MAP_3S=$rc_3s $MAP_5M=$rc_5m"
  if (( rc_3s != 0 || rc_5m != 0 )); then
    log "[stage 1] FAILED, online stage not started"
    return 1
  fi

  log "[stage 2] online (mode=$ONLINE_MODE, gpu=$ONLINE_GPU)"
  if [[ "$ONLINE_MODE" == "parallel" ]]; then
    online_stage "$MAP_3S" "$ONLINE_GPU" &
    local p3=$!
    online_stage "$MAP_5M" "$ONLINE_GPU" &
    local p5=$!
    wait "$p3"; local o3=$?
    wait "$p5"; local o5=$?
    log "[stage 2] online rc: $MAP_3S=$o3 $MAP_5M=$o5"
    (( o3 == 0 && o5 == 0 )) && return 0 || return 1
  fi
  local rc_all=0
  for map in "$MAP_3S" "$MAP_5M"; do
    online_stage "$map" "$ONLINE_GPU"
    local rc=$?
    log "[stage 2] online $map rc=$rc"
    (( rc == 0 )) || rc_all=1
  done
  log "[stage 2] done (rc_all=$rc_all)"
  return $rc_all
}

smoke() {
  local sroot="${SMOKE_DIR:-logs/smoke_jepa_two_maps}"
  mkdir -p "$sroot"
  local map gpu
  for map in "$MAP_3S" "$MAP_5M"; do
    [[ "$map" == "$MAP_3S" ]] && gpu="$GPU_3S" || gpu="$GPU_5M"
    local soff="$sroot/$map/offline"
    local son="$sroot/$map/online"
    mkdir -p "$soff" "$son"
    log "[smoke $map] offline 400 steps on gpu=$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$(offline_cfg "$map")" \
      phase=offline seed="$SEED" t_max=400 \
      test_interval=200 num_eval_episodes=2 \
      batch_size=8 batch_size_run=1 \
      system.max_behaviour_filled_steps=100 \
      checkpoint_dir="$soff" \
      behaviour_cache_dir="$soff/behaviour" \
      checkpoint_path="$soff/ovmse_paper_seed$SEED.pt" \
      log_path="$sroot/$map/offline.jsonl" \
      > "$sroot/$map/offline.out" 2>&1
    local rc=$?
    if (( rc != 0 )); then
      log "[smoke $map] FAIL offline rc=$rc"
      tail -25 "$sroot/$map/offline.out" | cut -c1-240
      return $rc
    fi
    log "[smoke $map] online 1200 steps on gpu=$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$(online_cfg "$map")" \
      phase=online seed="$SEED" t_max=1200 \
      test_interval=600 num_eval_episodes=2 \
      batch_size=8 batch_size_run=2 buffer_size=20 \
      jepa.batch_size=16 \
      planner.eval_episodes=2 planner.eval_every=1 \
      checkpoint_path="$soff/ovmse_paper_seed$SEED.pt" \
      jepa.checkpoint_path="$soff/jepa_offline_seed$SEED.pt" \
      checkpoint_dir="$son" \
      log_path="$sroot/$map/online.jsonl" \
      > "$sroot/$map/online.out" 2>&1
    rc=$?
    if (( rc != 0 )); then
      log "[smoke $map] FAIL online rc=$rc"
      tail -30 "$sroot/$map/online.out" | cut -c1-240
      return $rc
    fi
    log "[smoke $map] PASS"
  done
  log "[smoke] all maps PASS (logs in $sroot)"
  return 0
}

status() {
  echo "=== checkpoints ==="
  for map in "$MAP_3S" "$MAP_5M"; do
    echo "--- $map"
    ls -la "$ROOT/$map/seed$SEED/offline" "$ROOT/$map/seed$SEED/online" 2>/dev/null | sed 's/^/    /'
  done
  echo "=== rc files ==="
  for map in "$MAP_3S" "$MAP_5M"; do
    for stage in offline online; do
      f="$LOGS/$map/$stage.rc"
      [[ -f "$f" ]] && echo "    $map $stage rc=$(cat "$f")" || echo "    $map $stage rc=(pending)"
    done
  done
  echo "=== log tails ==="
  for map in "$MAP_3S" "$MAP_5M"; do
    for stage in offline online; do
      echo "--- $map $stage"
      tail -4 "$LOGS/$map/$stage.out" 2>/dev/null | cut -c1-200 | sed 's/^/    /'
    done
  done
  echo "=== evaluation points so far ==="
  for map in "$MAP_3S" "$MAP_5M"; do
    for stage in offline online; do
      f="$LOGS/$map/$stage.jsonl"
      if [[ -f "$f" ]]; then
        n=$(grep -c 'evaluation/win_rate' "$f" || true)
        last=$(grep 'evaluation/win_rate' "$f" | tail -1 | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(f\"t_env={d.get('t_env')} win={d.get('evaluation/win_rate'):.4f}\")" 2>/dev/null || echo "-")
        echo "    $map $stage: $n eval points, last $last"
      fi
    done
  done
  echo "=== gpus ==="
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-160 || echo "    none"
}

case "${1:-run}" in
  smoke) smoke ;;
  orchestrate) orchestrate ;;
  status) status ;;
  monitor) tail -f "$LOGS/orchestrator.out" ;;
  run)
    mkdir -p "$LOGS"
    setsid nohup bash "$0" orchestrate > "$LOGS/orchestrator.out" 2>&1 &
    echo $! > "$LOGS/orchestrator.pid"
    log "started pid=$(cat "$LOGS/orchestrator.pid") offline=$OFF_T_MAX online=$ON_T_MAX log=$LOGS/orchestrator.out"
    ;;
  *) echo "usage: $0 [smoke|run|status|monitor]" >&2; exit 2 ;;
esac
