#!/usr/bin/env bash
# Online phase on the 2026-12-07 rerun offline checkpoints.
#
# Six arms, seed 1, all starting from
#   checkpoints/cfcql_offline_rerun_20261207/<map>/seed1/offline/ovmse_paper_seed1.pt
#   globalkl   : configs/online_20261207_globalkl_<map>.yaml   (SAGE variant globalkl)
#   ovmse_se   : configs/online_20261207_ovmse_se_<map>.yaml   (OVMSE, sequential_explore true)
#   maps       : 5m_vs_6m, 6h_vs_8z, 3s_vs_5z
#
# Two jobs per GPU at a time, both GPUs busy: each GPU owns a queue of three jobs
# and starts the next one as soon as one of its two slots frees up.
#
# Usage:
#   bash scripts/launch_online_20261207.sh smoke   # short run of all six arms
#   bash scripts/launch_online_20261207.sh run     # start the detached queue (default)
#   bash scripts/launch_online_20261207.sh status  # print progress
#
# A job whose final checkpoint already exists is skipped, so the queue can be
# restarted.  A failed job does not stop the queue; its exit code is recorded in
# logs/online_20261207/<tag>.rc.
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
LOG_DIR="${LOG_DIR:-logs/online_20261207}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_online_20261207}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

declare -A CFG FINAL
for map in 3s_vs_5z 5m_vs_6m 6h_vs_8z; do
  CFG[globalkl_$map]="configs/online_20261207_globalkl_$map.yaml"
  FINAL[globalkl_$map]="checkpoints/online_20261207/globalkl/$map/seed1/sage_globalkl_online_seed1.pt"
  CFG[ovmse_se_$map]="configs/online_20261207_ovmse_se_$map.yaml"
  FINAL[ovmse_se_$map]="checkpoints/online_20261207/ovmse_se/$map/seed1/ovmse_paper_online_ovmse_seed1.pt"
done

# Per-GPU queues.  The 6h_vs_8z arms start first on both GPUs because they are the
# slowest; the remaining arms are balanced across the two queues.
QUEUE_GPU0=(globalkl_6h_vs_8z ovmse_se_3s_vs_5z globalkl_3s_vs_5z)
QUEUE_GPU1=(ovmse_se_6h_vs_8z globalkl_5m_vs_6m ovmse_se_5m_vs_6m)
SLOTS=2

# ------------------------------------------------------------------- one job
launch_one() {
  local gpu="$1" tag="$2" outdir="$3"
  shift 3
  local cfg="${CFG[$tag]}" final="${FINAL[$tag]}"
  if [[ -f "$final" ]]; then
    log "[$tag] skip: $final already exists"
    return 0
  fi
  mkdir -p "$outdir/$tag"
  log "[$tag] start gpu=$gpu config=$cfg"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$cfg" "$@" \
    > "$outdir/$tag.out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$outdir/$tag.rc"
  log "[$tag] exit rc=$rc"
  return 0
}

# ------------------------------------------------------- one GPU, SLOTS at once
run_gpu_queue() {
  local gpu="$1" outdir="$2"
  shift 2
  local pids=() tag pid
  for tag in "$@"; do
    launch_one "$gpu" "$tag" "$outdir" &
    pids+=("$!")
    if (( ${#pids[@]} >= SLOTS )); then
      wait "${pids[0]}" || true
      pids=("${pids[@]:1}")
    fi
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || true
  done
}

# ------------------------------------------------------------------ full run
orchestrate() {
  log "=== online queue start: 6 arms, 2 per GPU ==="
  run_gpu_queue 0 "$LOG_DIR" "${QUEUE_GPU0[@]}" &
  local pid0=$!
  run_gpu_queue 1 "$LOG_DIR" "${QUEUE_GPU1[@]}" &
  local pid1=$!
  wait "$pid0" || true
  wait "$pid1" || true
  log "=== online queue complete ==="
}

# --------------------------------------------------------------------- smoke
smoke_overrides() {
  local tag="$1"
  printf '%s\n' \
    t_max=1200 online.t_max=1200 \
    test_interval=600 online.test_interval=600 \
    num_eval_episodes=2 \
    batch_size=8 batch_size_run=1 buffer_size=20 \
    "checkpoint_dir=$SMOKE_DIR/$tag" \
    "log_path=$SMOKE_DIR/$tag/online.jsonl"
}

smoke() {
  mkdir -p "$SMOKE_DIR"
  local tag
  for tag in "${QUEUE_GPU0[@]}" "${QUEUE_GPU1[@]}"; do
    local overrides=()
    while IFS= read -r line; do overrides+=("$line"); done < <(smoke_overrides "$tag")
    launch_one 0 "$tag" "$SMOKE_DIR" "${overrides[@]}" &
    local pid=$!
    wait "$pid" || true
  done
  local failed=0 rc
  for tag in "${QUEUE_GPU0[@]}" "${QUEUE_GPU1[@]}"; do
    rc=$(cat "$SMOKE_DIR/$tag.rc" 2>/dev/null || echo missing)
    if [[ "$rc" != "0" ]]; then
      failed=1
      log "[smoke] FAIL $tag rc=$rc"
      tail -15 "$SMOKE_DIR/$tag.out" 2>/dev/null | cut -c1-240
    else
      log "[smoke] PASS $tag"
    fi
  done
  return $failed
}

# -------------------------------------------------------------------- status
status() {
  echo "=== orchestrator ==="
  tail -20 "$LOG_DIR/orchestrator.out" 2>/dev/null
  echo "=== jobs ==="
  local tag rc state
  for tag in "${QUEUE_GPU0[@]}" "${QUEUE_GPU1[@]}"; do
    rc=$(cat "$LOG_DIR/$tag.rc" 2>/dev/null || echo -)
    if [[ -f "${FINAL[$tag]}" ]]; then state="done"; elif [[ "$rc" != "-" ]]; then state="exited rc=$rc"; else state="pending/running"; fi
    printf '%-26s %s\n' "$tag" "$state"
  done
  echo "=== gpu ==="
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-200 || echo none
}

case "${1:-run}" in
  smoke) smoke ;;
  orchestrate) orchestrate ;;
  status) status ;;
  run)
    setsid nohup bash "$0" orchestrate > "$LOG_DIR/orchestrator.out" 2>&1 &
    echo $! > "$LOG_DIR/orchestrator.pid"
    log "queue started pid=$(cat "$LOG_DIR/orchestrator.pid") log=$LOG_DIR/orchestrator.out"
    ;;
  *) echo "usage: $0 [smoke|run|status]" >&2; exit 2 ;;
esac
