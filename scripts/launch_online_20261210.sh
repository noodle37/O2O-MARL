#!/usr/bin/env bash
# Online phase with the paper's Sequential Exploration (epsilon_t / N per agent).
#
# Six arms, seed 1, all starting from
#   checkpoints/cfcql_offline_rerun_20261207/<map>/seed1/offline/ovmse_paper_seed1.pt
#   ovmse_epsn   : configs/online_20261210_ovmse_epsn_<map>.yaml    (learner ovmse_paper)
#   globalkl_epsn: configs/online_20261210_globalkl_epsn_<map>.yaml (SAGE variant globalkl)
#   maps         : 5m_vs_6m, 3s_vs_5z, 6h_vs_8z
#
# The exploration rule is system.sequential_explore: false (and
# sage.sequential_explore: false for the SAGE arms), i.e. every agent explores
# independently with probability epsilon_t / N -- Algorithm 2 of
# arXiv:2410.19450.  sequential_explore: true is the coordinated variant and is
# NOT the paper's SE; see documentation/ovmse_se_exploration_variants_20261210.md.
# Apart from that switch these runs repeat the 2026-12-07 arms.
#
# GPU 0 runs one job at a time, GPU 1 runs two jobs at a time, as requested.
#
# Usage:
#   bash scripts/launch_online_20261210.sh smoke   # short run of the smoke arms
#   bash scripts/launch_online_20261210.sh run     # start the detached queues (default)
#   bash scripts/launch_online_20261210.sh status  # print progress
#
# A job whose final checkpoint already exists is skipped, so the queues can be
# restarted.  A failed job does not stop its queue; its exit code is recorded in
# logs/online_20261210/<tag>.rc.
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
LOG_DIR="${LOG_DIR:-logs/online_20261210}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_online_20261210}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

declare -A CFG FINAL
for map in 3s_vs_5z 5m_vs_6m 6h_vs_8z; do
  CFG[ovmse_epsn_$map]="configs/online_20261210_ovmse_epsn_$map.yaml"
  FINAL[ovmse_epsn_$map]="checkpoints/online_20261210/ovmse_epsn/$map/seed1/ovmse_paper_online_ovmse_seed1.pt"
  CFG[globalkl_epsn_$map]="configs/online_20261210_globalkl_epsn_$map.yaml"
  FINAL[globalkl_epsn_$map]="checkpoints/online_20261210/globalkl_epsn/$map/seed1/sage_globalkl_online_seed1.pt"
done

# GPU 0: one job at a time (the two 3s_vs_5z arms).
QUEUE_GPU0=(ovmse_epsn_3s_vs_5z globalkl_epsn_3s_vs_5z)
# GPU 1: two jobs at a time, the 5m_vs_6m pair first, then the 6h_vs_8z pair.
QUEUE_GPU1=(ovmse_epsn_5m_vs_6m globalkl_epsn_5m_vs_6m ovmse_epsn_6h_vs_8z globalkl_epsn_6h_vs_8z)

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

# ------------------------------------------------- one GPU, SLOTS jobs at once
run_gpu_queue() {
  local gpu="$1" slots="$2" outdir="$3"
  shift 3
  local pids=() tag pid
  for tag in "$@"; do
    launch_one "$gpu" "$tag" "$outdir" &
    pids+=("$!")
    if (( ${#pids[@]} >= slots )); then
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
  log "=== online queue start: 6 arms, GPU0=1 job, GPU1=2 jobs ==="
  run_gpu_queue 0 1 "$LOG_DIR" "${QUEUE_GPU0[@]}" &
  local pid0=$!
  run_gpu_queue 1 2 "$LOG_DIR" "${QUEUE_GPU1[@]}" &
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
  local tags=("$@")
  if (( ${#tags[@]} == 0 )); then
    tags=(ovmse_epsn_5m_vs_6m globalkl_epsn_5m_vs_6m)
  fi
  local tag
  for tag in "${tags[@]}"; do
    local overrides=()
    while IFS= read -r line; do overrides+=("$line"); done < <(smoke_overrides "$tag")
    launch_one 0 "$tag" "$SMOKE_DIR" "${overrides[@]}" &
    local pid=$!
    wait "$pid" || true
  done
  local failed=0 rc
  for tag in "${tags[@]}"; do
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
    printf '%-28s %s\n' "$tag" "$state"
  done
  echo "=== gpu ==="
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-200 || echo none
}

case "${1:-run}" in
  smoke) shift; smoke "$@" ;;
  orchestrate) orchestrate ;;
  status) status ;;
  run)
    setsid nohup bash "$0" orchestrate > "$LOG_DIR/orchestrator.out" 2>&1 &
    echo $! > "$LOG_DIR/orchestrator.pid"
    log "queue started pid=$(cat "$LOG_DIR/orchestrator.pid") log=$LOG_DIR/orchestrator.out"
    ;;
  *) echo "usage: $0 [smoke [tag...]|run|status]" >&2; exit 2 ;;
esac
