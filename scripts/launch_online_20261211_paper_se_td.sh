#!/usr/bin/env bash
# OVMSE online, paper Sequential Exploration, 12-07 TD target (2026-12-11).
#
# Three arms, seed 1, all starting from
#   checkpoints/cfcql_offline_rerun_20261207/<map>/seed1/offline/ovmse_paper_seed1.pt
#   configs/online_20261211_ovmse_paper_se_td_<map>.yaml  (learner ovmse_paper)
#   maps: 5m_vs_6m, 6h_vs_8z, 3s_vs_5z
#
# The exploration rule is system.sequential_explore: false, i.e. every agent
# explores independently with probability epsilon_t / N -- Algorithm 2 of
# arXiv:2410.19450.  sequential_explore: true is the coordinated variant and is
# NOT the paper's SE; see documentation/ovmse_se_exploration_variants_20261210.md.
#
# The TD target is the 2026-12-07 one: envs/smacv1.py passes
# continuing_episode=True, so info["episode_limit"] is set on the step that
# reaches the time limit, td_terminated_flag returns 0.0 there and the last step
# of a timed-out episode has target r + gamma * Q(s').
# See documentation/ovmse_timeout_td_5m_vs_6m_20261211.md.
#
# GPU 0 runs 5m_vs_6m and 3s_vs_5z at the same time, GPU 1 runs 6h_vs_8z alone.
#
# Usage:
#   bash scripts/launch_online_20261211_paper_se_td.sh smoke [tag...]
#   bash scripts/launch_online_20261211_paper_se_td.sh run     # detached (default)
#   bash scripts/launch_online_20261211_paper_se_td.sh status
#
# A job whose final checkpoint already exists is skipped, so the queues can be
# restarted.  A failed job does not stop its queue; its exit code is recorded in
# logs/online_20261211/<tag>.rc.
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
LOG_DIR="${LOG_DIR:-logs/online_20261211}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_online_20261211_paper_se_td}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

declare -A CFG FINAL
for map in 5m_vs_6m 6h_vs_8z 3s_vs_5z; do
  CFG[ovmse_paper_se_td_$map]="configs/online_20261211_ovmse_paper_se_td_$map.yaml"
  FINAL[ovmse_paper_se_td_$map]="checkpoints/online_20261211/ovmse_paper_se_td/$map/seed1/ovmse_paper_online_ovmse_seed1.pt"
done

# GPU 0: two jobs at a time (5m_vs_6m and 3s_vs_5z).
QUEUE_GPU0=(ovmse_paper_se_td_5m_vs_6m ovmse_paper_se_td_3s_vs_5z)
# GPU 1: one job at a time (6h_vs_8z).
QUEUE_GPU1=(ovmse_paper_se_td_6h_vs_8z)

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
  log "=== online queue start: 3 arms, GPU0=2 jobs, GPU1=1 job ==="
  run_gpu_queue 0 2 "$LOG_DIR" "${QUEUE_GPU0[@]}" &
  local pid0=$!
  run_gpu_queue 1 1 "$LOG_DIR" "${QUEUE_GPU1[@]}" &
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
    tags=("${QUEUE_GPU0[@]}" "${QUEUE_GPU1[@]}")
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
    printf '%-34s %s\n' "$tag" "$state"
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
