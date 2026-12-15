#!/usr/bin/env bash
# Baseline arms on 3s_vs_5z (CFCQL Medium), several seeds, two GPUs, detached.
#
#   GPU0  MaROAD online (3M) and MaPEX online (3M), SLOTS jobs at a time
#   GPU1  MaCal-QL chains (offline 10M -> online 3M), SLOTS chains at a time
#
# Every seed is independent:
#   MaROAD / MaPEX start from that seed's own 2026-12-07 rerun offline
#   checkpoint (10M CFCQL offline steps; seeds 1, 2 and 3 are all present):
#     checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed<N>/offline/ovmse_paper_seed<N>.pt
#   MaCal-QL runs its own offline pretraining first (10M steps) and its online
#   phase continues from that run's own best checkpoint (transfer.mode none).
#
# Usage:
#   bash scripts/launch_baselines_3s_vs_5z_20261209.sh smoke   # short run, SMOKE_SEEDS
#   bash scripts/launch_baselines_3s_vs_5z_20261209.sh run     # start detached (default)
#   bash scripts/launch_baselines_3s_vs_5z_20261209.sh status  # print progress
#
# Overrides: SEEDS ("1 2 3"), SLOTS (jobs per GPU, default 2), ROOT, LOG_DIR,
#            SMOKE_DIR, SMOKE_SEEDS, OFFLINE_ROOT, PY.  SEED=<n> is accepted as
#            SEEDS=<n>.
#
# A job whose final checkpoint already exists is skipped, and a job whose
# process is already running is skipped as well, so the queue can be started
# again while an earlier launch is still working.  A failed job does not stop
# the others; its exit code is recorded in <LOG_DIR>/<tag>.rc.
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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
SEEDS="${SEEDS:-${SEED:-1 2 3}}"
SLOTS="${SLOTS:-2}"
ROOT="${ROOT:-checkpoints/baselines_3s_vs_5z_20261209}"
LOG_DIR="${LOG_DIR:-logs/baselines_3s_vs_5z_20261209}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_baselines_3s_vs_5z_20261209}"
SMOKE_SEEDS="${SMOKE_SEEDS:-1}"
OFFLINE_ROOT="${OFFLINE_ROOT:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z}"
SKIP_GUARD=0
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

CFG_ROAD=configs/road_3s_vs_5z.yaml
CFG_MAPEX=configs/mapex_3s_vs_5z.yaml
CFG_MACAL=configs/macal_3s_vs_5z.yaml

# ------------------------------------------------------------------- paths
road_dir()        { echo "$ROOT/road/seed$1"; }
mapex_dir()       { echo "$ROOT/mapex/seed$1/online"; }
macal_off_dir()   { echo "$ROOT/macal/seed$1/offline"; }
macal_on_dir()    { echo "$ROOT/macal/seed$1/online"; }
offline_start()   { echo "$OFFLINE_ROOT/seed$1/offline/ovmse_paper_seed$1.pt"; }
behaviour_start() { echo "$OFFLINE_ROOT/seed$1/offline/behaviour"; }
final_road()      { echo "$(road_dir "$1")/ovmse_paper_online_full_td_seed$1.pt"; }
final_mapex()     { echo "$(mapex_dir "$1")/mapex_online_full_td_seed$1.pt"; }
final_macal_off() { echo "$(macal_off_dir "$1")/macal_ql_seed$1.pt"; }
final_macal_on()  { echo "$(macal_on_dir "$1")/macal_online_none_seed$1.pt"; }

# A pid file written by this script, or any live train.py process for the same
# config and seed (an earlier launch), counts as running.
is_running() {  # tag cfg seed [phase]
  local tag="$1" cfg="$2" seed="$3" phase="${4:-}"
  local pidfile="$LOG_DIR/$tag.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    return 0
  fi
  if [[ -n "$phase" ]]; then
    pgrep -f "train\.py --config $cfg .*phase=$phase.*seed=$seed([^0-9]|\$)" >/dev/null 2>&1
  else
    pgrep -f "train\.py --config $cfg .*seed=$seed([^0-9]|\$)" >/dev/null 2>&1
  fi
}

rc_of() {  # name seed
  local f="$LOG_DIR/$1_seed$2.rc"
  # The single-seed launch that ran before this script was extended wrote
  # <name>.rc without the seed suffix.
  [[ -f "$f" ]] || f="$LOG_DIR/$1.rc"
  cat "$f" 2>/dev/null || echo -
}

# ------------------------------------------------------------------- one job
run_job() {  # gpu tag cfg seed outdir [overrides...]
  local gpu="$1" tag="$2" cfg="$3" seed="$4" outdir="$5"
  shift 5
  mkdir -p "$outdir"
  # MaCal-QL runs the offline and the online phase from the same config, so the
  # phase has to be part of the "already running" test.
  local phase="" arg
  for arg in "$@"; do
    case "$arg" in phase=*) phase="${arg#phase=}" ;; esac
  done
  if [[ "$SKIP_GUARD" != "1" ]] && is_running "$tag" "$cfg" "$seed" "$phase"; then
    log "[$tag] skip: a process for $cfg seed=$seed is already running"
    return 0
  fi
  log "[$tag] start gpu=$gpu config=$cfg"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$cfg" "$@" \
    > "$outdir/$tag.out" 2>&1 &
  local pid=$!
  echo "$pid" > "$outdir/$tag.pid"
  wait "$pid"
  local rc=$?
  printf '%s\n' "$rc" > "$outdir/$tag.rc"
  log "[$tag] exit rc=$rc"
  return 0
}

# ------------------------------------------------------------------- chains
road_chain() {  # gpu seed outdir [overrides...]
  local gpu="$1" seed="$2" outdir="$3"
  shift 3
  if [[ -f "$(final_road "$seed")" ]]; then
    log "[road_seed$seed] skip: final checkpoint exists"
    return 0
  fi
  local dir
  dir="$(road_dir "$seed")"
  run_job "$gpu" "road_seed$seed" "$CFG_ROAD" "$seed" "$outdir" \
    "seed=$seed" \
    "checkpoint_dir=$dir" \
    "log_path=$dir/online.jsonl" \
    "checkpoint_path=$(offline_start "$seed")" "$@"
}

mapex_chain() {  # gpu seed outdir [overrides...]
  local gpu="$1" seed="$2" outdir="$3"
  shift 3
  if [[ -f "$(final_mapex "$seed")" ]]; then
    log "[mapex_seed$seed] skip: final checkpoint exists"
    return 0
  fi
  local dir
  dir="$(mapex_dir "$seed")"
  run_job "$gpu" "mapex_seed$seed" "$CFG_MAPEX" "$seed" "$outdir" \
    "seed=$seed" \
    "checkpoint_dir=$dir" "online.checkpoint_dir=$dir" \
    "log_path=$dir/online.jsonl" "online.log_path=$dir/online.jsonl" \
    "checkpoint_path=$(offline_start "$seed")" \
    "behaviour_cache_dir=$(behaviour_start "$seed")" "$@"
}

macal_chain() {  # gpu seed outdir [overrides...]
  local gpu="$1" seed="$2" outdir="$3"
  shift 3
  local off_dir on_dir
  off_dir="$(macal_off_dir "$seed")"
  on_dir="$(macal_on_dir "$seed")"
  if [[ -f "$(final_macal_off "$seed")" ]]; then
    log "[macal_offline_seed$seed] skip: final checkpoint exists"
  else
    run_job "$gpu" "macal_offline_seed$seed" "$CFG_MACAL" "$seed" "$outdir" \
      phase=offline "seed=$seed" \
      "checkpoint_dir=$off_dir" \
      "log_path=$off_dir/offline.jsonl" \
      "behaviour_cache_dir=$off_dir/behaviour" "$@"
  fi
  if [[ ! -f "$(final_macal_off "$seed")" ]]; then
    log "[macal_online_seed$seed] offline final checkpoint missing, skipping the online phase"
    return 1
  fi
  # Freeze a copy of the offline weights so nothing downstream can touch them.
  cp -p "$off_dir/macal_ql_seed${seed}_best.pt" \
    "$off_dir/offline_pretrained_frozen.pt" 2>/dev/null || true
  if [[ -f "$(final_macal_on "$seed")" ]]; then
    log "[macal_online_seed$seed] skip: final checkpoint exists"
    return 0
  fi
  run_job "$gpu" "macal_online_seed$seed" "$CFG_MACAL" "$seed" "$outdir" \
    phase=online "seed=$seed" \
    "checkpoint_dir=$on_dir" \
    "log_path=$on_dir/online.jsonl" \
    "checkpoint_path=$off_dir/macal_ql_seed${seed}_best.pt" "$@"
}

run_chain() {  # gpu tag outdir
  local gpu="$1" tag="$2" outdir="$3"
  local arm="${tag%%_*}" seed="${tag##*_}"
  case "$arm" in
    road)  road_chain  "$gpu" "$seed" "$outdir" ;;
    mapex) mapex_chain "$gpu" "$seed" "$outdir" ;;
    macal) macal_chain "$gpu" "$seed" "$outdir" ;;
    *) log "[$tag] unknown arm"; return 1 ;;
  esac
}

# One GPU, SLOTS chains at a time.
run_gpu_queue() {  # gpu outdir tag...
  local gpu="$1" outdir="$2"
  shift 2
  local pids=() tag pid
  for tag in "$@"; do
    ( run_chain "$gpu" "$tag" "$outdir" ) &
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

# ---------------------------------------------------------------- full run
orchestrate() {
  local q0=() q1=() seed
  for seed in $SEEDS; do
    q0+=("road_seed$seed" "mapex_seed$seed")
    q1+=("macal_seed$seed")
  done
  log "=== baselines 3s_vs_5z start: seeds=[$SEEDS] slots=$SLOTS ==="
  log "=== gpu0 queue: ${q0[*]} ==="
  log "=== gpu1 queue: ${q1[*]} ==="
  run_gpu_queue 0 "$LOG_DIR" "${q0[@]}" &
  local p0=$!
  run_gpu_queue 1 "$LOG_DIR" "${q1[@]}" &
  local p1=$!
  wait "$p0" || true
  wait "$p1" || true
  log "=== baselines 3s_vs_5z complete ==="
}

# --------------------------------------------------------------------- smoke
smoke() {
  mkdir -p "$SMOKE_DIR"
  # The smoke runs share the GPUs with the real queue, so they must not be
  # skipped by the "already running" guard.
  SKIP_GUARD=1
  local overrides=(
    t_max=1200 online.t_max=1200
    test_interval=600 online.test_interval=600
    num_eval_episodes=2
    batch_size=8 batch_size_run=1 buffer_size=20
  )
  local fail=0 seed sdir tag rc
  for seed in $SMOKE_SEEDS; do
    sdir="$SMOKE_DIR/seed$seed"
    mkdir -p "$sdir"
    # GPU0: road + mapex, GPU1: macal offline; the macal online phase follows.
    run_job 0 "road_smoke_seed$seed" "$CFG_ROAD" "$seed" "$sdir" "${overrides[@]}" \
      "seed=$seed" "checkpoint_dir=$sdir/road" "log_path=$sdir/road/online.jsonl" \
      "checkpoint_path=$(offline_start "$seed")" &
    local p0=$!
    run_job 0 "mapex_smoke_seed$seed" "$CFG_MAPEX" "$seed" "$sdir" "${overrides[@]}" \
      "seed=$seed" "checkpoint_dir=$sdir/mapex" "online.checkpoint_dir=$sdir/mapex" \
      "log_path=$sdir/mapex/online.jsonl" "online.log_path=$sdir/mapex/online.jsonl" \
      "checkpoint_path=$(offline_start "$seed")" \
      "behaviour_cache_dir=$(behaviour_start "$seed")" &
    local p1=$!
    run_job 1 "macal_offline_smoke_seed$seed" "$CFG_MACAL" "$seed" "$sdir" "${overrides[@]}" \
      phase=offline "seed=$seed" "checkpoint_dir=$sdir/macal/offline" \
      "log_path=$sdir/macal/offline/offline.jsonl" \
      "behaviour_cache_dir=$sdir/macal/offline/behaviour" &
    local p2=$!
    wait "$p0" || true
    wait "$p1" || true
    wait "$p2" || true

    if [[ -f "$sdir/macal/offline/macal_ql_seed${seed}.pt" ]]; then
      run_job 1 "macal_online_smoke_seed$seed" "$CFG_MACAL" "$seed" "$sdir" "${overrides[@]}" \
        phase=online "seed=$seed" "checkpoint_dir=$sdir/macal/online" \
        "log_path=$sdir/macal/online/online.jsonl" \
        "checkpoint_path=$sdir/macal/offline/macal_ql_seed${seed}_best.pt"
    else
      log "[smoke] FAIL macal_offline_seed$seed: no final checkpoint"
      fail=1
    fi

    for tag in "road_smoke_seed$seed" "mapex_smoke_seed$seed" \
               "macal_offline_smoke_seed$seed" "macal_online_smoke_seed$seed"; do
      rc=$(cat "$sdir/$tag.rc" 2>/dev/null || echo missing)
      if [[ "$rc" != "0" ]]; then
        fail=1
        log "[smoke] FAIL $tag rc=$rc"
        tail -15 "$sdir/$tag.out" 2>/dev/null | cut -c1-240
      else
        log "[smoke] PASS $tag"
      fi
    done
  done
  return $fail
}

# -------------------------------------------------------------------- status
status() {
  echo "=== orchestrator ==="
  tail -20 "$LOG_DIR/orchestrator.out" 2>/dev/null
  echo "=== jobs ==="
  local seed name cfg phase final rc state
  for seed in $SEEDS; do
    while IFS='|' read -r name cfg phase final; do
      rc="$(rc_of "$name" "$seed")"
      if [[ -f "$final" ]]; then
        state="done"
      elif is_running "${name}_seed$seed" "$cfg" "$seed" "$phase"; then
        state="running"
      elif [[ "$rc" != "-" ]]; then
        state="exited rc=$rc"
      else
        state="pending"
      fi
      printf '%-28s %s\n' "${name}_seed${seed}" "$state"
    done <<EOF
road|$CFG_ROAD||$(final_road "$seed")
mapex|$CFG_MAPEX||$(final_mapex "$seed")
macal_offline|$CFG_MACAL|offline|$(final_macal_off "$seed")
macal_online|$CFG_MACAL|online|$(final_macal_on "$seed")
EOF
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
    log "queue started pid=$(cat "$LOG_DIR/orchestrator.pid") seeds=[$SEEDS] slots=$SLOTS log=$LOG_DIR/orchestrator.out"
    ;;
  *) echo "usage: $0 [smoke|run|status]" >&2; exit 2 ;;
esac
