#!/usr/bin/env bash
# Joint-action directed exploration (Q_tot guided) on the global-KL base.
#
# Every arm runs on CUDA_VISIBLE_DEVICES=4, no other card is used.
#
#   arm                  map          seed  config
#   joint_3s_vs_5z       3s_vs_5z     1     configs/sage_val_global_joint_3s_vs_5z.yaml
#   joint_3s_vs_5z       3s_vs_5z     2     configs/sage_val_global_joint_3s_vs_5z.yaml
#   joint_5m_vs_6m       5m_vs_6m     1     configs/sage_val_global_joint_5m_vs_6m.yaml
#   uniform_5m_vs_6m     5m_vs_6m     1     configs/sage_val_global_joint_5m_vs_6m.yaml
#                                              (sage.explore_mode=uniform)
#
# The independent eps/N control on 3s_vs_5z already exists and is not rerun:
#   checkpoints/exp3_base_3s_vs_5z/seed1 and .../seed2
# It uses the same offline base, the same global KL and the same protocol, so
# the joint arms on that map are compared against it directly.
#
# Protocol (identical for every arm): 1,000,000 env steps, 32 greedy
# evaluation episodes every 20,000 steps.
#
# Usage:
#   nohup bash scripts/launch_sage_joint_explore.sh > logs/sage_joint_explore/master.log 2>&1 &
#   bash scripts/launch_sage_joint_explore.sh smoke    # short smoke run
#   bash scripts/launch_sage_joint_explore.sh status   # print the state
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

PY="${PY:-/home/jxy/miniconda3/envs/o2o-marl/bin/python}"
GPU="${GPU:-4}"
LOG_DIR="${LOG_DIR:-logs/sage_joint_explore}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_sage_joint_explore}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# arm | map | seed | config | extra overrides
ARMS=(
  "joint_3s_vs_5z|3s_vs_5z|1|configs/sage_val_global_joint_3s_vs_5z.yaml|"
  "joint_3s_vs_5z|3s_vs_5z|2|configs/sage_val_global_joint_3s_vs_5z.yaml|"
  "joint_5m_vs_6m|5m_vs_6m|1|configs/sage_val_global_joint_5m_vs_6m.yaml|"
  "uniform_5m_vs_6m|5m_vs_6m|1|configs/sage_val_global_joint_5m_vs_6m.yaml|sage.explore_mode=uniform"
)

ARM_PIDS=()

final_ckpt() {
  local root=$1 arm=$2 map=$3 seed=$4
  echo "$root/${arm}/seed${seed}/sage_globalkl_online_seed${seed}.pt"
}

run_arm() {
  local arm=$1 map=$2 seed=$3 config=$4 extra=$5 outdir=$6 root=$7 tmax=$8 interval=$9
  local eval_episodes=${10}
  local out="$outdir/${arm}_seed${seed}.out"
  local dir="$root/${arm}/seed${seed}"
  local final
  final=$(final_ckpt "$root" "$arm" "$map" "$seed")
  if [[ -f "$final" ]]; then
    log "[$arm seed$seed] skip: $final already exists"
    return 0
  fi
  if [[ ! -f "$config" ]]; then
    log "[$arm seed$seed] FATAL: missing config $config"
    return 2
  fi
  mkdir -p "$dir"
  log "[$arm seed$seed] start gpu=$GPU map=$map config=$config t_max=$tmax"
  (
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$config" \
      seed="$seed" \
      t_max="$tmax" test_interval="$interval" num_eval_episodes="$eval_episodes" \
      checkpoint_dir="$dir" \
      log_path="$dir/online.jsonl" \
      system_name="${arm}_${map}_seed${seed}" \
      $extra > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$outdir/${arm}_seed${seed}.rc"
    log "[$arm seed$seed] exit rc=$rc"
  ) &
  ARM_PIDS+=("$!")
}

launch_all() {
  local outdir=$1 root=$2 tmax=$3 interval=$4 eval_episodes=$5
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r arm map seed config extra <<< "$entry"
    run_arm "$arm" "$map" "$seed" "$config" "$extra" "$outdir" "$root" \
      "$tmax" "$interval" "$eval_episodes"
  done
  for pid in "${ARM_PIDS[@]}"; do
    wait "$pid"
  done
  log "all arms finished"
}

smoke() {
  mkdir -p "$SMOKE_DIR"
  ARM_PIDS=()
  launch_all "$SMOKE_DIR" "$SMOKE_DIR/checkpoints" 3000 1500 2
  local failed=0
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r arm map seed config extra <<< "$entry"
    local rc
    rc=$(cat "$SMOKE_DIR/${arm}_seed${seed}.rc" 2>/dev/null || echo missing)
    if [[ "$rc" != "0" ]]; then
      failed=1
      log "[smoke] FAIL $arm seed$seed rc=$rc"
      tail -25 "$SMOKE_DIR/${arm}_seed${seed}.out" 2>/dev/null | cut -c1-240
    else
      log "[smoke] PASS $arm seed$seed"
    fi
  done
  return $failed
}

status() {
  echo "=== arms ==="
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r arm map seed config extra <<< "$entry"
    local rc state
    rc=$(cat "$LOG_DIR/${arm}_seed${seed}.rc" 2>/dev/null || echo -)
    if [[ -f "$(final_ckpt checkpoints "$arm" "$map" "$seed")" ]]; then
      state="done"
    elif [[ "$rc" != "-" ]]; then
      state="exited rc=$rc"
    else
      state="pending/running"
    fi
    printf '%-22s %-12s seed=%s %s\n' "$arm" "$map" "$seed" "$state"
  done
  echo "=== gpu ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
}

case "${1:-run}" in
  smoke) smoke ;;
  status) status ;;
  run)
    log "launching ${#ARMS[@]} arms on gpu=$GPU, t_max=$TMAX, test_interval=$TEST_INTERVAL"
    ARM_PIDS=()
    launch_all "$LOG_DIR" checkpoints "$TMAX" "$TEST_INTERVAL" 32
    ;;
  *) echo "usage: $0 [run|smoke|status]" >&2; exit 2 ;;
esac
