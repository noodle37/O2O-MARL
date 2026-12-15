#!/usr/bin/env bash
# Joint Boltzmann exploration with the 3,000,000 step online budget.
#
#   arm                map         seed  config
#   joint_3s_vs_5z_3m  3s_vs_5z   1     configs/sage_val_global_joint_3s_vs_5z_3m.yaml
#
# The 6h_vs_8z arm (configs/sage_val_global_joint_6h_vs_8z.yaml) was started in
# the same way on 2026-12-14 and stopped the same day after 142,097 steps; its
# partial log is in checkpoints/joint_6h_vs_8z/seed1/online.jsonl and its
# configuration in configs/sage_val_global_joint_6h_vs_8z.yaml.
#
# The budget is the 3,000,000 env steps of the OVMSE online runs
# (configs/cfcql_online_3s_vs_5z.yaml, configs/cfcql_online_6h_vs_8z.yaml),
# and the evaluation interval is the 10,000 steps of those runs, so the curves
# share their evaluation points.
#
# Offline bases:
#   3s_vs_5z  checkpoints/cfcql_offline_3s_vs_5z/seed1/ovmse_paper_seed1_best.pt
#   6h_vs_8z  checkpoints/cfcql_offline_6h_vs_8z/seed1/ovmse_paper_seed1_best.pt
#
# All three arms run on CUDA_VISIBLE_DEVICES=4, no other card is used.
#
# Outputs:
#   logs/joint_boltzmann_3m/<arm>_seed<seed>.out   stdout/stderr
#   logs/joint_boltzmann_3m/<arm>_seed<seed>.rc     exit code
#   checkpoints/<arm>/seed<seed>/online.jsonl       training log
#
# Usage:
#   nohup bash scripts/launch_joint_boltzmann_3m.sh > logs/joint_boltzmann_3m/master.log 2>&1 &
#   bash scripts/launch_joint_boltzmann_3m.sh status
#   bash scripts/launch_joint_boltzmann_3m.sh smoke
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
LOG_DIR="${LOG_DIR:-logs/joint_boltzmann_3m}"
TMAX="${TMAX:-3000000}"
TEST_INTERVAL="${TEST_INTERVAL:-10000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_joint_boltzmann_3m}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# arm | map | seed | config
ARMS=(
  "joint_3s_vs_5z_3m|3s_vs_5z|1|configs/sage_val_global_joint_3s_vs_5z_3m.yaml"
)

ARM_PIDS=()

run_arm() {
  local arm="$1" map="$2" seed="$3" config="$4" outdir="$5" root="$6" tmax="$7" interval="$8"
  local eval_episodes="${9}"
  local out="$outdir/${arm}_seed${seed}.out"
  local dir="$root/${arm}/seed${seed}"
  local final="$dir/sage_globalkl_online_seed${seed}.pt"
  if [[ -f "$final" ]]; then
    log "[$arm seed$seed] skip: $final already exists"
    return 0
  fi
  if [[ ! -f "$config" ]]; then
    log "[$arm seed$seed] FATAL: missing config $config"
    return 2
  fi
  mkdir -p "$dir"
  log "[$arm seed$seed] start gpu=$GPU map=$map t_max=$tmax interval=$interval"
  (
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$config" \
      seed="$seed" \
      t_max="$tmax" test_interval="$interval" num_eval_episodes="$eval_episodes" \
      checkpoint_dir="$dir" \
      log_path="$dir/online.jsonl" \
      system_name="${arm}_${map}_seed${seed}" > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$outdir/${arm}_seed${seed}.rc"
    log "[$arm seed$seed] exit rc=$rc"
  ) &
  ARM_PIDS+=("$!")
}

launch_all() {
  local outdir="$1" root="$2" tmax="$3" interval="$4" eval_episodes="$5"
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r arm map seed config <<< "$entry"
    run_arm "$arm" "$map" "$seed" "$config" "$outdir" "$root" "$tmax" "$interval" "$eval_episodes"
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
}

status() {
  echo "=== arms ==="
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r arm map seed config <<< "$entry"
    local rc state steps
    rc="$(cat "$LOG_DIR/${arm}_seed${seed}.rc" 2>/dev/null || echo -)"
    if [[ -f "checkpoints/${arm}/seed${seed}/sage_globalkl_online_seed${seed}.pt" ]]; then
      state="done"
    elif [[ "$rc" != "-" ]]; then
      state="exited rc=$rc"
    else
      steps="$(tail -1 "checkpoints/${arm}/seed${seed}/online.jsonl" 2>/dev/null | "$PY" -c 'import sys,json; r=json.loads(sys.stdin.read() or "{}"); print(int(r.get("t_env",0)))' 2>/dev/null || echo 0)"
      state="running (t_env=$steps)"
    fi
    printf '%-22s %-12s seed=%s %-28s\n' "$arm" "$map" "$seed" "$state"
  done
  echo "=== gpu ==="
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
}

case "${1:-run}" in
  smoke) smoke ;;
  status) status ;;
  run)
    log "launching ${#ARMS[@]} arms on gpu=$GPU t_max=$TMAX interval=$TEST_INTERVAL"
    ARM_PIDS=()
    launch_all "$LOG_DIR" checkpoints "$TMAX" "$TEST_INTERVAL" "$EVAL_EPISODES"
    ;;
  *) echo "usage: $0 [run|smoke|status]" >&2; exit 2 ;;
esac
