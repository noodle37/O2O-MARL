#!/usr/bin/env bash
# Joint Boltzmann attribution arms (minimal plan 2026-12-15).
#
# Map 3s_vs_5z, budget 1,000,000 env steps, seed 1, evaluation every 20,000
# steps with 32 episodes.  The four new arms are distributed over the two
# GPUs of this machine (two arms per card):
#
#   indep_top2_3s_vs_5z     per-agent eps/N draw restricted to the agent's own
#                           top-2 legal actions, greedy action excluded
#   joint_noguide_3s_vs_5z  top-k joint candidate set, uniform over non-greedy
#                           candidates
#   joint_q_3s_vs_5z        joint candidate set, score = zscore(Q_tot)
#   joint_u_3s_vs_5z        joint candidate set, score = 0.5 * zscore(U)
#
# Usage:
#   nohup setsid bash scripts/launch_joint_mechanism_arms.sh run #       > logs/joint_mechanism_arms/master.log 2>&1 &
#   bash scripts/launch_joint_mechanism_arms.sh status
#   bash scripts/launch_joint_mechanism_arms.sh smoke
#   bash scripts/launch_joint_mechanism_arms.sh run5m joint_q_5m_vs_6m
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
LOG_DIR="${LOG_DIR:-logs/joint_mechanism_arms}"
CONFIG="${CONFIG:-configs/sage_val_global_joint_3s_vs_5z.yaml}"
CONFIG_5M="${CONFIG_5M:-configs/sage_val_global_joint_5m_vs_6m.yaml}"
OFFLINE_BASE="${OFFLINE_BASE:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt}"
BEHAVIOUR_CACHE="${BEHAVIOUR_CACHE:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/behaviour}"
OFFLINE_BASE_5M="${OFFLINE_BASE_5M:-checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1_best.pt}"
BEHAVIOUR_CACHE_5M="${BEHAVIOUR_CACHE_5M:-checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/behaviour}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"

mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# stage 1: arm | seed | gpu | overrides
ARMS=(
  "indep_top2_3s_vs_5z|1|0|sage.explore_mode=uniform sage.explore_top_k=2 sage.explore_exclude_greedy=true"
  "joint_noguide_3s_vs_5z|1|0|sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none"
  "joint_q_3s_vs_5z|1|1|sage.joint_unc_mode=none sage.joint_unc_beta=0"
  "joint_u_3s_vs_5z|1|1|sage.joint_q_weight=0 sage.joint_unc_beta=0.5 sage.joint_unc_mode=disagree"
)

run_arm() {
  local name="$1" seed="$2" gpu="$3" overrides="$4" outdir="$5" root="$6"
  local config="${7:-$CONFIG}"
  local base_ckpt="${8:-$OFFLINE_BASE}"
  local behaviour="${9:-$BEHAVIOUR_CACHE}"
  local dir="$root/${name}/seed${seed}"
  local out="$outdir/${name}_seed${seed}.out"
  local final="$dir/sage_globalkl_online_seed${seed}.pt"
  if [[ -f "$final" ]]; then
    log "[$name seed$seed] skip: $final already exists"
    return 0
  fi
  if [[ ! -f "$base_ckpt" ]]; then
    log "[$name seed$seed] FATAL: missing offline base $base_ckpt"
    return 2
  fi
  mkdir -p "$dir"
  log "[$name seed$seed] start gpu=$gpu t_max=$TMAX interval=$TEST_INTERVAL overrides='$overrides'"
  (
    local ov
    read -r -a ov <<< "$overrides"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$config" \
      phase=online seed="$seed" \
      t_max="$TMAX" test_interval="$TEST_INTERVAL" num_eval_episodes="$EVAL_EPISODES" \
      checkpoint_path="$base_ckpt" behaviour_cache_dir="$behaviour" \
      checkpoint_dir="$dir" log_path="$dir/online.jsonl" \
      system_name="${name}_seed${seed}" \
      "${ov[@]}" > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$outdir/${name}_seed${seed}.rc"
    log "[$name seed$seed] exit rc=$rc"
  ) &
}

run_all() {
  local pids=()
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r name seed gpu overrides <<< "$entry"
    run_arm "$name" "$seed" "$gpu" "$overrides" "$LOG_DIR" checkpoints
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  log "all arms finished"
}

run5m() {
  local name="$1"
  local gpu="${GPU:-0}"
  local overrides
  case "$name" in
    joint_q_5m_vs_6m) overrides="sage.joint_unc_mode=none sage.joint_unc_beta=0" ;;
    joint_u_5m_vs_6m) overrides="sage.joint_q_weight=0 sage.joint_unc_beta=0.5 sage.joint_unc_mode=disagree" ;;
    indep_top2_5m_vs_6m) overrides="sage.explore_mode=uniform sage.explore_top_k=2 sage.explore_exclude_greedy=true" ;;
    joint_noguide_5m_vs_6m) overrides="sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none" ;;
    *) echo "unknown 5m arm $name" >&2; exit 2 ;;
  esac
  run_arm "$name" 1 "$gpu" "$overrides" "$LOG_DIR" checkpoints "$CONFIG_5M" "$OFFLINE_BASE_5M" "$BEHAVIOUR_CACHE_5M"
  wait
}

smoke() {
  local smoke_root="${SMOKE_DIR:-logs/smoke_joint_mechanism}"
  mkdir -p "$smoke_root"
  local pids=()
  local entries=(
    "smoke_indep_top2|1|1|${SMOKE_OVERRIDES:-} sage.explore_mode=uniform sage.explore_top_k=2 sage.explore_exclude_greedy=true"
    "smoke_joint_q|1|0|${SMOKE_OVERRIDES:-} sage.joint_unc_mode=none sage.joint_unc_beta=0"
  )
  for entry in "${entries[@]}"; do
    IFS='|' read -r name seed gpu overrides <<< "$entry"
    TMAX=6000 TEST_INTERVAL=3000 EVAL_EPISODES=2 run_arm "$name" "$seed" "$gpu" "$overrides" "$smoke_root" "$smoke_root/checkpoints"
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  log "smoke finished; logs under $smoke_root"
}

status() {
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r name seed gpu overrides <<< "$entry"
    local rc state steps
    rc="$(cat "$LOG_DIR/${name}_seed${seed}.rc" 2>/dev/null || echo -)"
    if [[ -f "checkpoints/${name}/seed${seed}/sage_globalkl_online_seed${seed}.pt" ]]; then
      state="done"
    elif [[ "$rc" != "-" ]]; then
      state="exited rc=$rc"
    else
      steps="$(tail -1 "checkpoints/${name}/seed${seed}/online.jsonl" 2>/dev/null | "$PY" -c 'import sys,json; r=json.loads(sys.stdin.read() or "{}"); print(int(r.get("t_env",0)))' 2>/dev/null || echo 0)"
      state="running (t_env=$steps)"
    fi
    printf '%-26s seed=%s gpu=%s %s\n' "$name" "$seed" "$gpu" "$state"
  done
  echo "=== gpus ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-160 || echo none
}

case "${1:-run}" in
  run) log "launching ${#ARMS[@]} arms on gpu 0/1 t_max=$TMAX interval=$TEST_INTERVAL"; run_all ;;
  run5m) shift; run5m "${1:?arm name required}" ;;
  smoke) smoke ;;
  status) status ;;
  *) echo "usage: $0 [run|run5m <arm>|smoke|status]" >&2; exit 2 ;;
esac
