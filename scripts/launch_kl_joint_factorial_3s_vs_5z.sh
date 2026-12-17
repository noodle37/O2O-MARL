#!/usr/bin/env bash
# 2x2 factorial experiment on 3s_vs_5z: Global KL x Joint Boltzmann.
# Seed 1, 1,000,000 env steps, 32 greedy evaluation episodes every 20,000 steps,
# all four arms on GPU 0, starting from the same offline best checkpoint.
#
#   armA_kl_off_joint_off : kl_mode=none   explore_mode=uniform
#   armB_kl_on_joint_off  : kl_mode=global explore_mode=uniform
#   armC_kl_off_joint_on  : kl_mode=none   explore_mode=joint
#   armD_kl_on_joint_on   : kl_mode=global explore_mode=joint
#
# The arms run in waves of MAX_PARALLEL=2 on GPU 0: wave 1 = A, B;
# wave 2 = C, D.  Each wave waits for both jobs before the next wave starts.
#
# Usage (nohup, fully automatic):
#   nohup setsid bash scripts/launch_kl_joint_factorial_3s_vs_5z.sh run \
#     > logs/factorial_kl_joint_3s_vs_5z/master.log 2>&1 < /dev/null &
#   bash scripts/launch_kl_joint_factorial_3s_vs_5z.sh status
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
CONFIG="${CONFIG:-configs/sage_val_global_joint_3s_vs_5z.yaml}"
OFFLINE_BASE="${OFFLINE_BASE:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt}"
BEHAVIOUR_CACHE="${BEHAVIOUR_CACHE:-checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/behaviour}"
ROOT="${ROOT:-checkpoints/factorial_kl_joint_3s_vs_5z}"
LOG_DIR="${LOG_DIR:-logs/factorial_kl_joint_3s_vs_5z}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
SEED="${SEED:-1}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"
GPU="${GPU:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-2}"

JOINT_FULL="sage.joint_top_k=2 sage.joint_max_candidates=512 sage.joint_candidate_mode=topk_product sage.joint_temperature=1.0 sage.joint_score_norm=zscore sage.joint_unc_mode=disagree sage.joint_unc_beta=0.5 sage.joint_ref_temperature=1.0 sage.joint_exclude_greedy=true sage.joint_q_weight=1.0"

ARMS=(
  "armA_kl_off_joint_off|sage.kl_mode=none sage.protection_weight_start=0.0 sage.protection_weight_end=0.0 sage.explore_mode=uniform"
  "armB_kl_on_joint_off|sage.kl_mode=global sage.explore_mode=uniform"
  "armC_kl_off_joint_on|sage.kl_mode=none sage.protection_weight_start=0.0 sage.protection_weight_end=0.0 sage.explore_mode=joint ${JOINT_FULL}"
  "armD_kl_on_joint_on|sage.kl_mode=global sage.explore_mode=joint ${JOINT_FULL}"
)

mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

run_arm() {
  local name="$1" seed="$2" gpu="$3" overrides="$4"
  local dir="$ROOT/${name}/seed${seed}"
  local out="$LOG_DIR/${name}_seed${seed}.out"
  local rcfile="$LOG_DIR/${name}_seed${seed}.rc"
  local final="$dir/sage_globalkl_online_seed${seed}.pt"
  if [[ -f "$final" ]]; then
    log "[$name seed$seed] skip: $final already exists"
    return 0
  fi
  if [[ ! -f "$OFFLINE_BASE" ]]; then
    log "[$name seed$seed] FATAL: missing offline base $OFFLINE_BASE"
    return 2
  fi
  mkdir -p "$dir"
  log "[$name seed$seed] start gpu=$gpu t_max=$TMAX interval=$TEST_INTERVAL overrides='$overrides'"
  (
    local ov
    read -r -a ov <<< "$overrides"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$CONFIG" \
      phase=online seed="$seed" \
      t_max="$TMAX" test_interval="$TEST_INTERVAL" num_eval_episodes="$EVAL_EPISODES" \
      eval_env_seed="$EVAL_ENV_SEED" \
      checkpoint_path="$OFFLINE_BASE" behaviour_cache_dir="$BEHAVIOUR_CACHE" \
      checkpoint_dir="$dir" log_path="$dir/online.jsonl" \
      system_name="factorial_${name}_seed${seed}" \
      "${ov[@]}" > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$rcfile"
    log "[$name seed$seed] exit rc=$rc"
  ) &
  RUN_PIDS+=("$!")
}

run_wave() {
  local entries=("$@")
  local wave_names=()
  RUN_PIDS=()
  for entry in "${entries[@]}"; do
    IFS='|' read -r name overrides <<< "$entry"
    wave_names+=("$name")
    run_arm "$name" "$SEED" "$GPU" "$overrides"
  done
  log "wave running: ${wave_names[*]}"
  for pid in "${RUN_PIDS[@]}"; do wait "$pid"; done
  log "wave finished: ${wave_names[*]}"
}

run_all() {
  local n=${#ARMS[@]}
  local i=0
  while (( i < n )); do
    local wave=("${ARMS[@]:i:MAX_PARALLEL}")
    run_wave "${wave[@]}"
    i=$(( i + MAX_PARALLEL ))
  done
  log "all arms finished"
}

status() {
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r name _overrides <<< "$entry"
    local rc state steps
    rc="$(cat "$LOG_DIR/${name}_seed${SEED}.rc" 2>/dev/null || echo -)"
    local logf="$ROOT/${name}/seed${SEED}/online.jsonl"
    if [[ -f "$ROOT/${name}/seed${SEED}/sage_globalkl_online_seed${SEED}.pt" ]]; then
      state="done"
    elif [[ "$rc" != "-" ]]; then
      state="exited rc=$rc"
    elif [[ -f "$logf" ]]; then
      steps="$(tail -1 "$logf" | "$PY" -c 'import sys,json; print(int(json.loads(sys.stdin.read() or "{}").get("t_env",0)))' 2>/dev/null || echo 0)"
      state="running (t_env=$steps)"
    else
      state="pending"
    fi
    printf '%-26s seed=%s gpu=%s %s\n' "$name" "$SEED" "$GPU" "$state"
  done
  echo "=== gpus ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-180 || echo none
}

case "${1:-run}" in
  run) log "launching ${#ARMS[@]} arms on gpu $GPU max_parallel=$MAX_PARALLEL t_max=$TMAX interval=$TEST_INTERVAL seed=$SEED"; run_all ;;
  status) status ;;
  *) echo "usage: $0 [run|status]" >&2; exit 2 ;;
esac
