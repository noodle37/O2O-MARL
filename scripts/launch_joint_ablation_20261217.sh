#!/usr/bin/env bash
# 3s_vs_5z joint-exploration ablation queue, seed 1, 1,000,000 env steps.
# All jobs use the fixed evaluation environment eval_env_seed=424242.
# New runs: the four arms whose 2026-12-15 runs used the training env for
# evaluation, plus the matched deviation-count random control.
# Reusable completed runs: Independent Uniform and Joint Q+U from
# checkpoints/factorial_kl_joint_3s_vs_5z/.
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
ROOT="${ROOT:-checkpoints/joint_ablation_20261217}"
LOG_DIR="${LOG_DIR:-logs/joint_ablation_20261217}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
EVAL_ENV_SEED="${EVAL_ENV_SEED:-424242}"
SEED="${SEED:-1}"

mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# name | gpu | overrides
ARMS=(
  "indep_top2_3s_vs_5z|0|sage.kl_mode=global sage.explore_mode=uniform sage.explore_top_k=2 sage.explore_exclude_greedy=true"
  "joint_noguide_3s_vs_5z|0|sage.kl_mode=global sage.explore_mode=joint sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none"
  "joint_q_3s_vs_5z|0|sage.kl_mode=global sage.explore_mode=joint sage.joint_unc_mode=none sage.joint_unc_beta=0"
  "joint_u_3s_vs_5z|1|sage.kl_mode=global sage.explore_mode=joint sage.joint_q_weight=0 sage.joint_unc_beta=0.5 sage.joint_unc_mode=disagree"
  "matched_random_count_3s_vs_5z|1|sage.kl_mode=global sage.explore_mode=joint sage.joint_random_within_count=true sage.joint_q_weight=1.0 sage.joint_unc_mode=disagree sage.joint_unc_beta=0.5"
)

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
  log "[$name seed$seed] start gpu=$gpu t_max=$TMAX interval=$TEST_INTERVAL eval_env_seed=$EVAL_ENV_SEED overrides='$overrides'"
  (
    local ov
    read -r -a ov <<< "$overrides"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$CONFIG" \
      phase=online seed="$seed" \
      t_max="$TMAX" test_interval="$TEST_INTERVAL" num_eval_episodes="$EVAL_EPISODES" \
      eval_env_seed="$EVAL_ENV_SEED" \
      checkpoint_path="$OFFLINE_BASE" behaviour_cache_dir="$BEHAVIOUR_CACHE" \
      checkpoint_dir="$dir" log_path="$dir/online.jsonl" \
      system_name="${name}_seed${seed}" \
      "${ov[@]}" > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$rcfile"
    log "[$name seed$seed] exit rc=$rc"
  ) &
}

run_all() {
  local pids=()
  log "launching ${#ARMS[@]} arms on gpu 0/1 t_max=$TMAX eval_env_seed=$EVAL_ENV_SEED"
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r name gpu overrides <<< "$entry"
    run_arm "$name" "$SEED" "$gpu" "$overrides"
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  log "all arms finished"
}

status() {
  for entry in "${ARMS[@]}"; do
    IFS='|' read -r name gpu overrides <<< "$entry"
    local rc state steps
    rc="$(cat "$LOG_DIR/${name}_seed${SEED}.rc" 2>/dev/null || echo -)"
    if [[ -f "$ROOT/${name}/seed${SEED}/sage_globalkl_online_seed${SEED}.pt" ]]; then
      state="done"
    elif [[ "$rc" != "-" ]]; then
      state="exited rc=$rc"
    elif [[ -f "$ROOT/${name}/seed${SEED}/online.jsonl" ]]; then
      steps="$(tail -1 "$ROOT/${name}/seed${SEED}/online.jsonl" | "$PY" -c 'import sys,json; print(int(json.loads(sys.stdin.read() or "{}").get("t_env",0)))' 2>/dev/null || echo 0)"
      state="running (t_env=$steps)"
    else
      state="starting"
    fi
    printf '%-30s seed=%s gpu=%s %s\n' "$name" "$SEED" "$gpu" "$state"
  done
  echo "=== gpus ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  echo "=== processes ==="
  pgrep -af 'train.py' | cut -c1-180 || echo none
}

case "${1:-run}" in
  run) run_all ;;
  status) status ;;
  *) echo "usage: $0 [run|status]" >&2; exit 2 ;;
esac
