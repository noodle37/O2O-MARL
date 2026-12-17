#!/usr/bin/env bash
# Posterior-value joint exploration online fine-tuning on GPU 1.
# Runs 3s_vs_5z and 5m_vs_6m in parallel, 3,000,000 env steps each, seed 1.
#
# Usage:
#   nohup setsid bash scripts/launch_posterior_gpu1.sh run \
#     > logs/posterior_gpu1/master.log 2>&1 < /dev/null &
#   bash scripts/launch_posterior_gpu1.sh status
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
export CUDA_VISIBLE_DEVICES="${GPU:-1}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
LOG_DIR="${LOG_DIR:-logs/posterior_gpu1}"
TMAX="${TMAX:-3000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-32}"
SEED="${SEED:-1}"
GPU="${GPU:-1}"

mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

run_map() {
  local name="$1" config="$2" dir="$3" system_name="$4"
  local out="$LOG_DIR/${name}_seed${SEED}.out"
  local rcfile="$LOG_DIR/${name}_seed${SEED}.rc"
  local final="$dir/sage_posterior_online_seed${SEED}.pt"
  if [[ -f "$final" ]]; then
    log "[$name seed$SEED] skip: $final already exists"
    return 0
  fi
  mkdir -p "$dir"
  log "[$name seed$SEED] start gpu=$GPU t_max=$TMAX interval=$TEST_INTERVAL config=$config"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$config" \
    phase=online seed="$SEED" \
    t_max="$TMAX" test_interval="$TEST_INTERVAL" num_eval_episodes="$EVAL_EPISODES" \
    checkpoint_dir="$dir" log_path="$dir/online.jsonl" \
    system_name="${system_name}_seed${SEED}" > "$out" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$rcfile"
  log "[$name seed$SEED] exit rc=$rc"
  return "$rc"
}

run_all() {
  log "launching 3s_vs_5z and 5m_vs_6m in parallel on gpu $GPU t_max=$TMAX interval=$TEST_INTERVAL seed=$SEED"
  run_map "posterior_3s_vs_5z" configs/posterior_joint_3s_vs_5z.yaml \
    "checkpoints/posterior_joint_3s_vs_5z/seed${SEED}" "posterior_3s_vs_5z" &
  local pid_3s=$!
  run_map "posterior_5m_vs_6m" configs/posterior_joint_5m_vs_6m.yaml \
    "checkpoints/posterior_joint_5m_vs_6m/seed${SEED}" "posterior_5m_vs_6m" &
  local pid_5m=$!
  wait "$pid_3s"
  local rc_3s=$?
  wait "$pid_5m"
  local rc_5m=$?
  log "both maps finished rc_3s=$rc_3s rc_5m=$rc_5m"
}

status() {
  for entry in "posterior_3s_vs_5z|checkpoints/posterior_joint_3s_vs_5z" "posterior_5m_vs_6m|checkpoints/posterior_joint_5m_vs_6m"; do
    IFS='|' read -r name root <<< "$entry"
    local rc state steps logf final
    rc="$(cat "$LOG_DIR/${name}_seed${SEED}.rc" 2>/dev/null || echo -)"
    logf="$root/seed${SEED}/online.jsonl"
    final="$root/seed${SEED}/sage_posterior_online_seed${SEED}.pt"
    if [[ -f "$final" ]]; then
      state="done"
    elif [[ "$rc" != "-" ]]; then
      state="exited rc=$rc"
    elif [[ -f "$logf" ]]; then
      steps="$(tail -1 "$logf" | "$PY" -c 'import sys,json; r=json.loads(sys.stdin.read() or "{}"); print(int(r.get("t_env",0)))' 2>/dev/null || echo 0)"
      state="running (t_env=$steps)"
    else
      state="pending"
    fi
    printf '%-22s seed=%s gpu=%s %s\n' "$name" "$SEED" "$GPU" "$state"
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
