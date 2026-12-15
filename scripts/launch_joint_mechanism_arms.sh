#!/usr/bin/env bash
# Mechanism arms for the attribution of the joint Boltzmann exploration.
#
# Map 3s_vs_5z, budget 1,000,000 steps, seeds 1 and 2, evaluation every 20,000
# steps with 32 episodes.  The offline base, the global KL protection, the
# eps schedule and the evaluation protocol are the ones of
# configs/sage_val_global_joint_3s_vs_5z.yaml, so every arm is comparable
# with the two existing arms:
#
#   checkpoints/joint_3s_vs_5z/seed{1,2}      joint Boltzmann, Q_tot + 0.5 U
#   checkpoints/exp3_base_3s_vs_5z/seed{1,2}  per-agent eps/N over all legal actions
#
# The arms differ from each other in one element only:
#
#   uniform_3s_vs_5z        per-agent eps/N over all legal actions
#   indep_top2_3s_vs_5z     per-agent eps/N, the draw restricted to the agent's
#                           own top-2 legal actions
#   joint_noguide_3s_vs_5z  joint candidate set (top-2 product), the draw is
#                           uniform over the candidate set
#   joint_q_3s_vs_5z        joint candidate set, score = zscore(Q_tot)
#   joint_u_3s_vs_5z        joint candidate set, score = zscore(disagreement)
#
# Usage:
#   nohup bash scripts/launch_joint_mechanism_arms.sh > logs/joint_mechanism_arms/master.log 2>&1 &
#   bash scripts/launch_joint_mechanism_arms.sh status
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
LOG_DIR="${LOG_DIR:-logs/joint_mechanism_arms}"
GPUS="${GPUS:-0 1 2 3 5 6 7}"
MAXJOBS="${MAXJOBS:-6}"
CONFIG="${CONFIG:-configs/sage_val_global_joint_3s_vs_5z.yaml}"
TMAX="${TMAX:-1000000}"
TEST_INTERVAL="${TEST_INTERVAL:-20000}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# arm | seed | overrides
ARMS=(
  "uniform_3s_vs_5z|1|sage.explore_mode=uniform"
  "uniform_3s_vs_5z|2|sage.explore_mode=uniform"
  "indep_top2_3s_vs_5z|1|sage.explore_mode=uniform sage.explore_top_k=2"
  "indep_top2_3s_vs_5z|2|sage.explore_mode=uniform sage.explore_top_k=2"
  "joint_noguide_3s_vs_5z|1|sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none"
  "joint_noguide_3s_vs_5z|2|sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none"
  "joint_q_3s_vs_5z|1|sage.joint_unc_beta=0"
  "joint_q_3s_vs_5z|2|sage.joint_unc_beta=0"
  "joint_u_3s_vs_5z|1|sage.joint_q_weight=0 sage.joint_unc_beta=1.0"
  "joint_u_3s_vs_5z|2|sage.joint_q_weight=0 sage.joint_unc_beta=1.0"
)

GPU_INDEX=0

run_arm() {
  local spec="$1" outdir="$2" root="$3"
  local name seed overrides
  IFS='|' read -r name seed overrides <<< "$spec"
  local dir="$root/${name}/seed${seed}"
  local out="$outdir/${name}_seed${seed}.out"
  local final="$dir/sage_globalkl_online_seed${seed}.pt"
  if [[ -f "$final" ]]; then
    log "[$name seed$seed] skip: $final already exists"
    return 0
  fi
  mkdir -p "$dir"
  GPU_INDEX=$((GPU_INDEX + 1))
  local gpu_list=($GPUS)
  local gpu="${gpu_list[$((GPU_INDEX % ${#gpu_list[@]}))]}"
  log "[$name seed$seed] start gpu=$gpu overrides='$overrides'"
  (
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$CONFIG" \
      seed="$seed" \
      t_max="$TMAX" test_interval="$TEST_INTERVAL" num_eval_episodes=32 \
      checkpoint_dir="$dir" \
      log_path="$dir/online.jsonl" \
      system_name="${name}_seed${seed}" \
      $overrides > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$outdir/${name}_seed${seed}.rc"
    log "[$name seed$seed] exit rc=$rc"
  ) &
}

status() {
  for spec in "${ARMS[@]}"; do
    IFS='|' read -r name seed overrides <<< "$spec"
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
    printf '%-26s seed=%s %-26s %s\n' "$name" "$seed" "$state" "$overrides"
  done
}

case "${1:-run}" in
  status) status ;;
  run)
    log "launching ${#ARMS[@]} arms, maxjobs=$MAXJOBS gpus=$GPUS"
    running=0
    for spec in "${ARMS[@]}"; do
      run_arm "$spec" "$LOG_DIR" checkpoints
      running=$((running + 1))
      if [[ $running -ge $MAXJOBS ]]; then
        wait -n
        running=$((running - 1))
      fi
    done
    wait
    log "all arms finished"
    ;;
  *) echo "usage: $0 [run|status]" >&2; exit 2 ;;
esac
