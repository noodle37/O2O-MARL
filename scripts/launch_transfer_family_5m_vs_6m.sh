#!/usr/bin/env bash
# Transfer family (DSKT / DPD / CRP / DAMT) on 5m_vs_6m: one seed, one shared
# offline teacher, online budget matched to OVMSE.
#
# Every arm starts from the SAME frozen offline checkpoint:
#   checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt
# and every arm runs the same online protocol (3,000,000 env steps, 32-episode
# greedy evaluation every 10,000 env steps, 5m_vs_6m / cfcql Medium, seed 1).
# The only thing that differs between the arms is the transfer mechanism, so
# the comparison isolates it.
#
# ARMS:
#   dskt    action ranking          (pairwise, individual + joint)
#   dpd     preference distribution  (KL distillation, individual + joint)
#   crp     role profile            (pairwise + contribution profile)
#   damt    adaptive margin         (margin constraint, individual + joint)
#   full_td baseline: plain online TD, nothing transferred
#
# SCHEDULING: two GPU workers, one process at a time per card.  GPU 1 takes
# the heavier arms -- DSKT is the most expensive one by a wide margin (it
# builds a counterfactual for every agent-action pair), and it runs first
# there so the longest arm starts earliest.  GPU 0 takes the three remaining
# arms, which are all cheaper per step.
#
# Usage:
#   nohup bash scripts/launch_transfer_family_5m_vs_6m.sh > logs/transfer_family/master.log 2>&1 &
#
# Options:
#   ROOT=... LOGS=... SEED=1 ON_T_MAX=3000000 TEST_INTERVAL=10000
#   EVAL_EPISODES=32 OFFLINE_CKPT=...
#   GPU0_ARMS="crp damt full_td" GPU1_ARMS="dskt dpd"
#   SMOKE=1      tiny budgets (online 20k, 8-episode eval)
#   PLAN_ONLY=1  print the plan and exit
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

PY=/home/jxy/miniconda3/envs/marlr/bin/python
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M)}"
ROOT="${ROOT:-checkpoints/transfer_family_5m_vs_6m_${RUN_TAG}}"
LOGS="${LOGS:-logs/transfer_family_5m_vs_6m_${RUN_TAG}}"
STATUS="$ROOT/job_status.jsonl"
SEED="${SEED:-1}"
OFFLINE_CKPT="${OFFLINE_CKPT:-checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt}"
GPU0_ARMS="${GPU0_ARMS:-crp damt full_td}"
GPU1_ARMS="${GPU1_ARMS:-dskt dpd}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  ON_T_MAX=20000
  TEST_INTERVAL=10000
  EVAL_EPISODES=8
else
  ON_T_MAX="${ON_T_MAX:-3000000}"
  TEST_INTERVAL="${TEST_INTERVAL:-10000}"
  EVAL_EPISODES="${EVAL_EPISODES:-32}"
fi

mkdir -p "$ROOT" "$LOGS"

if [[ ! -f "$OFFLINE_CKPT" ]]; then
  echo "missing the shared offline teacher: $OFFLINE_CKPT" >&2
  exit 1
fi

echo "=== transfer family on 5m_vs_6m ==="
echo "  teacher   : $OFFLINE_CKPT"
echo "  online    : $ON_T_MAX env steps, eval every $TEST_INTERVAL ($EVAL_EPISODES episodes)"
echo "  seed      : $SEED"
echo "  GPU 0     : $GPU0_ARMS"
echo "  GPU 1     : $GPU1_ARMS"
echo "  root      : $ROOT"
echo "  logs      : $LOGS"

if [[ "${PLAN_ONLY:-0}" == "1" ]]; then
  exit 0
fi

run_arm() {
  local gpu="$1" arm="$2"
  local cfg="configs/${arm}_5m_vs_6m.yaml"
  if [[ ! -f "$cfg" ]]; then
    echo "missing config for arm $arm: $cfg" >&2
    return 1
  fi
  local dir="$ROOT/$arm/seed${SEED}"
  local log="$LOGS/${arm}.log"
  mkdir -p "$dir"
  echo "[$(date +%H:%M:%S)] GPU $gpu start $arm -> $log"
  printf '{"arm": "%s", "gpu": %s, "status": "start", "ts": "%s"}\n' \
    "$arm" "$gpu" "$(date -Is)" >> "$STATUS"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$cfg" phase=online \
    seed="$SEED" \
    checkpoint_path="$OFFLINE_CKPT" \
    checkpoint_dir="$dir" \
    log_path="$dir/online.jsonl" \
    online.t_max="$ON_T_MAX" \
    online.test_interval="$TEST_INTERVAL" \
    num_eval_episodes="$EVAL_EPISODES" \
    > "$log" 2>&1
  local rc=$?
  printf '{"arm": "%s", "gpu": %s, "status": "%s", "rc": %s, "ts": "%s"}\n' \
    "$arm" "$gpu" "$([[ $rc -eq 0 ]] && echo done || echo failed)" "$rc" "$(date -Is)" >> "$STATUS"
  echo "[$(date +%H:%M:%S)] GPU $gpu end   $arm rc=$rc"
  return $rc
}

worker() {
  local gpu="$1"; shift
  local arms="$*"
  for arm in $arms; do
    run_arm "$gpu" "$arm" || echo "arm $arm failed on GPU $gpu" >&2
  done
}

worker 0 $GPU0_ARMS &
W0=$!
worker 1 $GPU1_ARMS &
W1=$!

wait $W0
wait $W1

echo "=== all arms finished ==="
cat "$STATUS"
