#!/usr/bin/env bash
# Finishes Experiment 3 with two concurrent runs per graphics card.
#
# Why this script exists: in scripts/launch_exp_pipeline.sh the stage 4 and
# stage 5 loops picked the card with "gpu_turn % 2" but never advanced
# "gpu_turn", so every training run was pinned to GPU 0 and the second card
# stayed idle for the whole run.  This script takes over the remaining arms,
# runs two of them at a time on each card, skips the arms whose learning curve
# is already complete and the arms that are still in flight, then runs the
# preference-protection increment and both analyses.
#
# The protocol is unchanged: same offline teacher, same online budget, same
# replay volume, same update rule, same evaluation grid.  Only the number of
# runs in flight changes.
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=${SC2PATH:-/home/jxy/StarCraftII}
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PY=/home/jxy/miniconda3/envs/marlr/bin/python
ROOT=logs/exp_pipeline
STATUS=$ROOT/status.jsonl
MAIN_ROOT=logs/exp3_replay_arms/main
PROT_ROOT=logs/exp3_replay_arms/protection
WEIGHTS=logs/exp3_replay_arms/weights

ONLINE_TMAX=${ONLINE_TMAX:-3000000}
SEEDS=${SEEDS:-"1 2 3"}
EVAL_EVERY=10000
EVAL_EPISODES=32
PER_GPU=${PER_GPU:-2}         # concurrent training runs on one card
DONE_EVALS=${DONE_EVALS:-295}  # evaluation points of a finished curve
RUN_RETRIES=${RUN_RETRIES:-1}

log() { echo "[$(date '+%F %T')] $*"; }
status() {
  printf '{"ts":"%s","stage":"%s","state":"%s","detail":"%s"}\n' \
    "$(date -Iseconds)" "$1" "$2" "${3:-}" >> "$STATUS"
}

RATIO=$("$PY" - <<PY
import json, os
value = None
path = "logs/exp3_replay_arms/probe/summary.json"
if os.path.isfile(path):
    try:
        value = json.load(open(path)).get("recommended_mixing_ratio")
    except Exception:
        value = None
print(value if value is not None else 0.5)
PY
)
log "remaining Experiment 3 runs: mixing ratio $RATIO, $PER_GPU runs per card"

# --------------------------------------------------------------------------- #
# Helpers.
# --------------------------------------------------------------------------- #
eval_count() {  # eval_count <jsonl>
  [[ -f "$1" ]] || { echo 0; return; }
  "$PY" - "$1" <<'PY'
import json, sys
n = 0
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if "evaluation/win_rate" in row:
            n += 1
print(n)
PY
}

is_complete() { [[ "$(eval_count "$1")" -ge "$DONE_EVALS" ]]; }

run_arm() {  # run_arm <gpu> <arm> <seed> <mixing> <mode> <out_root> [extra args...]
  local gpu=$1; shift
  local arm=$1; shift
  local seed=$1; shift
  local mixing=$1; shift
  local mode=$1; shift
  local out_root=$1; shift

  local out_dir=$out_root/$arm/seed${seed}
  local jsonl=$out_dir/online.jsonl
  local ckpt_dir=checkpoints/exp3_replay_arms/$arm/seed${seed}
  local stagelog=$ROOT/stage4_${arm}_s${seed}.log
  [[ $out_root == "$PROT_ROOT" ]] && stagelog=$ROOT/stage5_${arm}_s${seed}.log
  mkdir -p "$out_dir" "$(dirname "$stagelog")"

  local attempt=1
  local max_attempts=$(( RUN_RETRIES + 1 ))
  while true; do
    if CUDA_VISIBLE_DEVICES=$gpu "$PY" train.py \
        --config configs/exp3_replay_5m_vs_6m.yaml phase=online \
        "seed=$seed" \
        "checkpoint_dir=$ckpt_dir" \
        "log_path=$jsonl" \
        "online.t_max=$ONLINE_TMAX" \
        "test_interval=$EVAL_EVERY" \
        "num_eval_episodes=$EVAL_EPISODES" \
        "system.mixing_ratio=$mixing" \
        "replay_selection.mode=$mode" \
        "$@" >> "$stagelog" 2>&1; then
      return 0
    fi
    if [[ $attempt -ge $max_attempts ]]; then
      log "FAILED after $attempt attempt(s): $arm seed$seed"
      return 1
    fi
    attempt=$(( attempt + 1 ))
    log "attempt $(( attempt - 1 )) failed for $arm seed$seed; archiving and retrying"
    [[ -f "$jsonl" ]] && mv -f "$jsonl" "${jsonl%.jsonl}.failed_attempt$(( attempt - 1 )).jsonl"
    [[ -d "$ckpt_dir" ]] && mv -f "$ckpt_dir" "${ckpt_dir}.failed_attempt$(( attempt - 1 ))"
    sleep 60
  done
}

# --------------------------------------------------------------------------- #
# Slot bookkeeping.  A slot is a card that still runs a job; a job holds its
# slot until its process is gone.  The runs the previous pipeline left in
# flight keep the slot they already occupy.
# --------------------------------------------------------------------------- #
declare -a RUN_PIDS=()
declare -a RUN_GPUS=()
declare -a RUN_IDS=()
declare -a INFLIGHT_IDS=()
declare -a INFLIGHT_GPUS=()
declare -A INFLIGHT_ARMS=()
FAILED=0
MARK_DIR=$(mktemp -d /tmp/exp3_slots.XXXXXX)

unfinished_on_gpu() {  # unfinished_on_gpu <gpu>
  local gpu=$1 n=0 i
  for i in "${!RUN_IDS[@]}"; do
    if [[ "${RUN_GPUS[$i]}" == "$gpu" && -f "$MARK_DIR/${RUN_IDS[$i]}" ]]; then
      n=$(( n + 1 ))
    fi
  done
  for i in "${!INFLIGHT_IDS[@]}"; do
    if [[ "${INFLIGHT_GPUS[$i]}" == "$gpu" && -f "$MARK_DIR/${INFLIGHT_IDS[$i]}" ]]; then
      n=$(( n + 1 ))
    fi
  done
  echo "$n"
}

free_gpu() {
  local gpu
  for gpu in 0 1; do
    if [[ "$(unfinished_on_gpu "$gpu")" -lt $PER_GPU ]]; then
      echo "$gpu"
      return 0
    fi
  done
  return 1
}

for pid in $(pgrep -f "python train.py --config configs/exp3_replay_5m_vs_6m.yaml" || true); do
  args=$(ps -o args= -p "$pid" 2>/dev/null) || continue
  [[ "$args" == *"exp3_replay_arms/"* ]] || continue
  pair=$(printf '%s' "$args" | sed -n 's|.*exp3_replay_arms/\([^/]*\)/\(seed[0-9]*\).*|\1 \2|p')
  [[ -z "$pair" ]] && continue
  arm=${pair% *}
  seed=${pair#* }
  gpu=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p')
  [[ -z "$gpu" ]] && gpu=0
  id="inflight-${arm}-${seed}"
  touch "$MARK_DIR/$id"
  INFLIGHT_ARMS["$arm:${seed#seed}"]=1
  INFLIGHT_IDS+=("$id")
  INFLIGHT_GPUS+=("$gpu")
  log "still in flight on GPU $gpu: $arm $seed (pid $pid)"
  ( while kill -0 "$pid" 2>/dev/null; do sleep 20; done; rm -f "$MARK_DIR/$id" ) &
done

drop_pid() {  # drop_pid <pid>
  local target=$1 i
  local keep_p=() keep_g=() keep_i=()
  for i in "${!RUN_PIDS[@]}"; do
    if [[ "${RUN_PIDS[$i]}" != "$target" ]]; then
      keep_p+=("${RUN_PIDS[$i]}")
      keep_g+=("${RUN_GPUS[$i]}")
      keep_i+=("${RUN_IDS[$i]}")
    fi
  done
  RUN_PIDS=("${keep_p[@]}")
  RUN_GPUS=("${keep_g[@]}")
  RUN_IDS=("${keep_i[@]}")
}

start_arm() {  # start_arm <arm> <seed> <mixing> <mode> <out_root> [extra args...]
  local arm=$1 seed=$2 mixing=$3 mode=$4 out_root=$5
  shift 5
  local jsonl=$out_root/$arm/seed${seed}/online.jsonl
  if [[ -n "${INFLIGHT_ARMS["$arm:$seed"]:-}" ]]; then
    log "skip $arm seed$seed: the run is already in flight"
    return 0
  fi
  if is_complete "$jsonl"; then
    log "skip $arm seed$seed: the curve is already complete ($(eval_count "$jsonl") evaluations)"
    return 0
  fi
  local gpu done_pid
  while :; do
    if gpu=$(free_gpu); then
      break
    fi
    if [[ ${#RUN_PIDS[@]} -gt 0 ]]; then
      wait -n -p done_pid "${RUN_PIDS[@]}" || true
      [[ -n "${done_pid:-}" ]] && drop_pid "$done_pid"
    else
      sleep 30
    fi
  done
  local id="$arm-$seed-$(date +%s%N)"
  touch "$MARK_DIR/$id"
  log "start $arm seed$seed on GPU $gpu (mixing $mixing)"
  (
    run_arm "$gpu" "$arm" "$seed" "$mixing" "$mode" "$out_root" "$@"
    rc=$?
    echo "$rc" > "$MARK_DIR/$id.rc"
    rm -f "$MARK_DIR/$id"
  ) &
  RUN_PIDS+=($!)
  RUN_GPUS+=("$gpu")
  RUN_IDS+=("$id")
}

drain_all() {
  local rc=0 pid
  for pid in "${RUN_PIDS[@]}"; do
    wait "$pid" || rc=1
  done
  for id in "${RUN_IDS[@]}"; do
    if [[ -f "$MARK_DIR/$id.rc" ]] && [[ "$(cat "$MARK_DIR/$id.rc")" != "0" ]]; then
      rc=1
    fi
  done
  RUN_PIDS=()
  RUN_GPUS=()
  RUN_IDS=()
  rm -f "$MARK_DIR"/*
  return $rc
}

# --------------------------------------------------------------------------- #
# Stage 4: the main grid.
# --------------------------------------------------------------------------- #
status 4 start "main grid (remainder), two runs per card, mixing ratio $RATIO"
for seed in $SEEDS; do
  for arm in uniform per_action history_window pattern no_offline; do
    case $arm in
      uniform)        MODE=uniform; EXTRA=() ;;
      per_action)     MODE=per_action; EXTRA=("replay_selection.weights_path=$WEIGHTS/per_action.npz") ;;
      history_window) MODE=history_window; EXTRA=("replay_selection.weights_path=$WEIGHTS/history_window.npz") ;;
      pattern)        MODE=pattern; EXTRA=() ;;
      no_offline)     MODE=uniform; EXTRA=() ;;
    esac
    MIX=$RATIO
    [[ "$arm" == "no_offline" ]] && MIX=0.0
    start_arm "$arm" "$seed" "$MIX" "$MODE" "$MAIN_ROOT" "${EXTRA[@]+"${EXTRA[@]}"}"
  done
done
drain_all || FAILED=1
if [[ $FAILED -eq 0 ]]; then
  "$PY" scripts/analyze_exp3_replay_arms.py --mode arms \
    --root "$MAIN_ROOT" --out logs/exp3_replay_arms > "$ROOT/stage4_analysis.log" 2>&1
  status 4 done "main grid analysed"
else
  status 4 failed "a main-grid run failed"
fi
log "stage 4 finished"

# --------------------------------------------------------------------------- #
# Stage 5: the preference-protection increment.
# --------------------------------------------------------------------------- #
status 5 start "protection increment, two runs per card, mixing ratio $RATIO"
for seed in $SEEDS; do
  for arm in pattern_protected uniform_protected; do
    case $arm in
      pattern_protected)  MODE=pattern; EXTRA=("replay_selection.pattern_path=$WEIGHTS/pattern.npz" \
        "replay_selection.pattern_ids_path=$WEIGHTS/pattern_ids.npz") ;;
      uniform_protected)  MODE=uniform; EXTRA=() ;;
    esac
    start_arm "$arm" "$seed" "$RATIO" "$MODE" "$PROT_ROOT" \
      "system.preference_protection_weight=1.0" "${EXTRA[@]+"${EXTRA[@]}"}"
  done
done
drain_all || FAILED=1
if [[ $FAILED -eq 0 ]]; then
  "$PY" scripts/analyze_exp3_replay_arms.py --mode protection \
    --root "$PROT_ROOT" --base-root "$MAIN_ROOT" --out "$PROT_ROOT" \
    > "$ROOT/stage5_protection_analysis.log" 2>&1
  status 5 done "protection increment analysed"
else
  status 5 failed "a protection run failed"
fi
log "stage 5 finished"

status end done "experiment 3 finished"
log "experiment 3 finished"
