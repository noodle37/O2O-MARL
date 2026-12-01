#!/usr/bin/env bash
# Full pipeline for the offline-retention experiments (Exp 1, Exp 2, Exp 3).
#
# Everything runs unattended: the script trains the teammate, measures the two
# branch-game experiments, then runs the replay-selection grid and the
# preference-protection increment, and finally writes the analyses.
#
# The two GPUs are used as two workers.  Stages that need both GPUs split the
# runs between them; stages with a single run use one GPU and leave the other
# free for the next stage.
#
# Launch it with nohup:
#   nohup bash scripts/launch_exp_pipeline.sh > logs/exp_pipeline/master.log 2>&1 &
#
# Options:
#   SMOKE=1        tiny budgets everywhere (use this to test the plumbing)
#   STAGES="0 1 2 3 4 5"   run only these stages
#   SKIP_TEAMMATE=1 reuse an existing teammate checkpoint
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
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

PY=/home/jxy/miniconda3/envs/marlr/bin/python
ROOT=logs/exp_pipeline
STATUS=$ROOT/status.jsonl
mkdir -p "$ROOT" logs checkpoints

TEACHER=checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt
TEAM_DIR=checkpoints/exp_teammate_5m_vs_6m/seed1
TEAM_CKPT=$TEAM_DIR/ovmse_paper_online_ovmse_seed1.pt
WEIGHTS=logs/exp3_replay_arms/weights
PROBE_ROOT=logs/exp3_replay_arms/probe
MAIN_ROOT=logs/exp3_replay_arms/main
PROT_ROOT=logs/exp3_replay_arms/protection

STAGES=${STAGES:-"0 1 2 3 4 5"}
ONLINE_TMAX=${ONLINE_TMAX:-3000000}
TEAM_TMAX=${TEAM_TMAX:-3000000}
PROBE_TMAX=${PROBE_TMAX:-300000}
PROBE_RATIOS=${PROBE_RATIOS:-"0.5 0.9"}
SEEDS=${SEEDS:-"1 2 3"}
EVAL_EVERY=10000
EVAL_EPISODES=32

if [[ "${SMOKE:-0}" == "1" ]]; then
  TEAM_TMAX=20000
  ONLINE_TMAX=20000
  PROBE_TMAX=10000
  EVAL_EVERY=5000
  EVAL_EPISODES=8
  SEEDS="1 2"
  EXP_STATES=2
  EXP_REPS=2
  EXP_WORKERS=2
else
  EXP_STATES=96
  EXP_REPS=8
  EXP_WORKERS=8
fi

log() { echo "[$(date '+%F %T')] $*"; }

status() {  # status <stage> <state> <detail>
  printf '{"ts":"%s","stage":"%s","state":"%s","detail":"%s"}\n' \
    "$(date -Iseconds)" "$1" "$2" "${3:-}" >> "$STATUS"
}

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

gpu_run() {  # gpu_run <gpu> <logfile> <command...>
  local gpu=$1; shift
  local logfile=$1; shift
  mkdir -p "$(dirname "$logfile")"
  CUDA_VISIBLE_DEVICES=$gpu "$@" > "$logfile" 2>&1
}

# A training run that dies must not leave a half-written curve in place: the
# analysis pairs curves by evaluation index, so a restarted run that appends to
# the same jsonl would be mispaired.  On failure the partial jsonl and the
# partial checkpoint directory are moved aside and the run starts from scratch.
run_train() {  # run_train <gpu> <stagelog> <jsonl> <ckptdir> <command...>
  local gpu=$1; shift
  local stagelog=$1; shift
  local jsonl=$1; shift
  local ckptdir=$1; shift
  local attempt=1
  local max_attempts=$(( ${RUN_RETRIES:-1} + 1 ))
  mkdir -p "$(dirname "$stagelog")" "$(dirname "$jsonl")"
  while true; do
    if CUDA_VISIBLE_DEVICES=$gpu "$@" >> "$stagelog" 2>&1; then
      return 0
    fi
    if [[ $attempt -ge $max_attempts ]]; then
      log "FAILED after $attempt attempt(s): $stagelog"
      return 1
    fi
    attempt=$(( attempt + 1 ))
    log "attempt $(( attempt - 1 )) failed for $(basename "$stagelog"); archiving and retrying"
    [[ -f "$jsonl" ]] && mv -f "$jsonl" "${jsonl%.jsonl}.failed_attempt$(( attempt - 1 )).jsonl"
    [[ -d "$ckptdir" ]] && mv -f "$ckptdir" "${ckptdir}.failed_attempt$(( attempt - 1 ))"
    sleep 60
  done
}

# Wait for every background job of the current stage and report failures.
drain() {
  local failed=0
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then failed=$((failed + 1)); fi
  done
  PIDS=()
gpu_turn=0
  return $failed
}

PIDS=()
gpu_turn=0

# --------------------------------------------------------------------------- #
# Stage 0: the teammate.  A plain online fine-tune of the same offline
# teacher, with periodic checkpoints so the teammate strength can be used as
# an ordered factor.
# --------------------------------------------------------------------------- #
if has_stage 0; then
  if [[ "${SKIP_TEAMMATE:-0}" == "1" && -f "$TEAM_CKPT" ]]; then
    log "stage 0: teammate already present, skipping"
    status 0 done "$TEAM_CKPT"
  else
    log "stage 0: training the teammate (${TEAM_TMAX} env steps)"
    status 0 start "teammate training"
    run_train 0 "$ROOT/stage0_teammate.log" "$TEAM_DIR/online.jsonl" "$TEAM_DIR" \
      "$PY" train.py --config configs/5m_vs_6m.yaml phase=online \
        seed=1 \
        "checkpoint_path=$TEACHER" \
        "checkpoint_dir=$TEAM_DIR" \
        "log_path=$TEAM_DIR/online.jsonl" \
        "online.t_max=$TEAM_TMAX" \
        "test_interval=$EVAL_EVERY" \
        "num_eval_episodes=$EVAL_EPISODES" \
        ovm_diag.ckpt_every=250000
    rc=$?
    if [[ $rc -eq 0 && -f "$TEAM_CKPT" ]]; then
      status 0 done "$TEAM_CKPT"
      log "stage 0: teammate ready"
    else
      status 0 failed "rc=$rc"
      log "stage 0: FAILED (rc=$rc), see $ROOT/stage0_teammate.log"
    fi
  fi
fi

# --------------------------------------------------------------------------- #
# Stage 1: the two branch-game experiments, one per GPU.
# --------------------------------------------------------------------------- #
if has_stage 1; then
  if [[ ! -f "$TEAM_CKPT" ]]; then
    log "stage 1: teammate checkpoint missing ($TEAM_CKPT), skipping"
    status 1 skipped "teammate missing"
  else
    log "stage 1: Exp 1 (GPU 0) and Exp 2 (GPU 1)"
    status 1 start "exp1 + exp2"
    mkdir -p logs/exp1_teammate_action_swap logs/exp2_critic_release
    gpu_run 0 "$ROOT/stage1_exp1.log" \
      "$PY" scripts/run_exp1_teammate_action_swap.py \
        --config configs/5m_vs_6m.yaml \
        --offline-ckpt "$TEACHER" \
        --online-ckpt "$TEAM_CKPT" \
        --n-states $EXP_STATES --reps $EXP_REPS --workers $EXP_WORKERS --device cuda \
        --out logs/exp1_teammate_action_swap/raw.jsonl &
    PIDS+=($!)
    gpu_run 1 "$ROOT/stage1_exp2.log" \
      "$PY" scripts/run_exp2_critic_release.py \
        --config configs/5m_vs_6m.yaml \
        --offline-ckpt "$TEACHER" \
        --online-ckpt "$TEAM_CKPT" \
        --n-states $EXP_STATES --reps $EXP_REPS --workers $EXP_WORKERS --device cuda \
        --out logs/exp2_critic_release/raw.jsonl &
    PIDS+=($!)
    # The replay-selection artefacts do not depend on the teammate, so they are
    # computed while the two branch measurements run.
    gpu_run 0 "$ROOT/stage1_weights.log" \
      "$PY" scripts/compute_replay_weights.py \
        --config configs/5m_vs_6m.yaml \
        --offline-ckpt "$TEACHER" \
        --out-dir "$WEIGHTS" --window 10 --patterns 8 --device cuda &
    PIDS+=($!)
    if drain; then
      "$PY" scripts/analyze_exp1_teammate_action_swap.py \
        --raw logs/exp1_teammate_action_swap/raw.jsonl \
        --out logs/exp1_teammate_action_swap > "$ROOT/stage1_exp1_analysis.log" 2>&1
      "$PY" scripts/analyze_exp2_critic_release.py \
        --raw logs/exp2_critic_release/raw.jsonl \
        --out logs/exp2_critic_release > "$ROOT/stage2_exp2_analysis.log" 2>&1
      status 1 done "exp1 + exp2 measured and analysed"
    else
      status 1 failed "one of the measurement runs failed"
    fi
    log "stage 1: done"
  fi
fi

# --------------------------------------------------------------------------- #
# Stage 2: the replay-selection artefacts (weights and patterns).
# --------------------------------------------------------------------------- #
if has_stage 2; then
  if [[ -f "$WEIGHTS/pattern.npz" && -f "$WEIGHTS/per_action.npz" ]]; then
    log "stage 2: replay weights already computed, skipping"
    status 2 done "$WEIGHTS (already present)"
  else
  log "stage 2: computing the replay-selection weights and the patterns"
  status 2 start "replay weights"
  if gpu_run 0 "$ROOT/stage2_weights.log" \
      "$PY" scripts/compute_replay_weights.py \
        --config configs/5m_vs_6m.yaml \
        --offline-ckpt "$TEACHER" \
        --out-dir "$WEIGHTS" --window 10 --patterns 8 --device cuda; then
    status 2 done "$WEIGHTS"
  else
    status 2 failed "weights failed"
    log "stage 2: FAILED, see $ROOT/stage2_weights.log"
  fi
  fi
fi

# --------------------------------------------------------------------------- #
# Stage 3: the leverage check.  Same per-action score, top versus bottom
# decile, at one mixing ratio.  If the two deciles separate, the replay
# selection has an effect and the main grid can use that ratio.
# --------------------------------------------------------------------------- #
if has_stage 3; then
  if [[ ! -f "$WEIGHTS/per_action_top10.npz" ]]; then
    log "stage 3: weights missing, skipping the leverage check"
    status 3 skipped "weights missing"
  else
    log "stage 3: leverage check at mixing ratios $PROBE_RATIOS"
    status 3 start "leverage probe at $PROBE_RATIOS"
    PIDS=()
gpu_turn=0
    for PROBE_RATIO in $PROBE_RATIOS; do
      for seed in $SEEDS; do
        for arm in uniform top bottom; do
          case $arm in
            uniform) MODE=uniform; W= ;;
            top)     MODE=per_action; W="replay_selection.weights_path=$WEIGHTS/per_action_top10.npz" ;;
            bottom)  MODE=per_action; W="replay_selection.weights_path=$WEIGHTS/per_action_bottom10.npz" ;;
          esac
          OUT_DIR=$PROBE_ROOT/mix${PROBE_RATIO}_${arm}/seed${seed}
          mkdir -p "$OUT_DIR"
          gpu=$(( gpu_turn % 2 )); gpu_turn=$(( gpu_turn + 1 ))
          extra=()
          [[ -n "$W" ]] && extra=("$W")
          run_train "$gpu" "$ROOT/stage3_probe_${arm}_m${PROBE_RATIO}_s${seed}.log" \
            "$OUT_DIR/online.jsonl" \
            "checkpoints/exp3_probe/mix${PROBE_RATIO}_${arm}/seed${seed}" \
            "$PY" train.py --config configs/exp3_replay_5m_vs_6m.yaml phase=online \
              "seed=$seed" \
              "checkpoint_dir=checkpoints/exp3_probe/mix${PROBE_RATIO}_${arm}/seed${seed}" \
              "log_path=$OUT_DIR/online.jsonl" \
              "online.t_max=$PROBE_TMAX" \
              "test_interval=$EVAL_EVERY" \
              "num_eval_episodes=$EVAL_EPISODES" \
              "system.mixing_ratio=$PROBE_RATIO" \
              "replay_selection.mode=$MODE" \
              ${extra[@]+"${extra[@]}"} &
          PIDS+=($!)
          # keep at most two jobs in flight
          while [[ $(jobs -rp | wc -l) -ge 2 ]]; do sleep 5; done
        done
      done
    done
    if drain; then
      "$PY" scripts/analyze_exp3_replay_arms.py --mode probe \
        --root "$PROBE_ROOT" --out "$PROBE_ROOT" \
        --probe-mixing-ratios $PROBE_RATIOS > "$ROOT/stage3_probe_analysis.log" 2>&1
      status 3 done "leverage probe analysed"
    else
      status 3 failed "probe run failed"
    fi
    log "stage 3: done"
  fi
fi

# --------------------------------------------------------------------------- #
# Stage 4: the main grid.  uniform / per_action / history_window / pattern /
# no_offline, three seeds each.
# --------------------------------------------------------------------------- #
if has_stage 4; then
  RATIO=$("$PY" - <<PY
import json, os
path = "$PROBE_ROOT/summary.json"
value = None
if os.path.isfile(path):
    try:
        value = json.load(open(path)).get("recommended_mixing_ratio")
    except Exception:
        value = None
fallback = "$PROBE_RATIOS".split()[0]
print(value if value is not None else fallback)
PY
)
  log "stage 4: main grid at mixing ratio $RATIO"
  status 4 start "main grid ratio=$RATIO"
  PIDS=()
gpu_turn=0
  for seed in $SEEDS; do
    for arm in uniform per_action history_window pattern no_offline; do
      case $arm in
        uniform)        MODE=uniform; W= ;;
        per_action)     MODE=per_action; W="replay_selection.weights_path=$WEIGHTS/per_action.npz" ;;
        history_window) MODE=history_window; W="replay_selection.weights_path=$WEIGHTS/history_window.npz" ;;
        pattern)        MODE=pattern; W="" ;;
        no_offline)     MODE=uniform; W= ;;
      esac
      MIX=$RATIO
      [[ "$arm" == "no_offline" ]] && MIX=0.0
      OUT_DIR=$MAIN_ROOT/$arm/seed${seed}
      mkdir -p "$OUT_DIR"
      extra=()
      [[ -n "$W" ]] && extra=("$W")
      run_train "$(( gpu_turn % 2 ))" "$ROOT/stage4_${arm}_s${seed}.log" \
        "$OUT_DIR/online.jsonl" "checkpoints/exp3_replay_arms/$arm/seed${seed}" \
        "$PY" train.py --config configs/exp3_replay_5m_vs_6m.yaml phase=online \
          "seed=$seed" \
          "checkpoint_dir=checkpoints/exp3_replay_arms/$arm/seed${seed}" \
          "log_path=$OUT_DIR/online.jsonl" \
          "online.t_max=$ONLINE_TMAX" \
          "test_interval=$EVAL_EVERY" \
          "num_eval_episodes=$EVAL_EPISODES" \
          "system.mixing_ratio=$MIX" \
          "replay_selection.mode=$MODE" \
          ${extra[@]+"${extra[@]}"} &
      PIDS+=($!)
      gpu_turn=$(( gpu_turn + 1 ))
      while [[ $(jobs -rp | wc -l) -ge 2 ]]; do sleep 5; done
    done
  done
  if drain; then
    "$PY" scripts/analyze_exp3_replay_arms.py --mode arms \
      --root "$MAIN_ROOT" --out logs/exp3_replay_arms > "$ROOT/stage4_analysis.log" 2>&1
    status 4 done "main grid analysed"
  else
    status 4 failed "a main-grid run failed"
  fi
  log "stage 4: done"
fi

# --------------------------------------------------------------------------- #
# Stage 5: the preference-protection increment.  The same replay selection with
# and without the protection term, plus the uniform reference with it.
# --------------------------------------------------------------------------- #
if has_stage 5; then
  RATIO=$("$PY" - <<PY
import json, os
path = "$PROBE_ROOT/summary.json"
value = None
if os.path.isfile(path):
    try:
        value = json.load(open(path)).get("recommended_mixing_ratio")
    except Exception:
        value = None
fallback = "$PROBE_RATIOS".split()[0]
print(value if value is not None else fallback)
PY
)
  log "stage 5: preference-protection increment at mixing ratio $RATIO"
  status 5 start "protection increment"
  PIDS=()
gpu_turn=0
  for seed in $SEEDS; do
    for arm in pattern_protected uniform_protected; do
      case $arm in
        pattern_protected)  MODE=pattern; PROT=1.0 ;;
        uniform_protected)  MODE=uniform; PROT=1.0 ;;
      esac
      OUT_DIR=$PROT_ROOT/$arm/seed${seed}
      mkdir -p "$OUT_DIR"
      extra=()
      [[ "$MODE" == "pattern" ]] && extra=("replay_selection.pattern_path=$WEIGHTS/pattern.npz" \
        "replay_selection.pattern_ids_path=$WEIGHTS/pattern_ids.npz")
      run_train "$(( gpu_turn % 2 ))" "$ROOT/stage5_${arm}_s${seed}.log" \
        "$OUT_DIR/online.jsonl" "checkpoints/exp3_replay_arms/$arm/seed${seed}" \
        "$PY" train.py --config configs/exp3_replay_5m_vs_6m.yaml phase=online \
          "seed=$seed" \
          "checkpoint_dir=checkpoints/exp3_replay_arms/$arm/seed${seed}" \
          "log_path=$OUT_DIR/online.jsonl" \
          "online.t_max=$ONLINE_TMAX" \
          "test_interval=$EVAL_EVERY" \
          "num_eval_episodes=$EVAL_EPISODES" \
          "system.mixing_ratio=$RATIO" \
          "system.preference_protection_weight=$PROT" \
          "replay_selection.mode=$MODE" \
          ${extra[@]+"${extra[@]}"} &
      PIDS+=($!)
      gpu_turn=$(( gpu_turn + 1 ))
      while [[ $(jobs -rp | wc -l) -ge 2 ]]; do sleep 5; done
    done
  done
  if drain; then
    "$PY" scripts/analyze_exp3_replay_arms.py --mode protection \
      --root "$PROT_ROOT" --base-root "$MAIN_ROOT" --out "$PROT_ROOT" \
      > "$ROOT/stage5_protection_analysis.log" 2>&1
    status 5 done "protection increment analysed"
  else
    status 5 failed "a protection run failed"
  fi
  log "stage 5: done"
fi

log "pipeline finished; status file: $STATUS"
status end done "pipeline finished"
