#!/usr/bin/env bash
# DARE (arXiv:2511.03828) as O2O MARL: 2s3z + 5m_vs_6m, three arms, one seed.
#
# Per map:
#   offline pretraining (one run per seed) -> three online arms, all starting
#   from THAT seed's offline checkpoint and sharing the same batch stream.
#   The arms differ only in where the conservative objective is applied:
#     uniform : every row keeps it (the framework's existing default)
#     origin  : only the offline-origin rows keep it (static, origin-based)
#     dare    : the rows that behave like offline data keep it, after the
#               posterior-induced exchange of Sec. 5
#   plus a 640-episode greedy evaluation of each arm's final policy.
#
# SCHEDULING: two GPU workers, one process at a time per card.  The plan
# balances the estimated wall clock: the 2s3z arms are short and the
# 5m_vs_6m arms are long, so GPU 0 takes the 2s3z chain plus one 5m_vs_6m arm
# and GPU 1 takes the 5m_vs_6m offline chain plus its two remaining arms.
#
# Usage:
#   nohup bash scripts/launch_dare_o2o.sh > logs/dare_o2o/master.log 2>&1 &
#
# Options:
#   ROOT=... LOGS=... SEED=1 TASKS="2s3z 5m_vs_6m" ARMS="uniform origin dare"
#   SMOKE=1      tiny budgets (offline 60k / online 20k, 32-episode eval)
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
ROOT="${ROOT:-checkpoints/dare_o2o_${RUN_TAG}}"
LOGS="${LOGS:-logs/dare_o2o_${RUN_TAG}}"
STATUS="$ROOT/job_status.jsonl"
SEED="${SEED:-1}"
TASKS="${TASKS:-2s3z 5m_vs_6m}"
ARMS="${ARMS:-uniform origin dare}"
EVAL_EPISODES="${EVAL_EPISODES:-640}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  OFF_T_MAX_2S3Z=60000
  OFF_T_MAX_5M=60000
  ON_T_MAX_2S3Z=20000
  ON_T_MAX_5M=20000
  EVAL_EPISODES=32
else
  OFF_T_MAX_2S3Z=3000000
  OFF_T_MAX_5M=10000000
  ON_T_MAX_2S3Z=1000000
  ON_T_MAX_5M=3000000
fi

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*" | tee -a "$ROOT/launcher.log"; }

# ------------------------------------------------------------------- helpers

cfg_for() { echo "configs/dare_$1.yaml"; }

offline_dir() { echo "$ROOT/$1/offline"; }
online_dir() { echo "$ROOT/$1/online_$2"; }
offline_ckpt() { echo "$ROOT/$1/offline/ovmse_paper_seed$SEED_best.pt"; }
online_ckpt() { echo "$ROOT/$1/online_$2/ovmse_paper_online_ovmse_seed$SEED.pt"; }

# The DARE arm needs a behaviour reference fitted on the offline data.  On
# 5m_vs_6m the CFCQL behaviour prior is already trained and cached by the
# offline phase, so DARE reuses that cache; on 2s3z the offline phase does not
# train one, so DARE fits and caches its own.
dare_cache_for() {
  if [[ "$1" == "5m_vs_6m" ]]; then echo "$ROOT/$1/offline/behaviour"; else echo "$ROOT/$1/behaviour_dare"; fi
}

wait_for_file() {
  local path="$1" timeout="$2" waited=0
  while [[ ! -f "$path" ]]; do
    if (( waited >= timeout )); then
      log "[FAIL] timed out after ${timeout}s waiting for $path"
      return 1
    fi
    sleep 30
    waited=$((waited + 30))
  done
  return 0
}

# run_phase <task> <arm> <phase> <ckpt_dir> <log_path> <t_max> [extra args...]
run_phase() {
  local task="$1" arm="$2" phase="$3" ckpt_dir="$4" log_path="$5" t_max="$6"
  shift 6
  local cfg out
  cfg="$(cfg_for "$task")"
  out="$LOGS/${task}_${arm}_${phase}.out"
  mkdir -p "$ckpt_dir"

  local marker=""
  case "$phase" in
    offline) marker="$ckpt_dir/ovmse_paper_seed${SEED}.pt" ;;
    online)  marker="$ckpt_dir/ovmse_paper_online_ovmse_seed${SEED}.pt" ;;
  esac
  if [[ -n "$marker" && -f "$marker" ]]; then
    log "[skip] $task/$arm ($phase already done: $marker)"
    return 0
  fi

  printf '{"tag":"%s_%s_%s","phase":"%s","seed":%s,"cfg":"%s","start":"%s"}\n' \
    "$task" "$arm" "$phase" "$phase" "$SEED" "$cfg" "$(date -Iseconds)" >> "$STATUS"
  log "[start] $task/$arm $phase t_max=$t_max"

  local phase_args=()
  if [[ "$phase" == "online" ]]; then
    phase_args=("online.t_max=$t_max")
  else
    phase_args=("behaviour_cache_dir=$ckpt_dir/behaviour")
  fi

  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$cfg" \
    phase="$phase" \
    "seed=$SEED" \
    "t_max=$t_max" \
    "${phase_args[@]}" \
    "checkpoint_dir=$ckpt_dir" \
    "log_path=$log_path" \
    "$@" \
    > "$out" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    log "[done] $task/$arm $phase rc=0"
  else
    log "[FAIL] $task/$arm $phase rc=$rc (see $out)"
  fi
  printf '{"tag":"%s_%s_%s","phase":"%s","end":"%s","exit":%d}\n' \
    "$task" "$arm" "$phase" "$phase" "$(date -Iseconds)" "$rc" >> "$STATUS"
  return $rc
}

run_offline() {
  local task="$1" dir
  dir="$(offline_dir "$task")"
  local t_max="$OFF_T_MAX_2S3Z"
  [[ "$task" == "5m_vs_6m" ]] && t_max="$OFF_T_MAX_5M"
  run_phase "$task" "-" offline "$dir" "$dir/offline.jsonl" "$t_max" || return $?
  if [[ ! -f "$(offline_ckpt "$task")" ]]; then
    log "[FAIL] $task: missing offline checkpoint $(offline_ckpt "$task")"
    return 1
  fi
  cp -p "$(offline_ckpt "$task")" "$dir/offline_pretrained_frozen.pt"
  return 0
}

run_online() {
  local task="$1" arm="$2" dir
  dir="$(online_dir "$task" "$arm")"
  local t_max="$ON_T_MAX_2S3Z"
  [[ "$task" == "5m_vs_6m" ]] && t_max="$ON_T_MAX_5M"
  run_phase "$task" "$arm" online "$dir" "$dir/online.jsonl" "$t_max" \
    "checkpoint_path=$(offline_ckpt "$task")" \
    "dare.mode=$arm" \
    "dare.behaviour_cache_dir=$(dare_cache_for "$task")" || return $?
  if [[ ! -f "$(online_ckpt "$task" "$arm")" ]]; then
    log "[FAIL] $task/$arm: missing online checkpoint"
    return 1
  fi
  return 0
}

run_eval() {
  local task="$1" arm="$2" dir out
  dir="$(online_dir "$task" "$arm")"
  out="$dir/eval${EVAL_EPISODES}_online_final.jsonl"
  if [[ -f "$out" ]]; then
    log "[skip] $task/$arm eval (exists)"
    return 0
  fi
  local cfg
  cfg="$(cfg_for "$task")"
  log "[start] $task/$arm eval $EVAL_EPISODES episodes"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_640.py --config "$cfg" \
    "seed=$SEED" \
    --checkpoint "$(online_ckpt "$task" "$arm")" \
    --episodes "$EVAL_EPISODES" --chunk 32 \
    --out "$out" \
    --tag "${task}_medium_dare_${arm}_seed${SEED}_online_final" \
    > "$LOGS/${task}_${arm}_eval.out" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    log "[done] $task/$arm eval rc=0"
  else
    log "[FAIL] $task/$arm eval rc=$rc"
  fi
  return $rc
}

# ------------------------------------------------------------------- workers

worker_gpu0() {
  export GPU=0
  for task in 2s3z 5m_vs_6m; do
    [[ " $TASKS " == *" $task "* ]] || continue
    if [[ "$task" == "2s3z" ]]; then
      run_offline "$task" || continue
    fi
  done
  # 2s3z arms first: they are the cheap ones and unblock the shared budget.
  for arm in $ARMS; do
    [[ " $TASKS " == *" 2s3z "* ]] || break
    run_online 2s3z "$arm" && run_eval 2s3z "$arm"
  done
  for arm in $ARMS; do
    [[ " $TASKS " == *" 5m_vs_6m "* ]] || break
    wait_for_file "$(offline_ckpt 5m_vs_6m)" 7200 || continue
    run_online 5m_vs_6m "$arm" && run_eval 5m_vs_6m "$arm"
  done
}

worker_gpu1() {
  export GPU=1
  for task in 5m_vs_6m 2s3z; do
    [[ " $TASKS " == *" $task "* ]] || continue
    if [[ "$task" == "5m_vs_6m" ]]; then
      run_offline "$task" || continue
    fi
  done
  for arm in $ARMS; do
    [[ " $TASKS " == *" 5m_vs_6m "* ]] || break
    run_online 5m_vs_6m "$arm" && run_eval 5m_vs_6m "$arm"
  done
}

if [[ "${PLAN_ONLY:-0}" == "1" ]]; then
  echo "seed $SEED, tasks [$TASKS], arms [$ARMS]"
  echo "  GPU 0: 2s3z offline ($OFF_T_MAX_2S3Z) -> 2s3z arms ($ON_T_MAX_2S3Z) -> 5m_vs_6m arms ($ON_T_MAX_5M)"
  echo "  GPU 1: 5m_vs_6m offline ($OFF_T_MAX_5M) -> 5m_vs_6m arms ($ON_T_MAX_5M)"
  echo "ROOT=$ROOT LOGS=$LOGS"
  exit 0
fi

log "code HEAD: $(git rev-parse --short HEAD)"
log "python: $PY"
log "ROOT=$ROOT LOGS=$LOGS SEED=$SEED TASKS=[$TASKS] ARMS=[$ARMS] eval_episodes=$EVAL_EPISODES"
log "dataset: cfcql/smac_v1 2s3z Medium and 5m_vs_6m Medium"
if [[ "${SMOKE:-0}" == "1" ]]; then
  log "SMOKE MODE: offline 60k / online 20k / $EVAL_EPISODES-episode eval"
fi

for scenario in 2s3z 5m_vs_6m; do
  [[ " $TASKS " == *" $scenario "* ]] || continue
  if [[ ! -f "vaults/cfcql/smac_v1/${scenario}.vlt/Medium/manifest.ocdbt" ]]; then
    log "[info] $scenario Medium vault missing, downloading via HF_ENDPOINT=$HF_ENDPOINT"
    "$PY" -c "
from data.vault_download import download_and_unzip_vault
print(download_and_unzip_vault('cfcql', 'smac_v1', '$scenario'))
" >> "$LOGS/vault_download.out" 2>&1
  fi
  if [[ ! -f "vaults/cfcql/smac_v1/${scenario}.vlt/Medium/manifest.ocdbt" ]]; then
    log "[FAIL] $scenario Medium dataset missing"
    exit 3
  fi
done

worker_gpu0 &
pid0=$!
worker_gpu1 &
pid1=$!
wait $pid0
wait $pid1

log "final 640-episode test win rates:"
for task in $TASKS; do
  for arm in $ARMS; do
    f="$ROOT/$task/online_${arm}/eval${EVAL_EPISODES}_online_final.jsonl"
    if [[ -f "$f" ]]; then
      log "  $task/$arm: $(tail -1 "$f")"
    else
      log "  $task/$arm: MISSING"
    fi
  done
done
log "all chains finished"
