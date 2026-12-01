#!/usr/bin/env bash
# MaCal-QL on 2s3z, CFCQL Medium. 2 seeds, strictly serial, GPU 0.
#
# Per seed: offline pretraining (3M steps) -> online fine-tuning (1M env steps,
# transfer.mode: none, i.e. the online phase starts from THIS seed's own
# offline weights) -> 640-episode greedy evaluation.  Every seed gets its own
# offline model; nothing is shared between seeds.
#
# SCHEDULING: strictly SERIAL, one process at a time on GPU 0.
#   seed 1: offline 3M -> online 1M -> eval 640
#   seed 2: offline 3M -> online 1M -> eval 640
#   Only one training process is alive at any moment, so the card is never
#   oversubscribed.
#
# Protocol:
#   - Map: 2s3z (2 Stalkers vs 3 Zealots), CFCQL Medium dataset
#     (vaults/cfcql/smac_v1/2s3z.vlt/Medium) -- the same dataset the OVMSE /
#     MaROAD / MaSO2 arms on this map use.
#   - Offline stage: MaCal-QL (Cal-QL calibrated conservatism on the joint QMIX
#     Q_tot), 3M steps, 128 episode batches, batch_size_run 2, target update
#     every 50 episodes, grad-norm clip 1.0, gamma 0.99, eps 1.0 -> 0.05 over
#     100k steps, k=10 candidates, dual alpha with target action gap 0.8.
#   - Online stage: the same MaCal-QL learner with mixing_ratio 0.1 (offline
#     and online episodes mixed), conservative loss kept on, 1M env steps,
#     decentralized sequential exploration (eps / N per agent).
#   - Evaluation: greedy (eps=0), 32 episodes every 10k steps, plus the final
#     640-episode evaluation.
#   - Algorithm hyper-parameters are identical to the existing MaCal-QL arm on
#     5m_vs_6m (configs/macal_5m_vs_6m_medium.yaml); only the map-specific
#     protocol numbers differ.  See
#     documentation/macal_ql_implementation_and_correctness.md.
#
# Usage:
#   nohup bash scripts/launch_macal_2s3z_2seeds.sh \
#     > logs/macal_2s3z_2seeds_20261107/master.log 2>&1 &
#
# Options:
#   ROOT=checkpoints/...  LOGS=logs/...  SEEDS="1 2"  GPU=0
#   PLAN_ONLY=1   print the plan and exit
#   SMOKE=1       offline 20k / online 20k / 32-episode eval, to prove the
#                 pipeline end to end before committing the full budget
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
# Keep the per-process thread count modest when several jobs share a box.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# huggingface.co is not reachable from this box; the og-marl vaults are pulled
# through the mirror endpoint (data/vault_download.py honours HF_ENDPOINT).
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

PY=/home/jxy/miniconda3/envs/marlr/bin/python
CFG=configs/macal_2s3z.yaml

ROOT="${ROOT:-checkpoints/macal_2s3z_2seeds_20261107}"
LOGS="${LOGS:-logs/macal_2s3z_2seeds_20261107}"
STATUS="$ROOT/job_status.jsonl"
SEEDS="${SEEDS:-1 2}"
GPU="${GPU:-0}"
EVAL_EPISODES="${EVAL_EPISODES:-640}"

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*" | tee -a "$ROOT/launcher.log"; }

if [[ "${SMOKE:-0}" == "1" ]]; then
  OFF_T_MAX=20000
  ON_T_MAX=20000
  EVAL_EPISODES=32
  log "SMOKE MODE: offline t_max=$OFF_T_MAX, online t_max=$ON_T_MAX, eval episodes=$EVAL_EPISODES"
else
  OFF_T_MAX=3000000
  ON_T_MAX=1000000
fi

# ---------------------------------------------------------------- run helpers
# run_phase <tag> <seed> <phase> <ckpt_dir> <log_path> <t_max> [extra...]
# Runs one training phase.  A phase whose output checkpoint already exists is
# skipped, so the script is safe to re-run after an interruption.
run_phase() {
  local tag="$1" seed="$2" phase="$3" ckpt_dir="$4" log_path="$5" t_max="$6"
  shift 6
  local out="$LOGS/${tag}.out"
  # The offline marker is the FINAL checkpoint, not the best one: the best
  # checkpoint is written at every eval improvement, so it also exists for a
  # half-trained offline phase.  Keying the skip on it would let an interrupted
  # offline phase be skipped on the next run and the online phase would then
  # start from a partially trained model.  The final checkpoint is written only
  # when the offline phase has consumed its whole budget.
  local marker=""
  case "$phase" in
    offline) marker="$ckpt_dir/macal_ql_seed${seed}.pt" ;;
    online)  marker="$ckpt_dir/macal_online_none_seed${seed}.pt" ;;
  esac
  if [[ -n "$marker" && -f "$marker" ]]; then
    log "[skip] $tag ($phase checkpoint exists: $marker)"
    return 0
  fi

  mkdir -p "$ckpt_dir"
  printf '{"tag":"%s","gpu":"%s","seed":%s,"phase":"%s","cfg":"%s","start":"%s"}\n' \
    "$tag" "$GPU" "$seed" "$phase" "$CFG" "$(date -Iseconds)" >> "$STATUS"
  log "[start] gpu=$GPU tag=$tag seed=$seed phase=$phase cfg=$CFG dir=$ckpt_dir"

  # train.py reads the online budget from the config's `online.t_max` block and
  # overwrites the top-level t_max with it, so the online phase has to override
  # that key too or the CLI value would be silently ignored.
  local phase_args=()
  if [[ "$phase" == "online" ]]; then
    phase_args=("online.t_max=$t_max")
  else
    # The behaviour-cloning cache is per dataset and per seed; point it inside
    # this run's own directory so seeds never read each other's cache.
    phase_args=("behaviour_cache_dir=$ckpt_dir/behaviour")
  fi

  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$CFG" \
    phase="$phase" \
    "seed=$seed" \
    "t_max=$t_max" \
    "${phase_args[@]}" \
    "checkpoint_dir=$ckpt_dir" \
    "log_path=$log_path" \
    "$@" \
    > "$out" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    log "[done] $tag rc=0"
  else
    log "[FAIL] $tag rc=$rc (see $out)"
  fi
  printf '{"tag":"%s","phase":"%s","end":"%s","exit":%d}\n' \
    "$tag" "$phase" "$(date -Iseconds)" "$rc" >> "$STATUS"
  return $rc
}

# Offline MaCal-QL pretraining for one seed (3M steps).
run_seed_offline() {
  local seed="$1"
  local off_dir="$ROOT/seed${seed}/offline"
  local best="$off_dir/macal_ql_seed${seed}_best.pt"
  local final="$off_dir/macal_ql_seed${seed}.pt"

  run_phase "seed${seed}_offline" "$seed" offline \
    "$off_dir" "$off_dir/offline.jsonl" "$OFF_T_MAX" || return $?
  if [[ ! -f "$final" ]]; then
    log "[FAIL] seed${seed}: expected offline final checkpoint $final"
    return 1
  fi
  if [[ ! -f "$best" ]]; then
    log "[FAIL] seed${seed}: expected offline checkpoint $best"
    return 1
  fi
  # Freeze a copy of the offline weights so nothing downstream can touch them.
  cp -p "$best" "$off_dir/offline_pretrained_frozen.pt"
  return 0
}

# Online fine-tuning (1M env steps) for one seed, then the 640-episode test.
# transfer.mode: none keeps the Q heads, so the online phase continues from
# THIS seed's own offline weights (no transfer across seeds).
run_seed_online_and_eval() {
  local seed="$1"
  local off_dir="$ROOT/seed${seed}/offline"
  local on_dir="$ROOT/seed${seed}/online"
  local best="$off_dir/macal_ql_seed${seed}_best.pt"
  local final="$on_dir/macal_online_none_seed${seed}.pt"
  local eval_out="$on_dir/eval640_online_final.jsonl"

  run_phase "seed${seed}_online" "$seed" online \
    "$on_dir" "$on_dir/online.jsonl" "$ON_T_MAX" \
    "checkpoint_path=$best" || return $?
  if [[ ! -f "$final" ]]; then
    log "[FAIL] seed${seed}: expected online checkpoint $final"
    return 1
  fi

  if [[ -f "$eval_out" ]]; then
    log "[skip] seed${seed}_eval640 (exists)"
    return 0
  fi
  log "[start] gpu=$GPU tag=seed${seed}_eval640 episodes=$EVAL_EPISODES"
  printf '{"tag":"seed%s_eval640","gpu":"%s","seed":%s,"phase":"eval640","start":"%s"}\n' \
    "$seed" "$GPU" "$seed" "$(date -Iseconds)" >> "$STATUS"
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_640.py --config "$CFG" \
    "seed=$seed" \
    --checkpoint "$final" \
    --episodes "$EVAL_EPISODES" --chunk 32 \
    --out "$eval_out" \
    --tag "2s3z_medium_macal_seed${seed}_online_final" \
    > "$LOGS/seed${seed}_eval640.out" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    log "[done] seed${seed}_eval640 rc=0"
  else
    log "[FAIL] seed${seed}_eval640 rc=$rc (see $LOGS/seed${seed}_eval640.out)"
  fi
  printf '{"tag":"seed%s_eval640","phase":"eval640","end":"%s","exit":%d}\n' \
    "$seed" "$(date -Iseconds)" "$rc" >> "$STATUS"
  return $rc
}

if [[ "${PLAN_ONLY:-0}" == "1" ]]; then
  echo "GPU $GPU, seeds [$SEEDS], strictly serial (one training process at a time):"
  for seed in $SEEDS; do
    echo "  seed $seed: offline 3M ($CFG) -> online 1M ($CFG) -> eval $EVAL_EPISODES"
  done
  echo "ROOT=$ROOT LOGS=$LOGS OFF_T_MAX=$OFF_T_MAX ON_T_MAX=$ON_T_MAX"
  exit 0
fi

log "code HEAD: $(git rev-parse --short HEAD)"
log "python: $PY"
log "cfg: $CFG"
log "ROOT=$ROOT LOGS=$LOGS SEEDS=[$SEEDS] GPU=$GPU off_t_max=$OFF_T_MAX on_t_max=$ON_T_MAX"
log "dataset: cfcql/smac_v1/2s3z Medium (vaults/cfcql/smac_v1/2s3z.vlt)"

# The vault is needed before the first gradient step; fetch it through the
# mirror endpoint if it is not on disk yet.
if [[ ! -f vaults/cfcql/smac_v1/2s3z.vlt/Medium/manifest.ocdbt ]]; then
  log "[info] 2s3z Medium vault missing, downloading via HF_ENDPOINT=$HF_ENDPOINT"
  if ! "$PY" -c "
from data.vault_download import download_and_unzip_vault
print(download_and_unzip_vault('cfcql', 'smac_v1', '2s3z'))
" >> "$LOGS/vault_download.out" 2>&1; then
    log "[FAIL] 2s3z vault download failed (see $LOGS/vault_download.out)"
    exit 3
  fi
fi
if [[ ! -f vaults/cfcql/smac_v1/2s3z.vlt/Medium/manifest.ocdbt ]]; then
  log "[FAIL] 2s3z Medium dataset missing after download attempt"
  exit 3
fi

fail=0

# Strictly serial: one seed at a time, one training process at a time.
for seed in $SEEDS; do
  log "===== seed ${seed}: start ====="
  if ! run_seed_offline "$seed"; then
    log "[FAIL] seed${seed}_offline, skipping its online stage"
    fail=1
    continue
  fi
  if ! run_seed_online_and_eval "$seed"; then
    log "[FAIL] seed${seed} online/eval stage"
    fail=1
  fi
  log "===== seed ${seed}: done ====="
done

# Paper metric: median test win rate over the seeds.
log "final 640-episode test win rates:"
for seed in $SEEDS; do
  f="$ROOT/seed${seed}/online/eval640_online_final.jsonl"
  if [[ -f "$f" ]]; then
    log "  seed $seed: $(tail -1 "$f")"
  fi
done

log "all chains finished (fail=$fail)"
exit $fail
