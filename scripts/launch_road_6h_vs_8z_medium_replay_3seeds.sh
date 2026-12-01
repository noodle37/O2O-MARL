#!/usr/bin/env bash
# MaROAD on 6h_vs_8z, CFCQL Medium-Replay. 3 seeds, strictly serial, GPU 1.
#
# Per seed: offline CFCQL pretraining (OVMSE paper protocol, 10M steps) ->
# MaROAD online fine-tune (3M env steps) -> 640-episode greedy evaluation.
# Every seed gets its own offline model; nothing is shared between seeds.
#
# SCHEDULING: strictly SERIAL, one process at a time on GPU 1.
#   seed 1: offline 10M -> online 3M -> eval 640
#   seed 2: offline 10M -> online 3M -> eval 640
#   seed 3: offline 10M -> online 3M -> eval 640
#   Only one training process is alive at any moment, so the card is never
#   oversubscribed.  This also matters because the offline CFCQL stage expands
#   every batch to all counterfactual actions and peaks at ~6.2 GB of VRAM
#   (128 x 150 x 14 x 140 float32 copies inside ovmse/cql.py) -- three of
#   those at once do not fit on an 11 GB card and die with CUDA OOM.
#
# Protocol:
#   - 6h_vs_8z is the "super hard" SMAC map (6 Hydralisk vs 8 Zealot); this
#     run uses the CFCQL Medium-Replay dataset
#     (vaults/cfcql/smac_v1/6h_vs_8z.vlt/Medium-Replay).
#   - Offline stage: the OVMSE paper protocol as in
#     configs/ovmse_offline_6h_vs_8z_medium_replay.yaml (Adam lr 1e-3, batch
#     128, batch_size_run 8, target update 200, grad-norm clip 10, gamma 0.99,
#     TD(lambda) 0.6, CFCQL moderate-lambda, softmax_temp 0.5, cql_weight 50,
#     num_ood_actions 100, behaviour budget 500k, lambda_memory 1.0 -> 0.05
#     over 200k, 10M steps).
#   - Online stage: MaROAD, i.e. plain online QMIX TD (transfer.mode: full_td,
#     no OVM target, no CQL term) where the ROAD bandit replaces the fixed
#     mixing_ratio with its current arm every period
#     (configs/road_6h_vs_8z_medium_replay.yaml; spec in
#     documentation/road_o2o_marl_migration.md).
#   - Evaluation: greedy (eps=0), 32 episodes every 10k steps, plus the final
#     640-episode evaluation, reported as the median test win rate over seeds.
#
# NOTE: the OVMSE online phase uses the paper's decentralized sequential
# exploration, but the MaROAD online phase deliberately does NOT -- MaROAD is
# plain QMIX TD plus the data scheduler, so its online recipe is the same one
# as configs/road_5m_vs_6m_medium_replay.yaml.
#
# Usage:
#   nohup bash scripts/launch_road_6h_vs_8z_medium_replay_3seeds.sh \
#     > logs/road_6h_vs_8z_medium_replay_3seeds_20261106/master.log 2>&1 &
#
# Options:
#   ROOT=checkpoints/...  LOGS=logs/...  SEEDS="1 2 3"  GPU=1
#   PLAN_ONLY=1   print the plan and exit
#   SMOKE=1       offline 20k / online 20k / 32-episode eval, to prove the
#                 pipeline end to end before committing the full budget
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
# One process owns the card, but the SMAC rollouts are the CPU bottleneck in the
# online phase, so keep the per-process thread count modest.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
# The offline stage allocates several hundred MB per gradient step and frees it
# again; expandable segments keep the cached blocks from fragmenting.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY=/home/jxy/miniconda3/envs/marlr/bin/python
OFF_CFG=configs/ovmse_offline_6h_vs_8z_medium_replay.yaml
ON_CFG=configs/road_6h_vs_8z_medium_replay.yaml

ROOT="${ROOT:-checkpoints/road_6h_vs_8z_medium_replay_3seeds_20261106}"
LOGS="${LOGS:-logs/road_6h_vs_8z_medium_replay_3seeds_20261106}"
STATUS="$ROOT/job_status.jsonl"
SEEDS="${SEEDS:-1 2 3}"
GPU="${GPU:-1}"
EVAL_EPISODES="${EVAL_EPISODES:-640}"

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*" | tee -a "$ROOT/launcher.log"; }

if [[ "${SMOKE:-0}" == "1" ]]; then
  OFF_T_MAX=20000
  ON_T_MAX=20000
  EVAL_EPISODES=32
  log "SMOKE MODE: offline t_max=$OFF_T_MAX, online t_max=$ON_T_MAX, eval episodes=$EVAL_EPISODES"
else
  OFF_T_MAX=10000000
  ON_T_MAX=3000000
fi

# ---------------------------------------------------------------- run helpers
# run_phase <tag> <seed> <cfg> <phase> <ckpt_dir> <log_path> <t_max> [extra...]
# Runs one training phase.  A phase whose output checkpoint already exists is
# skipped, so the script is safe to re-run after an interruption.
run_phase() {
  local tag="$1" seed="$2" cfg="$3" phase="$4" ckpt_dir="$5" log_path="$6" t_max="$7"
  shift 7
  local out="$LOGS/${tag}.out"
  local marker=""
  case "$phase" in
    offline) marker="$ckpt_dir/ovmse_paper_seed${seed}_best.pt" ;;
    online)  marker="$ckpt_dir/ovmse_paper_online_full_td_seed${seed}.pt" ;;
  esac
  if [[ -n "$marker" && -f "$marker" ]]; then
    log "[skip] $tag ($phase checkpoint exists: $marker)"
    return 0
  fi

  mkdir -p "$ckpt_dir"
  printf '{"tag":"%s","gpu":"%s","seed":%s,"phase":"%s","cfg":"%s","start":"%s"}\n' \
    "$tag" "$GPU" "$seed" "$phase" "$cfg" "$(date -Iseconds)" >> "$STATUS"
  log "[start] gpu=$GPU tag=$tag seed=$seed phase=$phase cfg=$cfg dir=$ckpt_dir"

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

  CUDA_VISIBLE_DEVICES="$GPU" "$PY" train.py --config "$cfg" \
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

# Offline CFCQL pretraining for one seed (10M steps).  This is the heavy stage:
# one process at a time on the card.
run_seed_offline() {
  local seed="$1"
  local off_dir="$ROOT/seed${seed}/offline"
  local best="$off_dir/ovmse_paper_seed${seed}_best.pt"

  run_phase "seed${seed}_offline" "$seed" "$OFF_CFG" offline \
    "$off_dir" "$off_dir/offline.jsonl" "$OFF_T_MAX" || return $?
  if [[ ! -f "$best" ]]; then
    log "[FAIL] seed${seed}: expected offline checkpoint $best"
    return 1
  fi
  # Freeze a copy of the offline weights so nothing downstream can touch them.
  cp -p "$best" "$off_dir/offline_pretrained_frozen.pt"
  return 0
}

# MaROAD online fine-tuning (3M env steps) for one seed, then the 640-episode
# test.  transfer.mode=full_td keeps plain QMIX TD; the ROAD controller only
# picks the offline episode fraction per period.
run_seed_online_and_eval() {
  local seed="$1"
  local off_dir="$ROOT/seed${seed}/offline"
  local on_dir="$ROOT/seed${seed}/online"
  local best="$off_dir/ovmse_paper_seed${seed}_best.pt"
  local final="$on_dir/ovmse_paper_online_full_td_seed${seed}.pt"
  local eval_out="$on_dir/eval640_online_final.jsonl"

  # The online phase starts from THIS seed's own offline weights (no transfer
  # across seeds).
  run_phase "seed${seed}_online" "$seed" "$ON_CFG" online \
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
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_640.py --config "$ON_CFG" \
    "seed=$seed" \
    --checkpoint "$final" \
    --episodes "$EVAL_EPISODES" --chunk 32 \
    --out "$eval_out" \
    --tag "6h_vs_8z_medium_replay_seed${seed}_online_final" \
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
    echo "  seed $seed: offline 10M ($OFF_CFG) -> online 3M ($ON_CFG) -> eval $EVAL_EPISODES"
  done
  echo "ROOT=$ROOT LOGS=$LOGS OFF_T_MAX=$OFF_T_MAX ON_T_MAX=$ON_T_MAX"
  exit 0
fi

log "code HEAD: $(git rev-parse --short HEAD)"
log "python: $PY"
log "offline cfg: $OFF_CFG"
log "online cfg: $ON_CFG"
log "ROOT=$ROOT LOGS=$LOGS SEEDS=[$SEEDS] GPU=$GPU off_t_max=$OFF_T_MAX on_t_max=$ON_T_MAX"
log "dataset: cfcql/smac_v1/6h_vs_8z Medium-Replay (must exist under vaults/cfcql/smac_v1/6h_vs_8z.vlt)"

if [[ ! -f vaults/cfcql/smac_v1/6h_vs_8z.vlt/Medium-Replay/manifest.ocdbt ]]; then
  log "[FAIL] 6h_vs_8z Medium-Replay dataset missing; run data/vault_download.py first"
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
