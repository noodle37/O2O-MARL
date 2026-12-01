#!/usr/bin/env bash
# 3M-step online protocol on 5m_vs_6m for MaCal-QL and MaROAD, CFCQL
# medium + medium-replay.
#
# GPU 0 (serial):  MaCal-QL medium  (offline 10M -> online 3M)
#                  then MaCal-QL medium-replay (offline 10M -> online 3M)
# GPU 1 (both at once): MaROAD medium      (OVMSE-protocol offline 10M -> online 3M)
#                      MaROAD medium-replay (OVMSE-protocol offline 10M -> online 3M)
#
# Protocol (verified against OVMSE arXiv:2410.19450 v3, Tables 3-7 and
# Appendix B.1): 5m_vs_6m uses 10M offline training steps and 3M online
# environment steps, batch_size_run 8, target update 200, grad-norm clip 10,
# offline CQL weight 50, lambda_TD 0.6, eps 1.0 -> 0.05 over 100k, and the
# decentralized sequential exploration (eps / N) that is the default when
# system.sequential_explore is unset.
#
# MaCal-QL: one config for both phases, so offline and online share every
#   hyperparameter; the online phase continues from THIS run's own offline
#   weights (transfer.mode: none).
# MaROAD:   the offline stage is the OVMSE paper protocol run here, so the
#   online stage starts from a checkpoint produced under that protocol.
#
# Usage:
#   nohup bash scripts/launch_run3m_macal_road.sh \
#     > logs/run3m_20261106/master.log 2>&1 &
#
# Options:
#   ROOT=checkpoints/...   LOGS=logs/...   PLAN_ONLY=1   SMOKE=1
#   SMOKE=1 shortens every phase (offline 20k / online 20k steps) to prove the
#   pipeline end to end before committing the full budget.
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
# Keep the per-process thread count modest when several jobs share a card.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

PY=/home/jxy/miniconda3/envs/marlr/bin/python

ROOT="${ROOT:-checkpoints/run3m_20261106}"
LOGS="${LOGS:-logs/run3m_20261106}"
STATUS="$ROOT/job_status.jsonl"
SEED="${SEED:-1}"

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*" | tee -a "$ROOT/launcher.log"; }

if [[ "${SMOKE:-0}" == "1" ]]; then
  OFF_T_MAX=20000
  ON_T_MAX=20000
  log "SMOKE MODE: offline t_max=$OFF_T_MAX, online t_max=$ON_T_MAX"
else
  OFF_T_MAX=10000000
  ON_T_MAX=3000000
fi

# ---------------------------------------------------------------- run helpers
# run_phase <gpu> <tag> <config> <phase> <ckpt_dir> <log_path> <t_max> [extra...]
# Runs one training phase; a phase whose final checkpoint already exists is
# skipped, so the script is safe to re-run after an interruption.
run_phase() {
  local gpu="$1" tag="$2" cfg="$3" phase="$4" ckpt_dir="$5" log_path="$6" t_max="$7"
  shift 7
  local out="$LOGS/${tag}.out"
  local done_marker=""
  case "$phase" in
    offline)
      if [[ -f "$ckpt_dir/macal_ql_seed${SEED}_best.pt" || \
            -f "$ckpt_dir/ovmse_paper_seed${SEED}_best.pt" ]]; then
        log "[skip] $tag (offline checkpoint exists in $ckpt_dir)"
        return 0
      fi
      ;;
    online)
      if [[ -f "$ckpt_dir/macal_online_none_seed${SEED}.pt" || \
            -f "$ckpt_dir/ovmse_paper_online_full_td_seed${SEED}.pt" ]]; then
        log "[skip] $tag (online checkpoint exists in $ckpt_dir)"
        return 0
      fi
      ;;
  esac

  mkdir -p "$ckpt_dir"
  printf '{"tag":"%s","gpu":"%s","phase":"%s","cfg":"%s","start":"%s"}\n' \
    "$tag" "$gpu" "$phase" "$cfg" "$(date -Iseconds)" >> "$STATUS"
  log "[start] gpu=$gpu tag=$tag phase=$phase cfg=$cfg dir=$ckpt_dir"

  # train.py reads the online budget from the config's `online.t_max` block and
  # overwrites the top-level t_max with it, so the online phase has to override
  # that key too or the CLI value would be silently ignored.
  local phase_args=()
  if [[ "$phase" == "online" ]]; then
    phase_args=("online.t_max=$t_max")
  else
    # Keep the behaviour-cloning cache inside this run's own directory. The
    # config points at a fixed path, so without this override a run with a
    # different ROOT would train into (and later load from) another run's tree.
    # The cache is per dataset, so medium and medium-replay must not share it.
    phase_args=("behaviour_cache_dir=$ckpt_dir/behaviour")
  fi

  CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$cfg" \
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
    log "[done] $tag rc=0"
  else
    log "[FAIL] $tag rc=$rc (see $out)"
  fi
  printf '{"tag":"%s","phase":"%s","end":"%s","exit":%d}\n' \
    "$tag" "$phase" "$(date -Iseconds)" "$rc" >> "$STATUS"
  return $rc
}

# MaCal-QL chain: offline 10M -> online 3M, both from the same config so the
# two phases stay consistent. The online phase loads this chain's own offline
# weights (transfer.mode: none keeps the Q heads untouched).
run_macal_chain() {
  local gpu="$1" slug="$2" cfg="$3"
  local off_dir="$ROOT/macal/$slug/offline"
  local on_dir="$ROOT/macal/$slug/online"
  local best="$off_dir/macal_ql_seed${SEED}_best.pt"

  run_phase "$gpu" "macal_${slug}_offline" "$cfg" offline \
    "$off_dir" "$off_dir/offline.jsonl" "$OFF_T_MAX" || return $?
  if [[ ! -f "$best" ]]; then
    log "[FAIL] macal_${slug}: expected offline checkpoint $best"
    return 1
  fi
  # Freeze a copy of the offline weights so nothing downstream can touch them.
  cp -p "$best" "$off_dir/offline_pretrained_frozen.pt"

  run_phase "$gpu" "macal_${slug}_online" "$cfg" online \
    "$on_dir" "$on_dir/online.jsonl" "$ON_T_MAX" \
    "checkpoint_path=$best" || return $?
  return 0
}

# MaROAD chain: OVMSE-paper-protocol offline -> MaROAD online (3M env steps).
run_road_chain() {
  local gpu="$1" slug="$2" off_cfg="$3" on_cfg="$4"
  local off_dir="$ROOT/ovmse/$slug/offline"
  local on_dir="$ROOT/road/$slug/seed${SEED}"
  local best="$off_dir/ovmse_paper_seed${SEED}_best.pt"

  run_phase "$gpu" "road_${slug}_offline" "$off_cfg" offline \
    "$off_dir" "$off_dir/offline.jsonl" "$OFF_T_MAX" || return $?
  if [[ ! -f "$best" ]]; then
    log "[FAIL] road_${slug}: expected OVMSE offline checkpoint $best"
    return 1
  fi
  cp -p "$best" "$off_dir/offline_pretrained_frozen.pt"

  run_phase "$gpu" "road_${slug}_online" "$on_cfg" online \
    "$on_dir" "$on_dir/online.jsonl" "$ON_T_MAX" \
    "checkpoint_path=$best" || return $?
  return 0
}

if [[ "${PLAN_ONLY:-0}" == "1" ]]; then
  echo "GPU0 (serial):  macal medium -> macal medium_replay"
  echo "GPU1 (parallel): road medium || road medium_replay"
  echo "ROOT=$ROOT LOGS=$LOGS OFF_T_MAX=$OFF_T_MAX ON_T_MAX=$ON_T_MAX"
  exit 0
fi

log "code HEAD: $(git rev-parse --short HEAD)"
log "python: $PY"
log "ROOT=$ROOT LOGS=$LOGS SEED=$SEED off_t_max=$OFF_T_MAX on_t_max=$ON_T_MAX"

pids=()
tags=()

# --- GPU 1: both MaROAD tasks together -------------------------------------
run_road_chain 1 medium \
  configs/ovmse_offline_5m_vs_6m_medium.yaml \
  configs/road_5m_vs_6m_medium.yaml \
  > "$LOGS/chain_road_medium.out" 2>&1 &
pids+=($!); tags+=("road_medium(gpu1)")

run_road_chain 1 medium_replay \
  configs/ovmse_offline_5m_vs_6m_medium_replay.yaml \
  configs/road_5m_vs_6m_medium_replay.yaml \
  > "$LOGS/chain_road_medium_replay.out" 2>&1 &
pids+=($!); tags+=("road_medium_replay(gpu1)")

# --- GPU 0: MaCal-QL, the two qualities strictly one after another ---------
(
  run_macal_chain 0 medium configs/macal_5m_vs_6m_medium.yaml
  run_macal_chain 0 medium_replay configs/macal_5m_vs_6m_medium_replay.yaml
) > "$LOGS/chain_macal.out" 2>&1 &
pids+=($!); tags+=("macal_medium_then_medium_replay(gpu0)")

log "launched ${#pids[@]} chains: ${tags[*]}"
log "monitor: tail -f $LOGS/*.out ; status: $STATUS"

fail=0
for idx in "${!pids[@]}"; do
  if wait "${pids[$idx]}"; then
    log "[done] ${tags[$idx]}"
  else
    rc=$?
    log "[FAIL] ${tags[$idx]} exit=$rc"
    fail=1
  fi
done

log "all chains finished (fail=$fail)"
exit $fail
