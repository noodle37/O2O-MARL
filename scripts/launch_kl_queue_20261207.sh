#!/usr/bin/env bash
# Queue for the 2026-12-07 KL-protection / OVMSE online-tuning runs.
#
# Usage:
#   bash scripts/launch_kl_queue_20261207.sh smoke   # short smoke run of all 8 arms
#   bash scripts/launch_kl_queue_20261207.sh run     # start the detached queue (default)
#   bash scripts/launch_kl_queue_20261207.sh status  # print progress
#
# All eight arms are online tuning on an already pretrained CFCQL base; no
# offline phase is started.  Online budget: 3,000,000 env steps, 32 evaluation
# episodes every 10,000 steps (the 5m_vs_6m figure protocol).
#
# Stage 1  3s_vs_5z, CFCQL Medium
#          base = checkpoints/ovmse_3s_vs_5z_medium/seed1/offline/ovmse_paper_seed1.pt
#   gpu0   sage_val_global_3s_vs_5z   +  ovmse_online_3s_vs_5z      (parallel)
#   gpu1   sage_val_uniform_3s_vs_5z  (trains its discovery on first start)
# Stage 2  sequential exploration + global KL
#   gpu0   sage_val_global_se_5m_vs_6m
#   gpu1   sage_val_global_se_6h_vs_8z
# The 3s5z_vs_3s6z stage was removed from the queue on 2026-12-07 09:20; its three
# configs are kept in configs/ but nothing runs them.
#
# A stage starts only after every job of the previous stage has exited.  A job
# whose final checkpoint already exists is skipped, so the queue can be
# restarted.  A failed job does not stop the queue; its exit code is recorded in
# logs/kl_queue_20261207/<tag>.rc.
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
LOG_DIR="${LOG_DIR:-logs/kl_queue_20261207}"
SMOKE_DIR="${SMOKE_DIR:-logs/smoke_kl_queue_20261207}"
DATA_WAIT_SECONDS="${DATA_WAIT_SECONDS:-43200}"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%F %T')] $*"; }

# stage | gpu | tag | config | final checkpoint
JOBS=(
  "1|0|sage_val_global_3s_vs_5z|configs/sage_val_global_3s_vs_5z.yaml|checkpoints/sage_val_global_3s_vs_5z/seed1/sage_globalkl_online_seed1.pt"
  "1|0|ovmse_online_3s_vs_5z|configs/ovmse_online_3s_vs_5z.yaml|checkpoints/ovmse_online_3s_vs_5z/seed1/ovmse_paper_online_ovmse_seed1.pt"
  "1|1|sage_val_uniform_3s_vs_5z|configs/sage_val_uniform_3s_vs_5z.yaml|checkpoints/sage_val_uniform_3s_vs_5z/seed1/sage_decouple_online_seed1.pt"
  "2|0|sage_val_global_se_5m_vs_6m|configs/sage_val_global_se_5m_vs_6m.yaml|checkpoints/sage_val_global_se_5m_vs_6m/seed1/sage_globalkl_online_seed1.pt"
  "2|1|sage_val_global_se_6h_vs_8z|configs/sage_val_global_se_6h_vs_8z.yaml|checkpoints/sage_val_global_se_6h_vs_8z/seed1/sage_globalkl_online_seed1.pt"
  "gpu1-now|1|ovmse_online_se_3s_vs_5z|configs/ovmse_online_se_3s_vs_5z.yaml|checkpoints/ovmse_online_se_3s_vs_5z/seed1/ovmse_paper_online_ovmse_seed1.pt"
  # The three 3s5z_vs_3s6z arms were removed from the queue on 2026-12-07 09:20.
  # Their configs (configs/{ovmse_online,sage_val_global,sage_val_uniform}_3s5z_vs_3s6z.yaml)
  # are kept on disk.
)

# --------------------------------------------------------------- dataset guard
# Both vaults are already on disk, so this is normally a no-op.  If one is
# missing, fetch it in the background with the resumable fetchers and wait for
# it before the stage that needs it starts.
ensure_vault() {
  local meta="$1"; shift
  if [[ -f "$meta" ]]; then
    log "vault present: $meta"
    return 0
  fi
  local fetch_log="$LOG_DIR/fetch_$(basename "$(dirname "$(dirname "$meta")")").out"
  log "vault missing: $meta -> starting resumable fetch ($fetch_log)"
  setsid nohup "$PY" "$@" >> "$fetch_log" 2>&1 &
  local pid=$!
  echo "$pid" > "$LOG_DIR/fetch.pid"
  local waited=0
  while [[ ! -f "$meta" ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log "FATAL: fetch $pid exited before $meta was ready; re-run this script to resume."
      exit 3
    fi
    if [[ $waited -ge $DATA_WAIT_SECONDS ]]; then
      log "FATAL: $meta not ready after ${waited}s"
      exit 3
    fi
    sleep 30
    waited=$((waited + 30))
  done
  log "vault ready: $meta"
}

# ------------------------------------------------------------------- one job
LAST_PID=""
launch_job() {
  local tag="$1" gpu="$2" config="$3" final="$4" outdir="$5"
  shift 5
  local out="$outdir/${tag}.out"
  if [[ -f "$final" ]]; then
    log "[$tag] skip: $final already exists"
    return 1
  fi
  log "[$tag] start gpu=$gpu config=$config"
  (
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$config" "$@" > "$out" 2>&1
    rc=$?
    printf '%s\n' "$rc" > "$outdir/${tag}.rc"
    log "[$tag] exit rc=$rc"
  ) &
  LAST_PID=$!
  return 0
}

# Sequential variant of launch_job: start the job and wait for it.
run_job() {
  if launch_job "$@"; then
    wait "$LAST_PID"
  fi
}

# ------------------------------------------------------------------ followup
# Plan after the 2026-12-07 09:20 decision: the three 3s5z_vs_3s6z arms are out of
# the queue (their configs stay in configs/).  The stage-1 uniform arm died on an
# empty skill before its online phase started and is not restarted.  The SE
# 6h_vs_8z arm was started at 09:11 and is not started again here.  Arguments: the
# pids of the stage-1 arms that are still running.
#   gpu0  after stage 1 has exited: sage_val_global_se_5m_vs_6m
followup() {
  local stage1_pids=("$@")
  local pid
  for pid in "${stage1_pids[@]}"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 30; done
  done
  log "stage 1 arms have exited"
  run_job sage_val_global_se_5m_vs_6m 0 configs/sage_val_global_se_5m_vs_6m.yaml \
    checkpoints/sage_val_global_se_5m_vs_6m/seed1/sage_globalkl_online_seed1.pt "$LOG_DIR"
  log "followup complete"
}

# ----------------------------------------------------------------- extra arm
# Start one job right away, detached, without waiting for anything.  Used on
# 2026-12-07 09:52 for ovmse_online_se_3s_vs_5z (OVMSE online tuning on 3s_vs_5z
# with system.sequential_explore true), which runs on gpu1 next to the SE
# 6h_vs_8z arm instead of queueing behind it.
start_now() {
  local tag="$1" gpu="$2" config="$3" final="$4"
  if launch_job "$tag" "$gpu" "$config" "$final" "$LOG_DIR"; then
    log "[$tag] detached pid=$LAST_PID"
  fi
}

# ------------------------------------------------------------------- stages
orchestrate() {
  ensure_vault "vaults/cfcql/smac_v1/3s_vs_5z.vlt/Medium/metadata.json" \
    scripts/fetch_vault.py --source cfcql --env smac_v1 --scenario 3s_vs_5z --unzip

  for stage in 1 2 3; do
    log "=== stage $stage start ==="
    local pids=()
    for entry in "${JOBS[@]}"; do
      IFS='|' read -r st gpu tag config final <<< "$entry"
      [[ "$st" == "$stage" ]] || continue
      if launch_job "$tag" "$gpu" "$config" "$final" "$LOG_DIR"; then
        pids+=("$LAST_PID")
      fi
    done
    for pid in "${pids[@]}"; do
      wait "$pid"
    done
    log "=== stage $stage done ==="
  done
  log "queue complete"
}

# --------------------------------------------------------------------- smoke
smoke_overrides() {
  local tag="$1"
  local common=(
    t_max=1200 online.t_max=1200
    test_interval=600 online.test_interval=600
    num_eval_episodes=2
    batch_size=8 batch_size_run=1 buffer_size=20
    "checkpoint_dir=$SMOKE_DIR/$tag"
    "log_path=$SMOKE_DIR/$tag/online.jsonl"
  )
  case "$tag" in
    sage_val_uniform_3s_vs_5z)
      # No discovery artifact exists for this map: train a throwaway one.
      printf '%s\n' "${common[@]}" \
        sage.n_skills=4 sage.discovery_updates=50 sage.discovery_batch_size=16 \
        sage.label_batch_size=16 sage.calibration_batch_size=16 \
        "sage.discovery_path=$SMOKE_DIR/$tag/sage_categorical_discovery_seed1.pt" \
        "sage.skill_data_path=$SMOKE_DIR/$tag/sage_categorical_skill_data_seed1.pt"
      ;;
    *)
      printf '%s\n' "${common[@]}"
      ;;
  esac
}

smoke() {
  mkdir -p "$SMOKE_DIR"
  local entries=("${JOBS[@]}")
  local i=0
  while [[ $i -lt ${#entries[@]} ]]; do
    local pids=()
    for _ in 1 2; do
      [[ $i -lt ${#entries[@]} ]] || break
      IFS='|' read -r st gpu tag config final <<< "${entries[$i]}"
      i=$((i + 1))
      local overrides=()
      while IFS= read -r line; do overrides+=("$line"); done < <(smoke_overrides "$tag")
      log "[smoke] $tag gpu=$gpu"
      (
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" train.py --config "$config" "${overrides[@]}" \
          > "$SMOKE_DIR/${tag}.out" 2>&1
        rc=$?
        printf '%s\n' "$rc" > "$SMOKE_DIR/${tag}.rc"
        log "[smoke] $tag exit rc=$rc"
      ) &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  done
  local failed=0
  for entry in "${JOBS[@]}"; do
    IFS='|' read -r st gpu tag config final <<< "$entry"
    local rc
    rc=$(cat "$SMOKE_DIR/${tag}.rc" 2>/dev/null || echo missing)
    if [[ "$rc" != "0" ]]; then
      failed=1
      log "[smoke] FAIL $tag rc=$rc"
      tail -5 "$SMOKE_DIR/${tag}.out" 2>/dev/null | cut -c1-240
    else
      log "[smoke] PASS $tag"
    fi
  done
  return $failed
}

# -------------------------------------------------------------------- status
status() {
  echo "=== orchestrator ==="
  tail -20 "$LOG_DIR/orchestrator.out" 2>/dev/null
  echo "=== jobs ==="
  for entry in "${JOBS[@]}"; do
    IFS='|' read -r st gpu tag config final <<< "$entry"
    local rc state
    rc=$(cat "$LOG_DIR/${tag}.rc" 2>/dev/null || echo -)
    if [[ -f "$final" ]]; then state="done"; elif [[ "$rc" != "-" ]]; then state="exited rc=$rc"; else state="pending/running"; fi
    printf '%-34s stage=%s gpu=%s %s\n' "$tag" "$st" "$gpu" "$state"
  done
  echo "=== gpu ==="
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
}

case "${1:-run}" in
  smoke) smoke ;;
  orchestrate) orchestrate ;;
  followup) shift; followup "$@" ;;
  start_now) shift; start_now "$@" ;;
  status) status ;;
  run)
    setsid nohup bash "$0" orchestrate > "$LOG_DIR/orchestrator.out" 2>&1 &
    echo $! > "$LOG_DIR/orchestrator.pid"
    log "queue started pid=$(cat "$LOG_DIR/orchestrator.pid") log=$LOG_DIR/orchestrator.out"
    ;;
  *) echo "usage: $0 [smoke|run|status]" >&2; exit 2 ;;
esac
