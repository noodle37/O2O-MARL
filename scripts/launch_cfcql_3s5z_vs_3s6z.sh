#!/usr/bin/env bash
# Launch the two CFCQL arms on SMAC 3s5z_vs_3s6z (OG-MARL core, Medium split).
#
#   arm A  CFCQL (no skill discovery)      configs/cfcql_3s5z_vs_3s6z.yaml
#   arm B  CFCQL + SAGE skill discovery    configs/sage_cfcql_3s5z_vs_3s6z.yaml
#
# Everything runs under nohup.  The dataset download comes first and is
# restartable: the fetcher keeps every fetched block on disk, so an
# interrupted download continues from where it stopped instead of starting
# over.  Both trainings are restartable too: the offline phase keeps a resume
# state (weights, optimizer, step counter, RNG) and the online phase keeps its
# own, so re-running this script continues an interrupted run in place.
#
# Steps: offline t_max 10,000,000 (about ten passes over the 996,699-step
# Medium split), online t_max 1,000,000 env steps.
set -uo pipefail

cd "$(dirname "$0")/.."

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
MAP="${MAP:-3s5z_vs_3s6z}"
SPLIT="${SPLIT:-Medium}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
LOG_DIR="${LOG_DIR:-logs/cfcql_3s5z_vs_3s6z}"
DATA_WAIT_SECONDS="${DATA_WAIT_SECONDS:-43200}"
mkdir -p "$LOG_DIR"

VAULT="vaults/og_marl/smac_v1/${MAP}.vlt/${SPLIT}"
FETCH_LOG="$LOG_DIR/fetch_${MAP}_${SPLIT}.out"

log() { echo "[$(date '+%F %T')] $*"; }

# ------------------------------------------------------------------- map file
MAP_FILE="${SC2PATH}/Maps/SMAC_Maps/${MAP}.SC2Map"
if [[ -f "$MAP_FILE" ]]; then
  log "map present: $MAP_FILE"
else
  log "FATAL: map file missing: $MAP_FILE"
  exit 2
fi

# ------------------------------------------------------------------- dataset
if [[ -f "$VAULT/metadata.json" ]]; then
  log "dataset already present: $VAULT"
else
  log "starting dataset fetch (resumable) -> $FETCH_LOG"
  nohup "$PY" scripts/fetch_ogmarl_split.py "$MAP" "$SPLIT" >> "$FETCH_LOG" 2>&1 &
  FETCH_PID=$!
  echo "$FETCH_PID" > "$LOG_DIR/fetch.pid"
  log "fetch pid $FETCH_PID"
fi

waited=0
while [[ ! -f "$VAULT/metadata.json" ]]; do
  if [[ -f "$LOG_DIR/fetch.pid" ]]; then
    fetch_pid=$(cat "$LOG_DIR/fetch.pid")
    if ! kill -0 "$fetch_pid" 2>/dev/null; then
      log "FATAL: fetch process $fetch_pid exited before $VAULT was ready."
      log "       Re-run this script to resume the download."
      exit 3
    fi
  fi
  if [[ $waited -ge $DATA_WAIT_SECONDS ]]; then
    log "FATAL: dataset not ready after ${waited}s"
    exit 3
  fi
  sleep 20
  waited=$((waited + 20))
done
log "dataset ready: $VAULT"

# ------------------------------------------------------------------- the arms
launch_arm() {
  local tag="$1" gpu="$2" config="$3" ckpt_dir="$4" offline_final="$5" online_final="$6"
  local out="$LOG_DIR/${tag}.out"
  local pid_file="$LOG_DIR/${tag}.pid"
  if [[ -f "$ckpt_dir/$online_final" ]]; then
    log "[$tag] already finished: $ckpt_dir/$online_final"
    return 0
  fi
  if [[ -f "$ckpt_dir/$offline_final" && -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    log "[$tag] already running (pid $(cat "$pid_file"))"
    return 0
  fi
  local cmd="$PY train.py --config $config phase=offline && $PY train.py --config $config phase=online"
  setsid nohup env CUDA_VISIBLE_DEVICES="$gpu" bash -c "$cmd" > "$out" 2>&1 &
  local pid=$!
  echo "$pid" > "$pid_file"
  log "[$tag] started gpu=$gpu pid=$pid log=$out"
}

launch_arm "cfcql_3s5z_vs_3s6z" "$GPU_A" "configs/cfcql_3s5z_vs_3s6z.yaml" \
  "checkpoints/cfcql_3s5z_vs_3s6z/seed1" "ovmse_paper_seed1.pt" "ovmse_paper_online_full_td_seed1.pt"

launch_arm "sage_cfcql_3s5z_vs_3s6z" "$GPU_B" "configs/sage_cfcql_3s5z_vs_3s6z.yaml" \
  "checkpoints/sage_cfcql_3s5z_vs_3s6z/seed1" "sage_seed1.pt" "sage_online_seed1.pt"

log "logs:   $LOG_DIR/{cfcql_3s5z_vs_3s6z,sage_cfcql_3s5z_vs_3s6z}.out"
log "status: tail -f $LOG_DIR/*.out"
