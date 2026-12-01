#!/usr/bin/env bash
# Run the calibrated team reuse (CTR) experiment on one GPU.
#
#   bash scripts/run_calib_5m_vs_6m.sh <gpu>
#
# Environment:
#   SEED          run seed, default 1
#   CONFIG        config path, default configs/calib_5m_vs_6m.yaml
#   N_INTERV     number of interventions, default from the config
#   STEPS         continuation-training budget in env steps, default from the config
#   NOHUP         set to 0 to run in the foreground instead of under nohup
#
# The run writes its summary and report into the config's checkpoint_dir and
# report_path, and its stdout into logs/calib/<map>.out.
set -uo pipefail

GPU="${1:-0}"
shift || true

MAP="${MAP:-5m_vs_6m}"
SEED="${SEED:-1}"
CONFIG="${CONFIG:-configs/calib_${MAP}.yaml}"
PYTHON="${PYTHON:-/home/jxy/miniconda3/envs/multiAgentRL/bin/python}"
LOG_DIR="${LOG_DIR:-logs/calib}"
OUT_DIR="${OUT_DIR:-checkpoints/calib_${MAP}/seed${SEED}}"
NOHUP="${NOHUP:-1}"

if [ ! -f "$CONFIG" ]; then
  echo "config '$CONFIG' not found" >&2
  exit 1
fi

cd /home/jxy/multiAgentRL
mkdir -p "$LOG_DIR" "$OUT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU"
export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export PYTHONPATH=/home/jxy/multiAgentRL
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONFAULTHANDLER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOG="${LOG_DIR}/${MAP}_seed${SEED}.out"
PID_FILE="${LOG_DIR}/${MAP}_seed${SEED}.pid"

OVERRIDES=(
  "seed=${SEED}"
  "checkpoint_dir=${OUT_DIR}"
  "log_path=${OUT_DIR}/calib.jsonl"
)
if [ -n "${N_INTERV:-}" ]; then
  OVERRIDES+=("calib.n_interventions=${N_INTERV}")
fi
if [ -n "${STEPS:-}" ]; then
  OVERRIDES+=("calib.continue_training.enabled=true" "calib.continue_training.steps=${STEPS}")
fi

echo "[calib] gpu=${GPU} map=${MAP} seed=${SEED} config=${CONFIG}"
echo "[calib] log=${LOG} out=${OUT_DIR}"

if [ "$NOHUP" = "1" ]; then
  nohup "$PYTHON" scripts/run_calib.py --config "$CONFIG" "${OVERRIDES[@]}" \
    > "$LOG" 2>&1 &
  pid=$!
  echo "$pid" > "$PID_FILE"
  echo "[calib] launched (pid ${pid}) -> ${LOG}"
else
  "$PYTHON" scripts/run_calib.py --config "$CONFIG" "${OVERRIDES[@]}" 2>&1 | tee "$LOG"
fi
