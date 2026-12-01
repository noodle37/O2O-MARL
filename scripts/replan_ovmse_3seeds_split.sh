#!/usr/bin/env bash
# Re-plan the ovmse_6h_vs_8z 3-seed run across the two cards of this box.
#
# WHY THIS EXISTS
#   scripts/launch_ovmse_6h_vs_8z_3seeds.sh is strictly serial and hard-codes
#   SEEDS="1 2 3" on a single GPU.  A seed that is still queued therefore cannot
#   be moved onto the second card without re-planning the queue: if the serial
#   launcher is left running, it will start seed 2 on GPU 0 by itself as soon as
#   seed 1 finishes, and two concurrent seed-2 offline runs would write the same
#   checkpoint directory and need 2 x ~6.2 GB of VRAM on one 11 GB card.
#
# THE RE-PLAN
#   GPU 1 : seed 2 (offline -> online -> eval640)  <- the queued job moved here
#   GPU 0 : seed 1 (the in-flight online run, then its eval640) then seed 3
#
#   The serial launcher must be killed (SIGKILL, that PID only -- not the process
#   group, so the running seed-1 online process survives as an orphan) BEFORE
#   this script is started.
#
# USAGE
#   kill -9 <serial_launcher_pid>
#   setsid nohup bash scripts/replan_ovmse_3seeds_split.sh <seed1_online_pid> \
#     > logs/ovmse_6h_vs_8z_3seeds_20261106/replan.log 2>&1 < /dev/null &
set -uo pipefail

cd "$(dirname "$0")/.."

SEED1_ONLINE_PID="${1:?usage: replan_ovmse_3seeds_split.sh <seed1_online_pid>}"

ROOT=checkpoints/ovmse_6h_vs_8z_3seeds_20261106
LOGS=logs/ovmse_6h_vs_8z_3seeds_20261106
LAUNCHER=scripts/launch_ovmse_6h_vs_8z_3seeds.sh
SEED1_ONLINE_CKPT="$ROOT/seed1/online/ovmse_paper_online_ovmse_seed1.pt"

mkdir -p "$ROOT" "$LOGS"

log() { echo "=== [$(date '+%F %T')] $*" | tee -a "$ROOT/replan.log"; }

log "re-plan: GPU 1 <- seed 2, GPU 0 <- seed 1 (eval640) then seed 3"
log "in-flight seed 1 online process: pid $SEED1_ONLINE_PID"

# ------------------------------------------------------------------- GPU 1
# seed 2 is the queued job moved off GPU 0.  Same ROOT/LOGS, so its checkpoints
# land next to seed 1's and seed 3's and the aggregate stays in one place.
setsid nohup env SEEDS="2" GPU=1 ROOT="$ROOT" LOGS="$LOGS" \
  bash "$LAUNCHER" > "$LOGS/launcher_gpu1_seed2.log" 2>&1 < /dev/null &
GPU1_PID=$!
log "GPU 1 chain (seed 2) launched, pid $GPU1_PID"

# ------------------------------------------------------------------- GPU 0
# Wait for the orphaned seed-1 online run to finish before GPU 0 is touched
# again: while it is still running the seed-1 online marker does not exist yet,
# so the new launcher would start a SECOND seed-1 online process on the same
# card, writing to the same checkpoint directory.
while [[ -d "/proc/$SEED1_ONLINE_PID" ]]; do sleep 20; done
log "seed 1 online process $SEED1_ONLINE_PID exited"

if [[ -f "$SEED1_ONLINE_CKPT" ]]; then
  printf '{"tag":"seed1_online","phase":"online","end":"%s","exit":0,"note":"orphaned from the original serial launcher, finished on its own"}\n' \
    "$(date -Iseconds)" >> "$ROOT/job_status.jsonl"
  log "seed 1 online checkpoint present -> new launcher skips it and runs eval640"
else
  log "WARNING: seed 1 online checkpoint missing -> new launcher re-runs seed 1 online"
fi

# seed 1 (eval640 only, offline+online are skipped via their markers) then
# seed 3 (full chain), still strictly serial on GPU 0.
SEEDS="1 3" GPU=0 ROOT="$ROOT" LOGS="$LOGS" \
  bash "$LAUNCHER" >> "$LOGS/launcher_gpu0_seed13.log" 2>&1
rc=$?
log "GPU 0 chain (seeds 1 3) finished, rc=$rc"
exit $rc
