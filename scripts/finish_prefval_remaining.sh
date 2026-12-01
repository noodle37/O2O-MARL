#!/bin/bash
# Pick up the part of the offline-preference experiment that never ran.
#
# Two driver scripts were edited while they were running.  Bash re-reads a
# script from disk as it executes, so after an edit it resumes at a byte offset
# that no longer matches the file and dies on a syntax error.  That killed the
# 6h_vs_8z queue right at the moment it decided to start, and it killed the
# stage queue after the pure_online stages, so those conditions were never
# collected.
#
# What is left:
#   * the online-stage comparison of 5m_vs_6m for the OVMSE arm
#     (t500000 .. t2500000).  The pure_online arm is already collected.
#   * the readouts, which come from scripts/launch_prefval_summary_when_ready.sh
#     unchanged, so the rules written down before the collection stay as they
#     are.
#
# This is a new file rather than an edit, and it is not edited while it runs.
#
# Usage:
#   nohup bash scripts/finish_prefval_remaining.sh > logs/prefval/remaining.log 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

PY=/home/jxy/miniconda3/envs/multiAgentRL/bin/python
LOGS=logs/prefval
ROOT=checkpoints/prefval
# The 6h_vs_8z collection runs with 96 workers at the same time, so the stage
# comparison takes what is left of the 144 StarCraft II instances that were
# measured to be stable (192 made StarCraft II crash).
WORKERS="${WORKERS:-48}"
STAGE_SEEDS="${STAGE_SEEDS:-96}"
SEED_BASE="${SEED_BASE:-20000}"
FRACTIONS="0.2,0.4,0.6,0.8"

log() { echo "=== [$(date '+%F %T')] $* ==="; }

# A condition counts as collected when its points file holds every seed.
condition_complete() {
    local dir="$1" points
    points="$(ls "$dir"/points_*.jsonl 2>/dev/null | head -1)"
    [ -n "$points" ] || return 1
    "$PY" - "$points" "$STAGE_SEEDS" <<'EOF'
import json, sys
path, want = sys.argv[1], int(sys.argv[2])
seeds = set()
with open(path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            seeds.add(json.loads(line).get("seed"))
        except Exception:
            pass
sys.exit(0 if len(seeds) >= want else 1)
EOF
}

# The pure_online stage collection that is still running has to finish first:
# it still holds 48 workers, and the 6h_vs_8z collection holds 96 more.
log "waiting for the running pure_online stage collection to finish"
while ps -eo args | grep -q "[r]un_prefval.py --map 5m_vs_6m --arm pure_online --version t2500000"; do
    bash scripts/clean_sc2_tmpdirs.sh
    sleep 120
done
log "the running stage collection is done"

for version in t500000 t1000000 t1500000 t2000000 t2500000; do
    out="$ROOT/stage_5m_vs_6m_ovmse_${version}"
    if condition_complete "$out"; then
        log "5m_vs_6m ovmse $version is already collected; skipping"
        continue
    fi
    log "collecting 5m_vs_6m ovmse $version (seeds=$STAGE_SEEDS workers=$WORKERS)"
    "$PY" scripts/run_prefval.py \
        --map 5m_vs_6m --arm ovmse --version "$version" \
        --seeds "$STAGE_SEEDS" --seed-base "$SEED_BASE" \
        --workers "$WORKERS" --branch-set full \
        --fractions "$FRACTIONS" \
        --out "$out" > "$LOGS/stage_5m_vs_6m_ovmse_${version}.log" 2>&1
    log "5m_vs_6m ovmse $version done rc=$?"
done

log "the stage comparison is complete; producing the readouts"
bash scripts/launch_prefval_summary_when_ready.sh
log "readouts finished rc=$?"
