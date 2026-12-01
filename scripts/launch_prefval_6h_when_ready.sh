#!/bin/bash
# Start the 6h_vs_8z collection as soon as it is safe to do so.
#
# Two things have to line up before the collection may start:
#
#   1. Both online arms of 6h_vs_8z must have a checkpoint at the same training
#      step.  The two arms are compared against each other, so they have to
#      talk about the same "current team"; the final checkpoints are preferred,
#      and otherwise the largest training step that both arms have reached.
#      That step also has to be at least MIN_STAGE: the first stage the two
#      arms share (t500000) is still much closer to the offline team than the
#      team the other two maps are measured with, and measuring a team that
#      has barely moved answers a much weaker question.  The floor gives way
#      at DEADLINE, and the step actually used is written down afterwards.
#   2. The machine must have room.  Each rollout keeps one StarCraft II
#      process alive, and earlier on two jobs of 96 workers each drove the
#      machine into swapping and made StarCraft II crash.  So the collection
#      only starts while the number of running StarCraft II processes of this
#      account is small enough.
#
# Usage:
#   nohup bash scripts/launch_prefval_6h_when_ready.sh > logs/prefval/main6h_wait.log 2>&1 &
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
SEEDS="${SEEDS:-192}"
SEED_BASE="${SEED_BASE:-20000}"
POLL_SECONDS="${POLL_SECONDS:-120}"
# If the arms are still not at the final step by this time, the collection
# starts with the largest step both arms have reached.  Waiting for the full
# three million steps of the slower arm would push the whole experiment a day
# further back for a small gain in how trained the current team is.
DEADLINE="${DEADLINE:-2026-11-22 08:00:00}"
# The earliest stage the collection may use.  The point of the experiment is a
# team that has really moved on from the offline team, and the first stage
# both arms happen to share (t500000) is still much closer to the offline team
# than the team the other two maps are measured with.  This is a floor and not
# a promise: if the deadline passes first, the largest stage both arms have
# reached is used even when it is below the floor.
MIN_STAGE="${MIN_STAGE:-t2000000}"
# How many StarCraft II instances this account may run at the same time.  Two
# collections of 96 workers each (192 in total) drove the machine into
# swapping and made StarCraft II crash; 144 workers plus the dozen or so
# instances the two training arms hold were stable, so the ceiling is set a
# little below that.
SC2_TOTAL_BUDGET="${SC2_TOTAL_BUDGET:-156}"
MIN_WORKERS="${MIN_WORKERS:-48}"
MAX_WORKERS="${MAX_WORKERS:-112}"

OVMSE_DIR=checkpoints/prefval_6h_vs_8z/ovmse
PURE_DIR=checkpoints/prefval_6h_vs_8z/pure_online

log() { echo "=== [$(date '+%F %T')] $* ==="; }

# The training step a version name stands for.  "final" is the checkpoint
# that is written when the three million steps are done.
version_step() {
    case "${1:-}" in
        final) echo 3000000 ;;
        t*) echo "${1#t}" ;;
        *) echo 0 ;;
    esac
}

# The largest training step both arms have reached.  The final checkpoint
# (the full three million steps) counts as the last step.
common_step() {
    local best=""
    for step in 500000 1000000 1500000 2000000 2500000 3000000; do
        if [ -f "$OVMSE_DIR/periodic/ovm_diag_ckpt_t${step}.pt" ] &&
           [ -f "$PURE_DIR/periodic/ovm_diag_ckpt_t${step}.pt" ]; then
            best="t${step}"
        fi
    done
    if [ -f "$OVMSE_DIR/ovmse_paper_online_ovmse_seed1.pt" ] &&
       [ -f "$PURE_DIR/ovmse_paper_online_full_td_seed1.pt" ]; then
        echo "final"
    else
        echo "$best"
    fi
}

sc2_count() {
    ps -eo args | grep -c "[/]home/jxy/StarCraftII" || true
}

cleanup() {
    ps -eo pid,ppid,args | grep "[/]home/jxy/StarCraftII" | awk '$2==1 {print $1}' \
        | xargs -r kill -9 2>/dev/null
}
trap cleanup EXIT

log "waiting for the 6h_vs_8z online arms (seeds=$SEEDS, stage floor=$MIN_STAGE)"
ready_polls=0
version=""
while true; do
    version="$(common_step)"
    n_sc2="$(sc2_count)"
    now="$(date '+%F %T')"
    past_deadline=0
    if [[ "$now" > "$DEADLINE" ]]; then
        past_deadline=1
    fi
    # Two things have to hold at the same time: the stage both arms share has
    # to be at least the floor, and the machine has to have room for the
    # workers.  Both have to hold for several polls in a row (ten minutes).
    # When one job moves from one arm to the next there is a short gap in
    # which few StarCraft II processes are alive; starting in that gap would
    # put three jobs on the machine at once, which is what broke it before.
    stage_ok=0
    if [ -n "$version" ] &&
       [ "$(version_step "$version")" -ge "$(version_step "$MIN_STAGE")" ]; then
        stage_ok=1
    fi
    room_ok=0
    if [ "$((SC2_TOTAL_BUDGET - n_sc2))" -ge "$MIN_WORKERS" ]; then
        room_ok=1
    fi
    if [ "$stage_ok" -eq 1 ] && [ "$room_ok" -eq 1 ]; then
        ready_polls=$((ready_polls + 1))
    else
        ready_polls=0
    fi
    if [ "$ready_polls" -ge 5 ]; then
        log "both arms have '$version'; StarCraft II processes=$n_sc2, starting"
        break
    fi
    if [ -n "$version" ] && [ "$past_deadline" -eq 1 ]; then
        log "deadline reached; using '$version' even though the machine is busy"
        break
    fi
    log "not ready yet: common step='${version:-none}' (floor $MIN_STAGE) StarCraft II processes=$n_sc2 ready_polls=$ready_polls"
    bash scripts/clean_sc2_tmpdirs.sh
    sleep "$POLL_SECONDS"
done

# Take as much of the budget as the machine has to spare, but never more than
# the ceiling and never so little that the collection would crawl.
n_sc2="$(sc2_count)"
workers=$((SC2_TOTAL_BUDGET - n_sc2))
if [ "$workers" -gt "$MAX_WORKERS" ]; then workers="$MAX_WORKERS"; fi
if [ "$workers" -lt 24 ]; then workers=24; fi
log "6h_vs_8z collection with $workers workers (StarCraft II processes=$n_sc2, budget=$SC2_TOTAL_BUDGET)"

for arm in ovmse pure_online; do
    log "6h_vs_8z $arm version=$version seeds=$SEEDS workers=$workers"
    "$PY" scripts/run_prefval.py \
        --map 6h_vs_8z --arm "$arm" --version "$version" \
        --seeds "$SEEDS" --seed-base "$SEED_BASE" \
        --workers "$workers" --branch-set full \
        --fractions 0.2,0.4,0.6,0.8 \
        --out "$ROOT/main_6h_vs_8z_${arm}_${version}" \
        > "$LOGS/main_6h_vs_8z_${arm}.log" 2>&1
    log "6h_vs_8z $arm done rc=$?"
done

log "6h_vs_8z collection finished"
