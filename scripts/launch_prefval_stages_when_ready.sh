#!/bin/bash
# Run the online-stage comparison of 5m_vs_6m once the formal collections have
# drained.
#
# The stage comparison asks how the answer moves as the teammates move further
# away: the same measurement is repeated, but the "current team" is taken from
# an earlier point of the very same online run.  It is the only place where
# degrees of change may be compared, because it is the same map, the same
# recipe and the same training trajectory.
#
# It waits for the two formal collections to finish, because every rollout
# needs a StarCraft II instance of its own and two jobs of 96 workers each
# (192 in total) already drove the machine into swapping and made StarCraft II
# crash.
#
# The number of seeds per condition (96) and the stages themselves were fixed
# before the formal collection started; see
# documentation/experiment_reports/prefval_sampling_decision.md.
#
# Usage:
#   nohup bash scripts/launch_prefval_stages_when_ready.sh > logs/prefval/stages_wait.log 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4

# Fewer workers than the formal collections use: the 6h_vs_8z collection is
# waiting for its online arms and will start as soon as there is room, and the
# two together have to stay inside the budget of 160 StarCraft II instances.
WORKERS="${WORKERS:-80}"
STAGE_SEEDS="${STAGE_SEEDS:-96}"
POLL_SECONDS="${POLL_SECONDS:-120}"

log() { echo "=== [$(date '+%F %T')] $* ==="; }

running() {
    # The formal collection phases that have to be done first.
    ps -eo args | grep -q "[l]aunch_prefval.sh main5m" && return 0
    ps -eo args | grep -q "[l]aunch_prefval.sh main2s3z" && return 0
    return 1
}

log "waiting for the formal collections (workers=$WORKERS seeds=$STAGE_SEEDS)"
while running; do
    log "a formal collection is still running; waiting"
    bash scripts/clean_sc2_tmpdirs.sh
    sleep "$POLL_SECONDS"
done

log "the formal collections are done; starting the stage comparison"
WORKERS="$WORKERS" STAGE_SEEDS="$STAGE_SEEDS" bash scripts/launch_prefval.sh stages
log "stage comparison finished rc=$?"
