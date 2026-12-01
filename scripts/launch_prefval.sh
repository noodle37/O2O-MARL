#!/bin/bash
# Driver for the offline-preference validity experiment.
#
# The experiment asks whether the action preference an agent learned offline
# still helps the current team once the teammates have moved on.  Every branch
# re-runs an episode from a seed, so the whole thing is dominated by starting
# StarCraft II again; the number of parallel workers is therefore the knob
# that decides how long it takes.
#
# The number of seeds and the number of branches per moment were fixed before
# the formal collection started; see
# documentation/experiment_reports/prefval_sampling_decision.md.
#
# Phases:
#   main5m    5m_vs_6m, both arms
#   main2s3z  2s3z, both arms
#   main6h    6h_vs_8z, both arms (needs the online arms trained first)
#   stages    5m_vs_6m at every online stage, which shows how the answer moves
#             as the teammates move further away
#
# Usage:
#   bash scripts/launch_prefval.sh main5m
#   nohup bash scripts/launch_prefval.sh main5m > logs/prefval/main5m.log 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

PY=/home/jxy/miniconda3/envs/multiAgentRL/bin/python
LOGS=logs/prefval
ROOT=checkpoints/prefval
WORKERS="${WORKERS:-96}"
SEEDS="${SEEDS:-192}"
STAGE_SEEDS="${STAGE_SEEDS:-96}"
SEED_BASE="${SEED_BASE:-20000}"
BRANCH_SET="${BRANCH_SET:-full}"
FRACTIONS="${FRACTIONS:-0.2,0.4,0.6,0.8}"

mkdir -p "$LOGS" "$ROOT"

log() { echo "=== [$(date '+%F %T')] $* ==="; }

cleanup() {
    ps -eo pid,ppid,args | grep "[/]home/jxy/StarCraftII" | awk '$2==1 {print $1}' \
        | xargs -r kill -9 2>/dev/null
}
trap cleanup EXIT

run_one() {
    local map="$1" arm="$2" version="$3" seeds="$4" tag="$5"
    log "map=$map arm=$arm version=$version seeds=$seeds workers=$WORKERS"
    "$PY" scripts/run_prefval.py \
        --map "$map" --arm "$arm" --version "$version" \
        --seeds "$seeds" --seed-base "$SEED_BASE" \
        --workers "$WORKERS" --branch-set "$BRANCH_SET" \
        --fractions "$FRACTIONS" \
        --out "$ROOT/$tag" > "$LOGS/${tag}.log" 2>&1
    log "map=$map arm=$arm version=$version done rc=$?"
    return 0
}

PHASE="${1:-main5m}"
shift || true

case "$PHASE" in
main5m)
    for arm in ovmse pure_online; do
        run_one "5m_vs_6m" "$arm" final "$SEEDS" "main_5m_vs_6m_${arm}"
    done
    ;;
main2s3z)
    for arm in ovmse pure_online; do
        run_one "2s3z" "$arm" final "$SEEDS" "main_2s3z_${arm}"
    done
    ;;
main6h)
    for arm in ovmse pure_online; do
        run_one "6h_vs_8z" "$arm" final "$SEEDS" "main_6h_vs_8z_${arm}"
    done
    ;;
stages)
    for arm in ovmse pure_online; do
        # t3000000 is not repeated here: it is the very checkpoint the
        # "final" condition uses (the two files pick the same greedy action in
        # 100% of 2000 observations), and that condition was measured with
        # twice as many seeds.  So the stage curve has ten points -- five
        # stages in each of the two arms -- which is what the sampling
        # decision recorded.
        for version in t500000 t1000000 t1500000 t2000000 t2500000; do
            run_one "5m_vs_6m" "$arm" "$version" "$STAGE_SEEDS" \
                "stage_5m_vs_6m_${arm}_${version}"
        done
    done
    ;;
all)
    bash "$0" main5m
    bash "$0" main2s3z
    bash "$0" main6h
    ;;
*)
    log "unknown phase: $PHASE"
    exit 2
    ;;
esac

log "phase $PHASE finished"
