#!/bin/bash
# Pilot of the offline-preference validity experiment.
#
# The pilot has two jobs: find out how often the offline and the online policy
# choose different actions (that decides how many moments are worth
# measuring), and find out how large the spread of the difference between two
# choices is (that decides how many moments are needed).
#
# It runs only the contrast the pilot needs, so it is much cheaper than the
# full measurement.
set -uo pipefail
cd "$(dirname "$0")/.."
export SC2PATH=/home/jxy/StarCraftII TMPDIR=/tmp PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=/home/jxy/miniconda3/envs/multiAgentRL/bin/python
SEEDS="${PILOT_SEEDS:-32}"
WORKERS="${WORKERS:-72}"
MAPS="${PILOT_MAPS:-5m_vs_6m 2s3z}"
mkdir -p logs/prefval checkpoints/prefval

cleanup() {
    ps -eo pid,ppid,args | grep "[/]home/jxy/StarCraftII" | awk '$2==1 {print $1}' \
        | xargs -r kill -9 2>/dev/null
}
trap cleanup EXIT

for map in $MAPS; do
    for arm in ovmse pure_online; do
        echo "=== [$(date '+%F %T')] pilot $map $arm seeds=$SEEDS workers=$WORKERS ==="
        $PY scripts/run_prefval.py --map "$map" --arm "$arm" --version final \
            --seeds "$SEEDS" --seed-base 30000 --workers "$WORKERS" \
            --branch-set primary \
            --out "checkpoints/prefval/pilot_${map}_${arm}" \
            > "logs/prefval/pilot_${map}_${arm}.log" 2>&1
        echo "=== [$(date '+%F %T')] pilot $map $arm rc=$? ==="
    done
done
echo "=== [$(date '+%F %T')] pilot finished ==="
