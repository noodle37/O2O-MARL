#!/usr/bin/env bash
# Wait for the shards, fill in whatever is missing, then merge and analyse.
#
# Meant to be started detached (setsid nohup ... &).  It keeps running after
# the terminal is closed: it waits for each shard, restarts a shard that died
# without producing output, and writes the report once both shards are there.
#
#   bash scripts/finish_teammate_condition_flip.sh
set -uo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="/home/jxy/miniconda3/envs/multiAgentRL/bin/python"
N_SHARDS="${N_SHARDS:-2}"
WORKERS="${WORKERS:-48}"
SEEDS="${SEEDS:-64}"
WAVES="${WAVES:-greedy,epsgreedy}"
FRACTIONS="${FRACTIONS:-0.2,0.4,0.6,0.8}"
EPS_REPS="${EPS_REPS:-2}"
ARCHIVE="${ARCHIVE:-logs/tcf_archive.json}"

shard_running() {
    # Only the python worker counts: the shell that launched it keeps the
    # command line in its own cmdline and would otherwise look alive forever.
    pgrep -f "python.*probe_teammate_condition_flip.py --shard $1/$N_SHARDS" >/dev/null 2>&1
}

for i in $(seq 0 $((N_SHARDS - 1))); do
    OUT="logs/tcf_shard${i}.json"
    LOG="logs/tcf_shard${i}.log"
    while shard_running "$i"; do sleep 20; done
    if [ ! -s "$OUT" ]; then
        echo "[pipeline] shard ${i} 没有产出，重新跑"
        CUDA_VISIBLE_DEVICES="${i}" nohup "$PY" scripts/probe_teammate_condition_flip.py \
            --shard "${i}/${N_SHARDS}" --n-seeds "$SEEDS" --waves "$WAVES" \
            --fractions "$FRACTIONS" --eps-reps "$EPS_REPS" --workers "$WORKERS" \
            --archive-in "$ARCHIVE" --out "$OUT" >> "$LOG" 2>&1 &
        while shard_running "$i"; do sleep 20; done
    fi
    echo "[pipeline] shard ${i} 完成: ${OUT}"
done

INPUTS=()
for i in $(seq 0 $((N_SHARDS - 1))); do
    [ -s "logs/tcf_shard${i}.json" ] && INPUTS+=(--in "logs/tcf_shard${i}.json")
done
"$PY" scripts/analyze_teammate_condition_flip.py \
    "${INPUTS[@]}" \
    --out-md logs/tcf_report.md --out-json logs/tcf_summary.json
echo "[pipeline] 全部完成"
