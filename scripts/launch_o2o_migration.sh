#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${1:-logs/o2o_migration}"
DARE_GPU="${DARE_GPU:-2}"
MAPEX_GPU="${MAPEX_GPU:-3}"
ENOTO_GPU="${ENOTO_GPU:-1}"
mkdir -p "$OUT"

launch() {
    local algo="$1"
    local gpu="$2"
    local log="$OUT/${algo}_gpu${gpu}.out"
    local pidfile="$OUT/${algo}_gpu${gpu}.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "$algo already running as PID $(cat "$pidfile")"
        return 0
    fi
    nohup bash scripts/run_o2o_migration_chain.sh "$algo" "$gpu" > "$log" 2>&1 &
    local pid=$!
    echo "$pid" > "$pidfile"
    echo "$algo GPU=$gpu PID=$pid log=$log"
}

launch dare_cql "$DARE_GPU"
launch mapex "$MAPEX_GPU"
launch enoto "$ENOTO_GPU"
