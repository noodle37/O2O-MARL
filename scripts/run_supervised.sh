#!/usr/bin/env bash
# Run one training command in its own session and reap leftover child processes.
#
# Usage:
#   scripts/run_supervised.sh <pidfile> <outfile> <rcfile> -- <command> [args...]
#
# The command runs in a fresh session/process group so that child SC2_x64
# processes stay in a known group.  After the command exits (including native
# crashes such as SIGSEGV where Python's atexit does not run), any process
# still alive in that group is terminated and the exit code is written to
# <rcfile>.  <pidfile> receives the training process PID (which is also its
# process-group and session id).
set -uo pipefail

if [ "$#" -lt 5 ]; then
  echo "usage: $0 <pidfile> <outfile> <rcfile> -- <command> [args...]" >&2
  exit 2
fi
pidfile="$1"
outfile="$2"
rcfile="$3"
shift 3
if [ "${1:-}" = "--" ]; then
  shift
fi

mkdir -p "$(dirname "$pidfile")" "$(dirname "$outfile")" "$(dirname "$rcfile")"
rm -f "$rcfile" "$pidfile"

setsid --wait bash -c '
  pid=$$
  printf "%s\n" "$pid" > "$1"
  printf "%s\n" "$pid" > "$2"
  shift 2
  exec "$@"
' _ "$pidfile" "$pidfile" "$@" > "$outfile" 2>&1 < /dev/null &
launcher=$!

wait "$launcher"
rc=$?
printf "%s\n" "$rc" > "$rcfile"

pgid=""
if [ -s "$pidfile" ]; then
  pgid="$(tr -d '[:space:]' < "$pidfile")"
fi
if [ -n "$pgid" ]; then
  group_pids() {
    ps -eo pid=,pgid=,sid= 2>/dev/null | awk -v g="$pgid" '$2==g || $3==g {print $1}'
  }
  pids="$(group_pids)"
  if [ -n "$pids" ]; then
    kill -TERM $pids 2>/dev/null || true
  fi
  for _ in 1 2 3 4 5; do
    pids="$(group_pids)"
    [ -z "$pids" ] && break
    sleep 1
  done
  pids="$(group_pids)"
  if [ -n "$pids" ]; then
    kill -KILL $pids 2>/dev/null || true
  fi
fi

exit "$rc"
