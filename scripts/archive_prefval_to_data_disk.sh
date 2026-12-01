#!/bin/bash
# Copy the finished offline-preference experiment onto the data disk.
#
# The data disk is a separate filesystem (/dev/sdb1 mounted at /data, 15T with
# about 14T free) and is mounted from /etc/fstab, so it survives a reboot.
# /data/jxy already exists and holds the models that were moved there before,
# so /data/jxy/prefval follows the same convention.
#
# The collection itself keeps writing to the working disk, because the
# collector holds its output files open and the summary script reads them
# from there.  Only a copy is made, and only once both the collection and the
# summary are finished.
#
# Usage:
#   nohup bash scripts/archive_prefval_to_data_disk.sh > logs/prefval/archive.log 2>&1 &
set -uo pipefail

cd "$(dirname "$0")/.."

DEST=/data/jxy/prefval
LOGS=logs/prefval
POLL_SECONDS="${POLL_SECONDS:-120}"

log() { echo "=== [$(date '+%F %T')] $* ==="; }

log "waiting for the collection to finish"
while ps -eo args | grep -q "[r]un_prefval.py"; do
    sleep "$POLL_SECONDS"
done

log "the collection is done; waiting for the summary"
while [ ! -f "$LOGS/summary.md" ] || [ ! -f "$LOGS/stages.md" ]; do
    sleep "$POLL_SECONDS"
done

# Give the analysis a moment to finish writing the two files.
sleep 60

log "copying the results to $DEST"
mkdir -p "$DEST"
cp -a checkpoints/prefval "$DEST/" || { log "copying the raw data failed"; exit 1; }
cp -a "$LOGS" "$DEST/logs" || { log "copying the logs failed"; exit 1; }
mkdir -p "$DEST/reports"
cp -a documentation/experiment_reports/offline_preference_teammate_validity_plan.md \
      documentation/experiment_reports/prefval_sampling_decision.md \
      "$DEST/reports/" || { log "copying the reports failed"; exit 1; }

log "archived to $DEST"
du -sh "$DEST"/* 2>/dev/null
df -h /data | tail -1
log "done"
