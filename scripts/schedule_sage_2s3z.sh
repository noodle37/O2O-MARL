#!/usr/bin/env bash
set -euo pipefail

PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ROOT="/home/jxy/O2O-MARL"
cd "$ROOT"

FINAL="checkpoints/sage_2s3z/seed1/sage_online_seed1.pt"
STATE="logs/sage/sage_2s3z_seed1.queue_launched"
LOCK="logs/sage/sage_2s3z_seed1.queue.lock"
TRAIN_LOG="logs/sage/sage_2s3z_seed1.out"
mkdir -p logs/sage

remove_schedule() {
  local entries
  entries="$(crontab -l 2>/dev/null || true)"
  printf '%s\n' "$entries" | awk '!/SAGE-2S3Z-QUEUE/' | crontab -
}

exec 9>"$LOCK"
flock -n 9 || exit 0

if [[ -f "$FINAL" || -f "$STATE" ]]; then
  remove_schedule
  exit 0
fi

if pgrep -f '^/home/jxy/miniconda3/envs/marlr/bin/python train\.py --config configs/sage_2s3z\.yaml phase=(offline|online)$' >/dev/null; then
  printf 'pid=existing time=%s\n' "$(date '+%F %T')" > "$STATE"
  remove_schedule
  exit 0
fi

if pgrep -f '^bash scripts/launch_sage\.sh$' >/dev/null || \
   pgrep -f '^/home/jxy/miniconda3/envs/marlr/bin/python train\.py --config configs/sage_(5m_vs_6m|6h_vs_8z)\.yaml phase=(offline|online)$' >/dev/null; then
  exit 0
fi

nohup bash "$ROOT/scripts/run_sage_2s3z.sh" >> "$ROOT/$TRAIN_LOG" 2>&1 < /dev/null 9>&- &
pid=$!
printf 'pid=%s time=%s\n' "$pid" "$(date '+%F %T')" > "$STATE"
echo "$pid" > logs/sage/sage_2s3z_seed1.pid
echo "[queued-start] $(date '+%F %T') tag=sage_2s3z_seed1 pid=$pid gpu=0"
remove_schedule
