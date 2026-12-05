#!/usr/bin/env bash
# Wait until both arms are training (or one dies), then print a status summary.
cd /home/jxy/O2O-MARL
LOG=logs/cfcql_3s5z_vs_3s6z
A="$LOG/cfcql_3s5z_vs_3s6z.out"
B="$LOG/sage_cfcql_3s5z_vs_3s6z.out"
count() { grep -c "Traceback" "$1" 2>/dev/null | head -1 || true; }
for i in $(seq 1 200); do
  a=0; b=0
  [[ -f "$A" ]] && grep -q "offline t_env=" "$A" 2>/dev/null && a=1
  [[ -f "$B" ]] && grep -q "offline t_env=" "$B" 2>/dev/null && b=1
  ta=$(grep -c "Traceback" "$A" 2>/dev/null | head -1); ta=${ta:-0}
  tb=$(grep -c "Traceback" "$B" 2>/dev/null | head -1); tb=${tb:-0}
  if [[ "$a" == "1" && "$b" == "1" ]]; then echo "BOTH_ARMS_TRAINING"; break; fi
  if [[ "$ta" -gt 0 || "$tb" -gt 0 ]]; then echo "TRACEBACK_DETECTED"; break; fi
  sleep 30
done
echo "=== launcher ==="; tail -4 "$LOG/launcher.out"
echo "=== fetch ==="; tail -2 "$LOG/fetch_3s5z_vs_3s6z_Medium.out"
echo "=== arm A (cfcql) ==="; tail -3 "$A" 2>/dev/null | cut -c1-240
echo "=== arm B (sage) ==="; tail -3 "$B" 2>/dev/null | cut -c1-240
echo "=== gpu ==="; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
