#!/usr/bin/env bash
# Wait until both 3s5z_vs_3s6z arms finish their online phase (or one dies).
cd /home/jxy/O2O-MARL
LOG=logs/cfcql_3s5z_vs_3s6z
A="$LOG/cfcql_3s5z_vs_3s6z.out"
B="$LOG/sage_cfcql_3s5z_vs_3s6z.out"
FA=checkpoints/cfcql_3s5z_vs_3s6z/seed1/ovmse_paper_online_full_td_seed1.pt
FB=checkpoints/sage_cfcql_3s5z_vs_3s6z/seed1/sage_online_seed1.pt
for i in $(seq 1 720); do
  [[ -f "$FA" && -f "$FB" ]] && { echo "BOTH_ONLINE_DONE"; break; }
  ta=$(grep -c "Traceback" "$A" 2>/dev/null | head -1); ta=${ta:-0}
  tb=$(grep -c "Traceback" "$B" 2>/dev/null | head -1); tb=${tb:-0}
  [[ "$ta" -gt 0 || "$tb" -gt 0 ]] && { echo "TRACEBACK_DETECTED"; break; }
  sleep 20
done
echo "=== offline completion ==="
grep -h "Offline complete" "$A" 2>/dev/null | tail -1
grep -h "offline complete" "$B" 2>/dev/null | tail -1
echo "=== arm A online ==="
grep -o 'evaluation/training_steps=[0-9.]*' "$A" 2>/dev/null | tail -1
tail -2 "$A" 2>/dev/null | cut -c1-200
echo "=== arm B online ==="
grep -o 'evaluation/training_steps=[0-9.]*' "$B" 2>/dev/null | tail -1
tail -2 "$B" 2>/dev/null | cut -c1-200
echo "=== gpu ==="; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
