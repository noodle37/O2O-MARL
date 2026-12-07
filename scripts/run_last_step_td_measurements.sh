#!/usr/bin/env bash
# Last-step TD measurements for every (map, arm) pair that has a checkpoint.
set -u
cd /home/jxy/O2O-MARL
PY=/home/jxy/miniconda3/envs/marlr/bin/python
EP=${EP:-32}
ROWS=${ROWS:-32}
DEV=${DEV:-cuda:0}
run() {
  echo "=== $1"
  PYTHONPATH=. "$PY" scripts/measure_last_step_td.py --episodes "$EP" --offline-rows "$ROWS" \
    --device "$DEV" --tag "$1" "${@:2}" 2>&1 | grep -v -E 'WARNING|CloseHandler|ResponseThread|RequestQuit|Closing Application|DataHandler|disconnected|launch phase|Game has started|stable ids|ResponseJoinGame|Configure:|Launching next game'
}
run ovmse_3s_vs_5z --config configs/ovmse_online_3s_vs_5z.yaml \
  --ckpt checkpoints/ovmse_online_3s_vs_5z/seed1/online_seed1_last.pt --arm ovmse
run globalkl_5m_vs_6m --config configs/sage_val_global_5m_vs_6m.yaml \
  --ckpt checkpoints/sage_val_global_5m_vs_6m/seed1/sage_globalkl_online_seed1_best.pt \
  --arm variant --variant globalkl
run decouple_5m_vs_6m --config configs/sage_val_real_5m_vs_6m.yaml \
  --ckpt checkpoints/sage_val_real_5m_vs_6m/seed1/sage_decouple_online_seed1_best.pt \
  --arm variant --variant decouple
run globalkl_6h_vs_8z --config configs/sage_val_global_6h_vs_8z.yaml \
  --ckpt checkpoints/sage_val_global_6h_vs_8z/seed1/sage_globalkl_online_seed1_best.pt \
  --arm variant --variant globalkl
run decouple_6h_vs_8z --config configs/sage_val_real_6h_vs_8z.yaml \
  --ckpt checkpoints/sage_val_real_6h_vs_8z/seed1/sage_decouple_online_seed1_best.pt \
  --arm variant --variant decouple
run ovmse_6h_vs_8z --config configs/ovmse_6h_vs_8z_online.yaml \
  --ckpt checkpoints/ovmse_6h_vs_8z_3seeds_20261106/seed1/online/ovmse_paper_online_ovmse_seed1.pt \
  --arm ovmse
run sage_2s3z --config configs/sage_2s3z.yaml \
  --ckpt checkpoints/sage_2s3z/seed1/sage_online_seed1_best.pt --arm sage
echo ALL_DONE
