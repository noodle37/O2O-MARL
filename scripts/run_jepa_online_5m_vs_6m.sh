#!/usr/bin/env bash
set -uo pipefail
cd /home/jxy/O2O-MARL
export SC2PATH=/home/jxy/StarCraftII
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/jxy/miniconda3/envs/marlr/bin/python
CK=checkpoints/jepa_10m/5m_vs_6m/seed1/offline
ON=checkpoints/jepa_10m/5m_vs_6m/seed1/online
LG=logs/jepa_10m/5m_vs_6m
mkdir -p "$ON" "$LG"
CUDA_VISIBLE_DEVICES=0 "$PY" train.py --config configs/jepa_online_5m_vs_6m.yaml \
  phase=online seed=1 t_max=3000000 \
  checkpoint_path="$CK/ovmse_paper_seed1.pt" \
  jepa.checkpoint_path="$CK/jepa_offline_seed1.pt" \
  checkpoint_dir="$ON" \
  log_path="$LG/online.jsonl" \
  > "$LG/online.out" 2>&1
rc=$?
echo "$rc" > "$LG/online.rc"
echo "[$(date '+%F %T')] [online 5m_vs_6m] exit rc=$rc" >> logs/jepa_10m/orchestrator.out
exit $rc
