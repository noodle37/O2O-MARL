#!/usr/bin/env bash
# Experiment 2 on GPU 4: the four-condition branch games, first with the
# exploration-noise continuation (8 repetitions per condition) and then the
# eps = 0 control (one observation per condition, since without noise the
# repetitions would be identical).
set -u
cd /home/jxy/O2O-MARL
export CUDA_VISIBLE_DEVICES=4
export SC2PATH=/home/jxy/StarCraftII
PY=/home/jxy/miniconda3/envs/o2o-marl/bin/python

mkdir -p logs/pairing_branch

$PY scripts/run_pairing_branch.py \
  --config configs/ovmse_online_3s_vs_5z.yaml \
  --ckpt checkpoints/cfcql_offline_3s_vs_5z/seed1/ovmse_paper_seed1_best.pt \
  --pair 0,1 --n-states 96 --states-per-episode 2 --reps 8 --workers 8 \
  --eps 0.05 --out logs/pairing_branch/raw.jsonl \
  > logs/pairing_branch/run_noise.out 2>&1
echo "noise run exit=$?" >> logs/pairing_branch/queue.log

$PY scripts/analyze_pairing_branch.py \
  --raw logs/pairing_branch/raw.jsonl --out logs/pairing_branch \
  > logs/pairing_branch/analysis_noise.out 2>&1
echo "noise analysis exit=$?" >> logs/pairing_branch/queue.log

$PY scripts/run_pairing_branch.py \
  --config configs/ovmse_online_3s_vs_5z.yaml \
  --ckpt checkpoints/cfcql_offline_3s_vs_5z/seed1/ovmse_paper_seed1_best.pt \
  --pair 0,1 --n-states 96 --states-per-episode 2 --reps 1 --workers 8 \
  --eps 0.0 --out logs/pairing_branch_eps0/raw.jsonl \
  > logs/pairing_branch_eps0/run_eps0.out 2>&1
echo "eps0 run exit=$?" >> logs/pairing_branch/queue.log

$PY scripts/analyze_pairing_branch.py \
  --raw logs/pairing_branch_eps0/raw.jsonl --out logs/pairing_branch_eps0 \
  > logs/pairing_branch_eps0/analysis_eps0.out 2>&1
echo "eps0 analysis exit=$?" >> logs/pairing_branch/queue.log

echo "queue finished $(date)" >> logs/pairing_branch/queue.log
