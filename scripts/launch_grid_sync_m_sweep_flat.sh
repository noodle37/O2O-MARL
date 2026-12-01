#!/usr/bin/env bash
# Copyright 2023 InstaDeep Ltd. All rights reserved.
#
# Online arms of the Controlled Beacon M-sweep with the exploration schedule
# scaled to a *short* online budget.
#
# Why this is a separate launcher:
#
#   scripts/launch_grid_sync_m_sweep.sh runs the online phase with the repo's
#   default epsilon ramp (1.0 -> 0.05 over 40 updates, because the grid_sync
#   online budget is only 60 updates).  With eps/N epsilon-greedy and no
#   sequential exploration, an M=1 agent acts *randomly* for the first ~20
#   updates, i.e. a third of the online budget is spent on states the offline
#   prior never saw.  The OVM target is max(frozen offline Q, TD target), so
#   the frozen Q's off-manifold peaks (see scripts/probe_q_surface.py) enter
#   the live Q and the prior is destroyed before the budget is spent.
#
#   The repo's own OVMSE protocol does not have that problem: eps decays over
#   100k environment steps out of a 3M-step online phase, i.e. ~0.4% of the
#   phase.  Scaled to a 60-update budget that is far below one update, so the
#   faithful short-budget protocol runs at eps_min throughout.
#
# This launcher therefore:
#   * uses eps_start = eps_min = 0.05 (no random phase),
#   * enables system.sequential_explore, which the repo's OVMSE config marks
#     as REQUIRED for the paper's Sequential Exploration (one explorer per
#     step instead of independent eps/N exploration),
#   * keeps everything else identical to the main sweep: same offline
#     checkpoint, same budgets, same seeds, same arm definitions.
#
# Usage:
#   nohup bash scripts/launch_grid_sync_m_sweep_flat.sh > logs/grid_sync_m/master_flat.log 2>&1 &
#
# Env overrides: GPU (default 1), ONLINE_MAXJOBS (default 3), SEEDS (default
#                 "1 2"), AGENTS (default "1 2 4 8"), ONLINE_TMAX (default 60).

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="${GPU:-1}"
ONLINE_MAXJOBS="${ONLINE_MAXJOBS:-3}"
SEEDS="${SEEDS:-1 2}"
AGENTS="${AGENTS:-1 2 4 8}"
ONLINE_TMAX="${ONLINE_TMAX:-60}"
ONLINE_TEST_INTERVAL="${ONLINE_TEST_INTERVAL:-20}"
SUFFIX="${SUFFIX:-_flat}"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

RUN_ROOT="checkpoints/grid_sync_m"
LOG_ROOT="logs/grid_sync_m"
mkdir -p "$RUN_ROOT" "$LOG_ROOT"

run_online() {
    local m="$1" seed="$2" arm="$3"
    local base="${RUN_ROOT}/m${m}/seed${seed}"
    local mode="ovmse" extra="" arm_extra=""
    if [ "$arm" = "scratch" ]; then
        mode="scratch"
        # No offline prior at all: no offline weights, no OVM, no offline data
        # in the online batch.
        extra="transfer.load_offline_nets=false system.mixing_ratio=0.0"
    else
        # OVMSE's own online protocol: keep 10% of the offline episodes in the
        # batch.
        arm_extra="system.mixing_ratio=0.1"
    fi
    local out_dir="${base}/online_${arm}${SUFFIX}"
    if [ -f "${out_dir}/ovmse_paper_online_${mode}_seed${seed}.pt" ]; then
        echo "[$(date +%H:%M:%S)] online ${arm}${SUFFIX} already present, skipping: M=${m} seed=${seed}"
        return
    fi
    "$PY" train.py --config "configs/grid_sync_m${m}.yaml" \
        phase=online seed="$seed" \
        online.t_max="$ONLINE_TMAX" online.test_interval="$ONLINE_TEST_INTERVAL" \
        eval_env_seed=1000 \
        system.eps_start=0.05 system.eps_min=0.05 system.eps_decay_steps=40 \
        system.sequential_explore=true \
        checkpoint_dir="${out_dir}" \
        checkpoint_path="${base}/offline/ovmse_paper_seed${seed}_best.pt" \
        behaviour_cache_dir="${base}/offline/behaviour" \
        log_path="${out_dir}/online.jsonl" \
        transfer.mode="$mode" $extra $arm_extra \
        > "${LOG_ROOT}/m${m}_seed${seed}_online_${arm}${SUFFIX}.log" 2>&1
    echo "[$(date +%H:%M:%S)] online ${arm}${SUFFIX} done: M=${m} seed=${seed}"
}

echo "[$(date +%H:%M:%S)] flat-eps online arms (ONLINE_MAXJOBS=${ONLINE_MAXJOBS})"
for m in $AGENTS; do
    for seed in $SEEDS; do
        for arm in o2o scratch; do
            while [ "$(jobs -rp | wc -l)" -ge "$ONLINE_MAXJOBS" ]; do
                wait -n || true
            done
            run_online "$m" "$seed" "$arm" &
            echo "[$(date +%H:%M:%S)] launched online ${arm}${SUFFIX} M=${m} seed=${seed}"
            sleep 2
        done
    done
done
wait
echo "[$(date +%H:%M:%S)] flat-eps online pass complete"
