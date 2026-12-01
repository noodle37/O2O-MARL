#!/usr/bin/env bash
# Copyright 2023 InstaDeep Ltd. All rights reserved.
#
# Launch the Controlled Beacon M-sweep: for every agent count M and every seed
# run the three arms of the O2O pipeline on GPU 1:
#
#   offline       - QMIX + CFCQL offline pretraining (the offline prior)
#   online_o2o    - OVMSE online fine-tuning started from that prior
#   online_scratch- the same online phase started from a random init (control)
#
# Every arm of every M uses the identical config, the identical offline dataset
# size and the identical budgets; only M and the transfer mode differ.
#
# The sweep runs in two passes.  The offline pass is batched (cheap per update);
# the online pass is rollout-bound (one tiny GPU call per agent per env step), so
# it is run with fewer concurrent jobs: the per-step synchronisation makes many
# concurrent jobs slower in total, not just slower per job.
#
# Usage:
#   nohup bash scripts/launch_grid_sync_m_sweep.sh > logs/grid_sync_m/master.log 2>&1 &
#
# Env overrides: GPU (default 1), MAXJOBS (default 3), ONLINE_MAXJOBS (default 2),
#                 SEEDS (default "1 2 3"), AGENTS (default "1 2 4 8"), TAG (default ""),
#                 OFFLINE_TMAX (default 1500), ONLINE_TMAX (default 120)

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/jxy/miniconda3/envs/marlr/bin/python}"
GPU="${GPU:-1}"
MAXJOBS="${MAXJOBS:-3}"
ONLINE_MAXJOBS="${ONLINE_MAXJOBS:-2}"
SEEDS="${SEEDS:-1 2 3}"
AGENTS="${AGENTS:-1 2 4 8}"
TAG="${TAG:-}"
OFFLINE_TMAX="${OFFLINE_TMAX:-1500}"
ONLINE_TMAX="${ONLINE_TMAX:-60}"
TEST_INTERVAL="${TEST_INTERVAL:-150}"
ONLINE_TEST_INTERVAL="${ONLINE_TEST_INTERVAL:-20}"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

RUN_ROOT="checkpoints/grid_sync_m${TAG}"
LOG_ROOT="logs/grid_sync_m${TAG}"
mkdir -p "$RUN_ROOT" "$LOG_ROOT"

run_offline() {
    local m="$1" seed="$2"
    local base="${RUN_ROOT}/m${m}/seed${seed}"
    if [ -f "${base}/offline/ovmse_paper_seed${seed}_best.pt" ]; then
        echo "[$(date +%H:%M:%S)] offline already present, skipping: M=${m} seed=${seed}"
        return
    fi
    "$PY" train.py --config "configs/grid_sync_m${m}.yaml" \
        phase=offline seed="$seed" \
        t_max="$OFFLINE_TMAX" test_interval="$TEST_INTERVAL" \
        checkpoint_dir="${base}/offline" \
        behaviour_cache_dir="${base}/offline/behaviour" \
        checkpoint_path="${base}/offline/ovmse_paper_seed${seed}_best.pt" \
        log_path="${base}/offline/offline.jsonl" \
        > "${LOG_ROOT}/m${m}_seed${seed}_offline.log" 2>&1
    echo "[$(date +%H:%M:%S)] offline done: M=${m} seed=${seed}"
}

run_online() {
    local m="$1" seed="$2" arm="$3"
    local base="${RUN_ROOT}/m${m}/seed${seed}"
    local mode="ovmse" extra="" arm_extra=""
    if [ "$arm" = "scratch" ]; then
        mode="scratch"
        # The scratch arm has no offline prior at all: no offline weights, no OVM
        # and no offline data mixed into the online batch.
        extra="transfer.load_offline_nets=false system.mixing_ratio=0.0"
    else
        # OVMSE's own online protocol: keep 10% offline episodes in the batch.
        arm_extra="system.mixing_ratio=0.1"
    fi
    if [ -f "${base}/online_${arm}/ovmse_paper_online_${mode}_seed${seed}.pt" ]; then
        echo "[$(date +%H:%M:%S)] online ${arm} already present, skipping: M=${m} seed=${seed}"
        return
    fi
    "$PY" train.py --config "configs/grid_sync_m${m}.yaml" \
        phase=online seed="$seed" \
        online.t_max="$ONLINE_TMAX" online.test_interval="$ONLINE_TEST_INTERVAL" \
        eval_env_seed=1000 \
        checkpoint_dir="${base}/online_${arm}" \
        checkpoint_path="${base}/offline/ovmse_paper_seed${seed}_best.pt" \
        behaviour_cache_dir="${base}/offline/behaviour" \
        log_path="${base}/online_${arm}/online.jsonl" \
        transfer.mode="$mode" $extra $arm_extra \
        > "${LOG_ROOT}/m${m}_seed${seed}_online_${arm}.log" 2>&1
    echo "[$(date +%H:%M:%S)] online ${arm} done: M=${m} seed=${seed}"
}

# ---------------------------------------------------------------- pass 1: offline
echo "[$(date +%H:%M:%S)] pass 1: offline pretraining (MAXJOBS=${MAXJOBS})"
for m in $AGENTS; do
    for seed in $SEEDS; do
        while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do
            wait -n || true
        done
        run_offline "$m" "$seed" &
        echo "[$(date +%H:%M:%S)] launched offline M=${m} seed=${seed}"
        sleep 2
    done
done
wait
echo "[$(date +%H:%M:%S)] pass 1 complete"

# ---------------------------------------------------------------- pass 2: online
echo "[$(date +%H:%M:%S)] pass 2: online arms (ONLINE_MAXJOBS=${ONLINE_MAXJOBS})"
for m in $AGENTS; do
    for seed in $SEEDS; do
        for arm in o2o scratch; do
            while [ "$(jobs -rp | wc -l)" -ge "$ONLINE_MAXJOBS" ]; do
                wait -n || true
            done
            run_online "$m" "$seed" "$arm" &
            echo "[$(date +%H:%M:%S)] launched online ${arm} M=${m} seed=${seed}"
            sleep 2
        done
    done
done
wait
echo "[$(date +%H:%M:%S)] pass 2 complete: sweep finished"
