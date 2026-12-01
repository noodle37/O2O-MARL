#!/usr/bin/env bash
set -euo pipefail

ALGO="${1:?usage: run_o2o_migration_chain.sh <dare_cql|mapex|enoto> <gpu>}"
GPU="${2:?usage: run_o2o_migration_chain.sh <dare_cql|mapex|enoto> <gpu>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export SC2PATH="${SC2PATH:-/home/jxy/StarCraftII}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON="${PYTHON:-/home/jxy/miniconda3/envs/multiAgentRL/bin/python}"
MAPS=(5m_vs_6m 2s3z 6h_vs_8z)

run_online() {
    local map="$1"
    local config="configs/${ALGO}_${map}.yaml"
    local stem="$ALGO"
    local final="checkpoints/${ALGO}_${map}/seed1/online/${stem}_online_full_td_seed1.pt"
    if [[ -f "$final" ]]; then
        echo "[$(date -Is)] [$ALGO] $map online already complete: $final"
        return 0
    fi
    echo "[$(date -Is)] [$ALGO] $map online start on GPU $GPU"
    "$PYTHON" train.py --config "$config" phase=online
    test -f "$final"
    echo "[$(date -Is)] [$ALGO] $map online complete"
}

run_offline() {
    local map="$1"
    local offline_learner="$2"
    local stem="$3"
    local config="configs/${ALGO}_${map}.yaml"
    local best="checkpoints/${ALGO}_${map}/seed1/offline/${stem}_seed1_best.pt"
    if [[ -f "$best" ]]; then
        echo "[$(date -Is)] [$ALGO] $map offline already complete: $best"
        return 0
    fi
    echo "[$(date -Is)] [$ALGO] $map offline start on GPU $GPU (learner=$offline_learner)"
    "$PYTHON" train.py --config "$config" phase=offline \
        learner_type="$offline_learner" save_best_checkpoint=true
    test -f "$best"
    echo "[$(date -Is)] [$ALGO] $map offline complete"
}

case "$ALGO" in
    dare_cql|mapex)
        run_online 5m_vs_6m
        run_online 2s3z
        if [[ "$ALGO" == "dare_cql" ]]; then
            run_offline 6h_vs_8z dare_cql dare_cql
        else
            run_offline 6h_vs_8z ovmse_paper ovmse_paper
        fi
        run_online 6h_vs_8z
        ;;
    enoto)
        for map in "${MAPS[@]}"; do
            run_offline "$map" enoto enoto
            run_online "$map"
        done
        ;;
    *)
        echo "unknown algorithm: $ALGO" >&2
        exit 2
        ;;
esac

echo "[$(date -Is)] [$ALGO] all maps complete"
