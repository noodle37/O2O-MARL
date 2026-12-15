#!/usr/bin/env bash
# Batch download of the OG-MARL CFCQL prior-work vaults through hf-mirror.
#
# Each scenario is handled by scripts/fetch_vault.py, which fetches chunk-aligned
# byte ranges into a sparse file and records holes with SEEK_HOLE.  Killing and
# restarting this script resumes from the holes instead of restarting the file.
#
# Usage:
#   nohup bash scripts/download_cfcql_all.sh > logs/download_cfcql.log 2>&1 &
set -u

cd "$(dirname "$0")/.."

PY="${O2O_PYTHON:-/home/jxy/miniconda3/envs/o2o-marl/bin/python}"
MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"
SOURCE="cfcql"
ENV_NAME="smac_v1"

# Smallest first: the first scenario lands in the vault tree soonest.
SCENARIOS=(5m_vs_6m 2s3z 6h_vs_8z 3s_vs_5z)

echo "=== $(date -u '+%F %T') mirror=$MIRROR source=$SOURCE/$ENV_NAME ==="

failed=()
for scenario in "${SCENARIOS[@]}"; do
  echo "--- $(date -u '+%F %T') start $scenario ---"
  if ! "$PY" scripts/fetch_vault.py \
        --source "$SOURCE" \
        --env "$ENV_NAME" \
        --scenario "$scenario" \
        --mirror "$MIRROR" \
        --workers 6 \
        --unzip \
        --keep-zip; then
    echo "--- $(date -u '+%F %T') FAILED $scenario (exit $?) ---"
    failed+=("$scenario")
  fi
done

if ((${#failed[@]})); then
  echo "=== $(date -u '+%F %T') finished with failures: ${failed[*]} ==="
  exit 1
fi
echo "=== $(date -u '+%F %T') all scenarios ready ==="
