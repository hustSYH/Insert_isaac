#!/usr/bin/env bash
# Collect episodes sequentially on a single GPU (no Slurm required).
# Usage:
#   bash scripts/collect_split.sh baseline_train_id 0 99
#   bash scripts/collect_split.sh casvitac_train_id 100 199
#   bash scripts/collect_split.sh val_id 0 9
set -euo pipefail

SPLIT=${1:?split: val_id|baseline_train_id|casvitac_train_id}
START_IDX=${2:-0}
END_IDX=${3:-9}
OUT_ROOT=${4:-$PROJECT_ROOT/datasets/raw_60hz}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
OUT_ROOT="${4:-$PROJECT_ROOT/datasets/raw_60hz}"

cd "$UNIVTAC_ROOT"
for idx in $(seq "$START_IDX" "$END_IDX"); do
  echo "=== Collecting $SPLIT ep_$idx ==="
  python -u "$PROJECT_ROOT/tools/collect_episode_worker.py" \
    --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
    --assets "$PROJECT_ROOT/assets" \
    --splits-manifest "$PROJECT_ROOT/configs/insert_plug_splits_v2.json" \
    --out-root "$OUT_ROOT" \
    --split "$SPLIT" \
    --index "$idx"
done
