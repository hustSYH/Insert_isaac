#!/usr/bin/env bash
# Run the unified 45-episode closed-loop benchmark (15 ID + 15 OOD-Interp + 15 OOD-Extrap)
# on a single GPU (no Slurm required).
# Usage:
#   bash scripts/eval_policy.sh /path/to/ckpt_dir /path/to/eval_out_dir [start_idx] [end_idx]
set -euo pipefail

CKPT_DIR=${1:?checkpoint directory containing best.pt, train_config.json, norm_stats.json}
OUT_DIR=${2:?output directory for 45 eval episodes}
START_IDX=${3:-0}
END_IDX=${4:-44}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

cd "$UNIVTAC_ROOT"
for idx in $(seq "$START_IDX" "$END_IDX"); do
  echo "=== Evaluating idx=$idx ==="
  python -u "$PROJECT_ROOT/baselines/eval_closed_loop.py" \
    --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
    --assets "$PROJECT_ROOT/assets" \
    --splits-manifest "$PROJECT_ROOT/configs/insert_plug_splits_v2.json" \
    --ckpt-dir "$CKPT_DIR" \
    --out-dir "$OUT_DIR" \
    --eval-index "$idx" \
    --per-split 15 \
    --max-control-steps 540
done

python -u "$PROJECT_ROOT/baselines/summarize_eval.py" "$OUT_DIR"
