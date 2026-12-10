#!/usr/bin/env bash
# 1-command GPU smoke test: verifies offline tests, assets, Isaac Sim 4.5 + TacEx physics,
# GelSight Mini tactile signals, and scripted plug insertion (strict_success_0p5mm = True).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

echo "[1/3] Running offline unit tests..."
(cd "$PROJECT_ROOT" && python -m unittest discover -s tests -v)

echo "[2/3] Ensuring USD tetrahedral assets exist..."
if [ ! -f "$PROJECT_ROOT/assets/bolt.usda" ]; then
  python -u "$PROJECT_ROOT/tools/build_insert_plug_assets.py" \
    --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
    --out "$PROJECT_ROOT/assets"
fi

OUT_DIR="${1:-$PROJECT_ROOT/runs/smoke_test}"
echo "[3/3] Running 1 real GPU physics episode -> $OUT_DIR"
cd "$UNIVTAC_ROOT"
python -u "$PROJECT_ROOT/tools/run_phase1_validate.py" \
  --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
  --assets "$PROJECT_ROOT/assets" \
  --splits-manifest "$PROJECT_ROOT/configs/insert_plug_splits_v2.json" \
  --out "$OUT_DIR" \
  --split val_id \
  --seed 0 \
  --enable-video

echo "SMOKE TEST FINISHED. Check $OUT_DIR/result.json and $OUT_DIR/keyframes/05_final.png"
