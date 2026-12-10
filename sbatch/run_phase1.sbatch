#!/usr/bin/env bash
#SBATCH --job-name=insplug-p1
#SBATCH --partition=gpu
#SBATCH --nodelist=node02
#SBATCH --exclude=node01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
set -eo pipefail

PROJECT_ROOT=${1:?project root}
SPLIT=${2:-base}
SEED=${3:-0}

source /public/apps/anaconda3/etc/profile.d/conda.sh
conda activate /public/home/sunyihan/.conda/envs/UniVTAC45-C6

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8

UNIVTAC_ROOT="/public/home/sunyihan/redesign_c6_20261011/UniVTAC-main"
export PYTHONPATH="$UNIVTAC_ROOT:$UNIVTAC_ROOT/third_party/TacEx/source/tacex_uipc:$PROJECT_ROOT/tools:${PYTHONPATH:-}"

# Ensure tetrahedral USD assets exist and are up to date (fast pure-Python USDA build)
if [ ! -f "$PROJECT_ROOT/assets/bolt.usda" ] || [ ! -f "$PROJECT_ROOT/assets/holder_source.usda" ] || [ "$PROJECT_ROOT/configs/insert_plug_scene.json" -nt "$PROJECT_ROOT/assets/holder_source.usda" ]; then
  python -u "$PROJECT_ROOT/tools/build_insert_plug_assets.py" \
    --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
    --output "$PROJECT_ROOT/assets"
fi

cd "$UNIVTAC_ROOT"
OUT_DIR="$PROJECT_ROOT/runs/p1_${SPLIT}_seed${SEED}_job${SLURM_JOB_ID}"
mkdir -p "$PROJECT_ROOT/runs"

python -u "$PROJECT_ROOT/tools/run_phase1_validate.py" \
  --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
  --assets "$PROJECT_ROOT/assets" \
  --positions-yaml "$PROJECT_ROOT/configs/insert_plug_positions_v2.yaml" \
  --splits-manifest "$PROJECT_ROOT/configs/insert_plug_splits_v2.json" \
  --output "$OUT_DIR" \
  --split "$SPLIT" \
  --seed "$SEED"
