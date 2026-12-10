#!/usr/bin/env bash
#SBATCH --job-name=insplug-col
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
SPLIT=${2:?split name}
DATASET_ROOT=${3:-$PROJECT_ROOT/datasets/raw_60hz}
INDEX=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID required}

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

cd "$UNIVTAC_ROOT"

python -u "$PROJECT_ROOT/tools/collect_episode_worker.py" \
  --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
  --assets "$PROJECT_ROOT/assets" \
  --splits-manifest "$PROJECT_ROOT/configs/insert_plug_splits_v2.json" \
  --dataset-root "$DATASET_ROOT" \
  --split "$SPLIT" \
  --index "$INDEX" \
  --save-media-every 10
