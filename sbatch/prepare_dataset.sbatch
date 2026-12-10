#!/usr/bin/env bash
#SBATCH --job-name=insplug-prep
#SBATCH --partition=gpu
#SBATCH --nodelist=node02
#SBATCH --exclude=node01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -eo pipefail

PROJECT_ROOT=${1:?project root}
TRAIN_SPLIT=${2:-baseline_train_id}
OUT_DIR=${3:-$PROJECT_ROOT/datasets/prepared_baseline_30hz_v1}
EXTRA_SPLIT=${4:-}

source /public/apps/anaconda3/etc/profile.d/conda.sh
conda activate /public/home/sunyihan/.conda/envs/UniVTAC45-C6
export PYTHONPATH="$PROJECT_ROOT/baselines:$PROJECT_ROOT/tools:${PYTHONPATH:-}"

EXTRA_ARG=()
if [ -n "$EXTRA_SPLIT" ]; then
  EXTRA_ARG=(--extra-train-split "$EXTRA_SPLIT")
fi

python -u "$PROJECT_ROOT/baselines/prepare_dataset.py" \
  --dataset-root "$PROJECT_ROOT/datasets/raw_60hz" \
  --train-split "$TRAIN_SPLIT" \
  --val-split val_id \
  --out-dir "$OUT_DIR" \
  --stride 2 \
  --img-size 256 \
  "${EXTRA_ARG[@]}"
