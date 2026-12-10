#!/usr/bin/env bash
#SBATCH --job-name=insplug-trn
#SBATCH --partition=gpu
#SBATCH --nodelist=node02
#SBATCH --exclude=node01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=10:00:00
set -eo pipefail

PROJECT_ROOT=${1:?project root}
METHOD=${2:?act|dp_resnet|dp_dinov3_frozen|dp_dinov3_last2|rdp}
DATA_DIR=${3:-$PROJECT_ROOT/datasets/prepared_baseline_30hz_v1}
OUT_DIR=${4:-$PROJECT_ROOT/runs/train_${METHOD}}

source /public/apps/anaconda3/etc/profile.d/conda.sh
conda activate /public/home/sunyihan/.conda/envs/UniVTAC45-C6

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export PYTHONPATH="$PROJECT_ROOT/baselines:$PROJECT_ROOT/tools:${PYTHONPATH:-}"

case "$METHOD" in
  act)
    python -u "$PROJECT_ROOT/baselines/train_act.py" \
      --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --epochs 120 --batch-size 192 --lr 1.5e-4 --num-workers 8
    ;;
  dp_resnet)
    python -u "$PROJECT_ROOT/baselines/train_dp.py" \
      --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --backbone resnet18 --epochs 120 --batch-size 160 --lr 1.4e-4 --num-workers 6
    ;;
  dp_dinov3_frozen)
    python -u "$PROJECT_ROOT/baselines/train_dp.py" \
      --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --backbone dinov3_vitb16 --dinov3-freeze frozen --epochs 120 --batch-size 192 --lr 1.5e-4 --num-workers 6
    ;;
  dp_dinov3_last2)
    python -u "$PROJECT_ROOT/baselines/train_dp.py" \
      --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --backbone dinov3_vitb16 --dinov3-freeze last2 --epochs 120 --batch-size 128 --lr 1.3e-4 --backbone-lr 1.5e-5 --num-workers 6
    ;;
  rdp)
    python -u "$PROJECT_ROOT/baselines/train_rdp.py" \
      --data-dir "$DATA_DIR" --out-dir "$OUT_DIR" --at-epochs 30 --epochs 120 --batch-size 256 --lr 1.7e-4 --num-workers 6
    ;;
  *)
    echo "Unknown METHOD: $METHOD" >&2
    exit 2
    ;;
esac
