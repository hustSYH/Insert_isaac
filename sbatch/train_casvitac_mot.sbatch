#!/usr/bin/env bash
#SBATCH --job-name=insplug-mot
#SBATCH --partition=gpu
#SBATCH --nodelist=node02
#SBATCH --exclude=node01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=16:00:00
set -eo pipefail

PROJECT_ROOT=${1:?project root}
DATA_DIR=${2:-$PROJECT_ROOT/datasets/prepared_casvitac_30hz_v2_trim}
BASE_DIR=${3:-$PROJECT_ROOT/runs/v2_trim_train_pi05_base}
OUT_DIR=${4:-$PROJECT_ROOT/runs/v2_trim_train_casvitac_mot}
UPDATES=${5:-4000}

PI05_PY="/public/home/sunyihan/redesign_c6_20261011/envs/Pi05-C6/bin"
export PATH="$PI05_PY:$PATH"
export PYTHONPATH="/public/home/sunyihan/Retacflow/overlays/transformers-4.53.2-openpi-215abfb:/public/home/sunyihan/redesign_c6_20261011/sources/openpi-c6-f-3832cd5/src:$PROJECT_ROOT/casvitac:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4

"$PI05_PY/torchrun" --standalone --nproc_per_node=4 \
  "$PROJECT_ROOT/casvitac/train_casvitac_mot.py" \
  --data-dir "$DATA_DIR" \
  --base-dir "$BASE_DIR" \
  --out-dir "$OUT_DIR" \
  --updates "$UPDATES" \
  --global-batch 128 \
  --micro-batch 2 \
  --lr 5e-5 \
  --min-lr 5e-6 \
  --warmup-updates 300 \
  --gate-lr-mult 10.0 \
  --tactile-aux-weight 1.0 \
  --max-rtc-delay 16 \
  --val-every 500 \
  --num-workers 4
