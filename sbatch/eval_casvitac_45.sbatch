#!/usr/bin/env bash
#SBATCH --job-name=insplug-c4ev
#SBATCH --partition=gpu
#SBATCH --nodelist=node02
#SBATCH --exclude=node01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
set -eo pipefail

PROJECT_ROOT=${1:?project root}
MODE=${2:?pi05_base|casvitac_mot}
CKPT_DIR=${3:?ckpt dir}
OUT_DIR=${4:?eval out dir}
EVAL_IDX=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID required}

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
export PYTHONPATH="$UNIVTAC_ROOT:$UNIVTAC_ROOT/third_party/TacEx/source/tacex_uipc:$PROJECT_ROOT/tools:$PROJECT_ROOT/baselines:$PROJECT_ROOT/casvitac:${PYTHONPATH:-}"

cd "$UNIVTAC_ROOT"

python -u "$PROJECT_ROOT/casvitac/eval_casvitac_closed_loop.py" \
  --scene "$PROJECT_ROOT/configs/insert_plug_scene.json" \
  --assets "$PROJECT_ROOT/assets" \
  --splits-manifest "$PROJECT_ROOT/configs/insert_plug_splits_v2.json" \
  --mode "$MODE" \
  --ckpt-dir "$CKPT_DIR" \
  --out-dir "$OUT_DIR" \
  --eval-index "$EVAL_IDX" \
  --per-split 15 \
  --max-control-steps 540 \
  --slow-execute-steps 16 \
  --fast-correction-period 4 \
  --project-root "$PROJECT_ROOT"
