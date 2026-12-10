#!/usr/bin/env bash
# Portable environment setup for insert_plug_isaac on any Linux NVIDIA GPU server.
# Edit UNIVTAC_ROOT and CONDA_ENV once to match your machine.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

# ---- MODIFY THESE TWO PATHS FOR YOUR SERVER ----
export UNIVTAC_ROOT="${UNIVTAC_ROOT:-$HOME/UniVTAC-main}"
export CONDA_ENV="${CONDA_ENV:-UniVTAC45-C6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# ------------------------------------------------

if [ -n "${CONDA_SH:-}" ] && [ -f "$CONDA_SH" ]; then
  source "$CONDA_SH"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "/public/apps/anaconda3/etc/profile.d/conda.sh" ]; then
  source "/public/apps/anaconda3/etc/profile.d/conda.sh"
fi

if command -v conda >/dev/null 2>&1; then
  conda activate "$CONDA_ENV"
fi

export LD_LIBRARY_PATH="${CONDA_PREFIX:+$CONDA_PREFIX/lib:}${LD_LIBRARY_PATH:-}"
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONPATH="$UNIVTAC_ROOT:$UNIVTAC_ROOT/third_party/TacEx/source/tacex_uipc:$PROJECT_ROOT/tools:$PROJECT_ROOT/baselines:${PYTHONPATH:-}"
