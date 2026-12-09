#!/usr/bin/env bash
#SBATCH --job-name=ec-download
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-download-%j.out
#
# CPU-only: labels + WSI download + tiling. No GPU needed.
#   sbatch slurm/download.sbatch                 # prototype N=20
#   sbatch --export=ALL,ALLSLIDES=1 slurm/download.sbatch   # full cohort (~758 GB)
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PY="${EC_PYTHON:-python}"
export PYTHONUNBUFFERED=1

"$PY" src/download/build_labels.py
if [ "${ALLSLIDES:-0}" = "1" ]; then
    "$PY" src/download/gdc_download.py --all
else
    "$PY" src/download/gdc_download.py --n "${N:-20}"
fi
"$PY" src/preprocess/tiling.py --slides data/raw/wsi --out data/interim/patches
echo "[download] slides=$(ls data/raw/wsi/*.svs 2>/dev/null | wc -l) coords=$(ls data/interim/patches/*.h5 2>/dev/null | wc -l)"
