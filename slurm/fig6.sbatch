#!/usr/bin/env bash
#SBATCH --job-name=ec-fig6
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-fig6-%j.out
#
# CPU-only: Figure 6 (attention overlay).  Downloads four public TCGA-UCEC diagnostic
# slides from the GDC, overlays the attention of the primary final model and deletes
# the slides again.
#   sbatch slurm/fig6.sbatch                      # UNI (default)
#   sbatch --export=ALL,ENC=phikon2 slurm/fig6.sbatch
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PY="${EC_PYTHON:-python}"
export PYTHONUNBUFFERED=1
"$PY" src/make_fig6_overlay.py --encoder "${ENC:-uni}" --tmp "${TMP_SLIDES:-data/external/f6_slides}"
