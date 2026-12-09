#!/usr/bin/env bash
#SBATCH --job-name=ec-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-extract-%j.out
#
# GPU patch-feature extraction. Override the encoder with:
#   sbatch --export=ALL,ENC=uni slurm/extract.sbatch
# Defaults to resnet50 (no HF gating). For uni/gigapath: huggingface-cli login first.
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh

ENC="${ENC:-resnet50}"
echo "[extract] encoder=$ENC"
"$PY" src/preprocess/extract_features.py \
    --encoder "$ENC" \
    --batch-size "${BS:-512}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-16}"
echo "[extract] done: $(ls data/features/$ENC/*.h5 2>/dev/null | wc -l) feature files"
