#!/usr/bin/env bash
#SBATCH --job-name=ec-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-train-%j.out
#
# 5-fold cross-validation (the reported runs used EPOCHS=40).
#   sbatch --export=ALL,ENC=uni,MIL=abmil,EPOCHS=40 slurm/train.sbatch
#   sbatch --export=ALL,ENC=uni,MIL=abmil,EPOCHS=40,CW=balanced,SUFFIX=_cw slurm/train.sbatch
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh

ENC="${ENC:-resnet50}"; MIL="${MIL:-abmil}"
echo "[train] encoder=$ENC mil=$MIL class-weighting=${CW:-none}"
"$PY" src/train.py --encoder "$ENC" --mil "$MIL" --epochs "${EPOCHS:-40}" \
    --class-weighting "${CW:-none}" --suffix "${SUFFIX:-}"
