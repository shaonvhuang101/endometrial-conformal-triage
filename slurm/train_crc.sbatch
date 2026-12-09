#!/usr/bin/env bash
#SBATCH --job-name=crc-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --exclude=c0103
#SBATCH --output=logs/slurm-crc-train-%j.out
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh
ENC="${ENC:-phikon2}"
"$PY" src/train_crc.py --encoder "$ENC"
