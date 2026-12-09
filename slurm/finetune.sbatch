#!/usr/bin/env bash
#SBATCH --job-name=ec-finetune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-finetune-%j.out
#
# Small-scale fine-tuning check, one arm per job (frozen | top2 | all).
# Raw patches come from: python src/stream_patches.py --limit 160 --k 96
#   sbatch --export=ALL,ARM=frozen,SEED=0 slurm/finetune.sbatch
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh
[ -n "${HF_CACHE:-}" ] && export HF_HOME="$HF_CACHE"

echo "[ft] arm=${ARM:-frozen} seed=${SEED:-0}"
"$PY" src/finetune.py --arm "${ARM:-frozen}" --seed "${SEED:-0}" --epochs "${EPOCHS:-15}"
