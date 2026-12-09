#!/usr/bin/env bash
#SBATCH --job-name=ec-final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-final-%j.out
#
# Final TCGA models (train / early-stopping val / conformal cal kept disjoint) applied
# unchanged to CPTAC-UCEC.
#   sbatch --export=ALL,ENC=phikon2,MIL=abmil,SEEDS=0-19 slurm/final.sbatch
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh

ENC="${ENC:-phikon2}"; MIL="${MIL:-abmil}"
echo "[final] encoder=$ENC mil=$MIL seeds=${SEEDS:-0}"
"$PY" src/train_final.py --encoder "$ENC" --mil "$MIL" --seeds "${SEEDS:-0}" --epochs "${EPOCHS:-40}" --skip-existing
