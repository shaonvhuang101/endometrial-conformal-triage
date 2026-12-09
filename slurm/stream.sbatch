#!/usr/bin/env bash
#SBATCH --job-name=ec-stream
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-stream-%j.out
#
# Disk-frugal full-cohort feature extraction: download -> tile -> features -> delete.
#   sbatch --export=ALL,ENC=resnet50 slurm/stream.sbatch        # no HF gating
#   sbatch --export=ALL,ENC=uni slurm/stream.sbatch             # huggingface-cli login first
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh

ENC="${ENC:-resnet50}"
echo "[stream] encoder=$ENC limit=${LIMIT:-all}"
"$PY" src/stream_cohort.py \
    --encoder "$ENC" \
    --batch-size "${BS:-512}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-16}" \
    ${LIMIT:+--limit $LIMIT}
