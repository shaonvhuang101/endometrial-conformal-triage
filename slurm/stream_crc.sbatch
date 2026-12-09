#!/usr/bin/env bash
#SBATCH --job-name=crc-stream
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-crc-stream-%j.out
#
# Second-task (TCGA colorectal, MSI) disk-frugal feature extraction:
# download -> tile -> features -> delete, into data/features_crc/<encoder>.
#   sbatch --export=ALL,ENC=phikon2 slurm/stream_crc.sbatch
#   sbatch --export=ALL,ENC=resnet50 slurm/stream_crc.sbatch
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh

ENC="${ENC:-phikon2}"
echo "[crc-stream] encoder=$ENC limit=${LIMIT:-all}"
# per-encoder download scratch so concurrent jobs never race on the same .svs
"$PY" src/stream_cohort.py \
    --encoder "$ENC" \
    --projects "TCGA-COAD,TCGA-READ" \
    --manifest data/raw/gdc_manifest_crc.csv \
    --wsi-dir "data/raw/wsi_crc_${ENC}" \
    --out data/features_crc \
    --batch-size "${BS:-512}" \
    --num-workers "${SLURM_CPUS_PER_TASK:-16}" \
    ${LIMIT:+--limit $LIMIT}
