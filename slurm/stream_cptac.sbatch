#!/usr/bin/env bash
#SBATCH --job-name=ec-cptac
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --exclude=c0103
#SBATCH --requeue
#SBATCH --output=logs/slurm-cptac-%j.out
#
# CPTAC-UCEC external cohort: IDC DICOM WSI -> wsidicom -> tile -> features -> delete.
#   sbatch --export=ALL,ENC=phikon2 slurm/stream_cptac.sbatch
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/_preflight.sh
export XDG_CACHE_HOME="${SLURM_SUBMIT_DIR:-$(pwd)}/.cache"   # idc-index parquet on /groups

"$PY" src/download/build_labels_cptac.py
ENC="${ENC:-phikon2}"
echo "[cptac] encoder=$ENC"
"$PY" src/stream_cptac.py --encoder "$ENC" --batch-size "${BS:-256}" ${LIMIT:+--limit $LIMIT}
