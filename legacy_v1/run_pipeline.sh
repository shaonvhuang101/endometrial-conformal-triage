#!/usr/bin/env bash
# End-to-end prototype pipeline. Uses the ec-wsi env python via ./run.sh.
# Set ENC to the encoder (resnet50 | uni | gigapath). resnet50 needs no HF gating.
set -e
cd "$(dirname "$0")"
ENC="${ENC:-resnet50}"
MIL="${MIL:-abmil}"

echo "==> [1/5] download labels"
./run.sh src/download/build_labels.py

echo "==> [2/5] download WSIs (skip if present)"
./run.sh src/download/gdc_download.py --n "${N:-20}"

echo "==> [3/5] tiling"
./run.sh src/preprocess/tiling.py --slides data/raw/wsi --out data/interim/patches

echo "==> [4/5] feature extraction ($ENC)"
# drop CUDA_VISIBLE_DEVICES='' once the GPU ECC fault is cleared
${GPU:+CUDA_VISIBLE_DEVICES=0} ./run.sh src/preprocess/extract_features.py --encoder "$ENC"

echo "==> [5/5] train + conformal triage"
./run.sh src/train.py --encoder "$ENC" --mil "$MIL"
./run.sh src/plot_results.py --metrics "results/metrics_${ENC}_${MIL}.json" || true
echo "==> done. metrics in results/"
