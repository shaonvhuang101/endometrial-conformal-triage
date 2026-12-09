#!/usr/bin/env bash
# Sourced by every GPU sbatch script. Sets PY to the ec-wsi environment's python
# (override with EC_PYTHON) and verifies that the allocated GPU is healthy; on a
# faulty GPU the job exits non-zero so that it fails fast instead of crashing mid-run.
set -euo pipefail

export PY="${EC_PYTHON:-python}"
export PYTHONUNBUFFERED=1
# Hugging Face download settings used on our cluster (adapt or remove as needed):
export HF_ENDPOINT=https://huggingface.co          # env default is an unreachable mirror
export HF_HOME="${SLURM_SUBMIT_DIR:-$(pwd)}/.hfcache"  # home partition is full -> cache on /groups
export HF_HUB_DISABLE_XET=1                          # node can't follow HF Xet CDN

echo "[preflight] host=$(hostname) job=${SLURM_JOB_ID:-NA} gpus=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true

# GPU health check: a tiny CUDA matmul. Fails on an ECC-faulted card.
if ! "$PY" - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    print("[preflight] no CUDA visible"); sys.exit(2)
try:
    x = torch.randn(2048, 2048, device="cuda")
    _ = (x @ x).sum().item()
    torch.cuda.synchronize()
    print("[preflight] GPU OK:", torch.cuda.get_device_name(0))
except Exception as e:
    print("[preflight] GPU FAULT:", repr(e)[:200]); sys.exit(3)
PY
then
    echo "[preflight] GPU on $(hostname) is unhealthy — failing job so it leaves this node."
    exit 1
fi
