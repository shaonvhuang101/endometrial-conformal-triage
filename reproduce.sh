#!/usr/bin/env bash
# Reproduce every number, table and figure of the article from the released predictions
# (results/oof_*.npz, results/final_*.npz, results/finetune_*.json).  CPU only, about 10 min.
# Figure 6 (attention overlay) needs the slides and a GPU-free but long download; it is built
# separately with slurm/fig6.sbatch.
#
#   EC_PYTHON=/path/to/envs/ec-wsi/bin/python ./reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${EC_PYTHON:-python}"

"$PY" src/revision_analysis.py     # -> results/revision_summary.json
"$PY" src/stats_ci.py              # -> results/stats_summary.*, results/stats_pairwise.*
"$PY" src/make_tables.py           # -> results/tables/*.csv   (Supplementary Tables)
"$PY" src/make_figures.py          # -> results/figures/*      (Figs 1-5, 7, 8, S1)
