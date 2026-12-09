# Superseded material of the first release (1.0)

Kept for provenance only. Nothing in this folder is used by version 2.0, and none of
the numbers in the revised article come from it.

* `src/eval_external.py`, `src/conformal_mondrian.py`, `src/decision_analysis.py`:
  single-model external evaluation, Mondrian analysis and health-economic projection
  of the first submission. The final model evaluated by `eval_external.py` used the
  same 15% of TCGA cases for early stopping and for conformal calibration, and its APS
  scores were computed in single precision (see `../CHANGELOG.md`).
* `src/plot_results.py`, `src/plot_summary.py`, `src/make_fig9_crc.py`: figure scripts
  replaced by `../src/make_figures.py`.
* `run_pipeline.sh`: prototype pipeline wrapper.
* `results/`: numerical outputs of the first release (commit `2b160fe`).
