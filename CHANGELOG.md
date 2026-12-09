# Change log

## 2.0.0 (revision of the manuscript)

Version 2.0 reproduces every number, table and figure of the revised article. It
replaces the analysis of the first release (commit `2b160fe`), whose superseded
scripts and outputs are kept under `legacy_v1/` for reference.

The out-of-fold predictions of the internal cross-validation
(`results/oof_<encoder>_<mil>.npz`, `results/oof_crc_<encoder>_abmil.npz`) are those
of 1.0: the cross-validation procedure is unchanged. Every analysis of them, all final
models (`results/final_*.npz`) and the sensitivity analyses are new in 2.0.

### Corrections

* **Model selection and calibration are separated.** In 1.0 the final model was
  trained on 85% of the TCGA cases and the remaining 15% served both for early
  stopping and as the conformal calibration set. `src/train_final.py` now uses a
  stratified 60/20/20 split into training, early-stopping and calibration cases; the
  calibration cases are used for nothing else. The procedure is repeated over seeds
  (20 for ABMIL, 10 for TransMIL), each with its own split.
* **Exact APS scores.** `src/models/conformal.py` computes cumulative probabilities
  in double precision and sets the final cumulative probability to exactly 1. In 1.0
  the single-precision sum equalled 1 only up to rounding, which decided set
  membership whenever the calibrated threshold was 1. Affected 1.0 values (for
  example the UNI sets at the 90% target) were artefacts.
* **Class weighting.** The inverse-frequency weights of 1.0 had no effect: with a
  mean-reduced weighted cross-entropy and one slide per step the weight cancels.
  `src/train.py` now has `--class-weighting none|balanced`; `none` (default) is the
  objective of every reported model, `balanced` uses a sum-reduced loss in which the
  weights take effect (sensitivity analysis).
* **Fine-tuning arms.** In 1.0 the "frozen" arm selected its trainable blocks with
  `layers[-0:]`, i.e. all 24 blocks. `src/finetune.py` now selects the blocks
  explicitly (`--arm frozen|top2|all`), records the number of trainable backbone
  parameters with every result, and uses identical head initialization across arms.
* **Point estimates.** `src/stats_ci.py` reports the full-sample statistic with a
  bootstrap percentile interval; 1.0 reported the mean of the bootstrap distribution.

### Additions

* Selection with guaranteed risk (SGR) for the four-class prediction and for the
  binary decision p53abn versus other classes (`sgr_threshold`, `selective_eval`).
* LAC prediction sets, and class-conditional (Mondrian) calibration as functions of
  the conformal module.
* `src/revision_analysis.py`: all conformal and selective-risk analyses, for the
  primary split and over 1,000 random calibration/test splits, internally and for
  every final model on CPTAC-UCEC; writes `results/revision_summary.json`.
* `src/make_tables.py`: supplementary tables as CSV.
* `src/make_figures.py` rewritten; Figure 8 now shows selective-risk control.
* `reproduce.sh`: regenerates all results from the released predictions.

### Removals

* The health-economic projection (`decision_analysis.py`) and the single-model
  external evaluation (`eval_external.py`, `conformal_mondrian.py`) were removed from
  `src/` (kept in `legacy_v1/`).

## 1.0.0

First public release accompanying the original submission.
