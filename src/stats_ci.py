#!/usr/bin/env python
"""Bootstrap confidence intervals and paired encoder tests for the internal (TCGA
cross-validation) predictions.

Reads the pooled out-of-fold predictions and computes case-level bootstrap 95% CIs for
macro AUROC and balanced accuracy, plus a paired case-level bootstrap of the macro-AUROC
difference between encoders (both encoders re-scored on the same resampled cases).

Outputs results/stats_summary.{json,csv} and results/stats_pairwise.{json,csv}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ENCS = ["resnet50", "phikon2", "uni"]
MIL = "abmil"
RNG = np.random.default_rng(0)


def macro_auroc(P, Y):
    try:
        return roc_auc_score(Y, P, multi_class="ovr", average="macro", labels=[0, 1, 2, 3])
    except Exception:
        return np.nan


def boot_ci(P, Y, fn, n=2000):
    vals = []
    idx = np.arange(len(Y))
    for _ in range(n):
        b = RNG.choice(idx, len(idx), replace=True)
        if len(set(Y[b])) < 2:
            continue
        vals.append(fn(P[b], Y[b]))
    vals = np.array([v for v in vals if not np.isnan(v)])
    # point estimate = statistic on the full sample (not the mean of the bootstrap distribution);
    # interval = 2.5th-97.5th percentile of the bootstrap distribution
    return float(fn(P, Y)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load(kind, enc):
    f = RES / (f"oof_{enc}_{MIL}.npz" if kind == "int" else f"oof_external_{enc}_{MIL}.npz")
    return dict(np.load(f, allow_pickle=True)) if f.exists() else None


def main():
    rows = []
    # ---- internal ----
    for e in ENCS:
        o = load("int", e)
        if not o:
            continue
        P, Y = o["P_subtype"], o["Y_subtype"]
        a, lo, hi = boot_ci(P, Y, macro_auroc)
        b, blo, bhi = boot_ci(P, Y, lambda p, y: balanced_accuracy_score(y, p.argmax(1)))
        rows.append(dict(cohort="TCGA(int)", encoder=e, n=len(Y),
                         auroc=a, auroc_lo=lo, auroc_hi=hi, bacc=b, bacc_lo=blo, bacc_hi=bhi))
    # External (CPTAC) statistics are summarised over all final models per encoder in
    # src/revision_analysis.py (external_stats); every encoder is evaluated on the same
    # 95 CPTAC cases.

    df = pd.DataFrame(rows)
    df.to_csv(RES / "stats_summary.csv", index=False)
    json.dump(rows, open(RES / "stats_summary.json", "w"), indent=2)
    print("\n=== Macro AUROC (95% bootstrap CI) ===")
    for r in rows:
        print(f"  {r['cohort']:18s} {r['encoder']:9s} n={r['n']:3d}  "
              f"AUROC {r['auroc']:.3f} [{r['auroc_lo']:.3f}-{r['auroc_hi']:.3f}]   "
              f"bACC {r['bacc']:.3f} [{r['bacc_lo']:.3f}-{r['bacc_hi']:.3f}]")
    print(f"\n[saved] {RES/'stats_summary.csv'}")

    # ---- paired case-level bootstrap of macro-AUROC differences (internal) ----
    o = {e: load("int", e) for e in ENCS}
    Y = o[ENCS[0]]["Y_subtype"]
    assert all((o[e]["cases"] == o[ENCS[0]]["cases"]).all() for e in ENCS)
    pw = []
    for a, b in (("phikon2", "resnet50"), ("uni", "resnet50"), ("uni", "phikon2")):
        rng = np.random.default_rng(0); d = []
        for _ in range(2000):
            idx = rng.integers(0, len(Y), len(Y))
            if len(set(Y[idx])) < 4:
                continue
            d.append(macro_auroc(o[a]["P_subtype"][idx], Y[idx]) - macro_auroc(o[b]["P_subtype"][idx], Y[idx]))
        d = np.array(d)
        pw.append(dict(comparison=f"{a} - {b}", cohort="internal",
                       delta_auroc=round(float(macro_auroc(o[a]["P_subtype"], Y) - macro_auroc(o[b]["P_subtype"], Y)), 4),
                       ci_lo=round(float(np.percentile(d, 2.5)), 4), ci_hi=round(float(np.percentile(d, 97.5)), 4),
                       p_two_sided=round(float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))), 4), n=int(len(Y))))
    pd.DataFrame(pw).to_csv(RES / "stats_pairwise.csv", index=False)
    json.dump(pw, open(RES / "stats_pairwise.json", "w"), indent=2)
    for r in pw:
        print(f"  {r['comparison']:20s} dAUROC {r['delta_auroc']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] p={r['p_two_sided']}")


if __name__ == "__main__":
    main()
