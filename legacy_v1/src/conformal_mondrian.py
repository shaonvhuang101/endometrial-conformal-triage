#!/usr/bin/env python
"""Class-conditional (Mondrian) vs marginal conformal — per-class coverage.

Marginal split-conformal guarantees only *overall* coverage and can systematically
under-cover rare classes (e.g. POLE). Mondrian conformal calibrates a separate
threshold per class, restoring per-class coverage. This script quantifies the gap
on the pooled out-of-fold predictions and writes Figure 9.

Run:  python src/conformal_mondrian.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.nature_style as ns
from src.models.conformal import (calibrate, calibrate_mondrian, per_class_coverage,
                                   predict_sets, predict_sets_mondrian)

ns.apply()
RES = ROOT / "results"
CLASSES = ["POLE", "MMRd", "p53abn", "NSMP"]
ENCS = ["resnet50", "phikon2", "uni"]
ALPHA = 0.10


def oof(enc):
    f = RES / f"oof_{enc}_abmil.npz"
    return dict(np.load(f, allow_pickle=True)) if f.exists() else None


def split(P, Y, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Y)); h = len(Y) // 2
    return perm[:h], perm[h:]


def main():
    results = {}
    fig, ax = plt.subplots(2, 3, figsize=(8.4, 5.2))
    ax = ax.ravel()
    for a in ax:
        a._nat_panel = True

    for j, e in enumerate(ENCS):
        o = oof(e)
        if not o:
            continue
        P, Y = o["P_subtype"], o["Y_subtype"]
        ci, ti = split(P, Y)
        # marginal
        qm = calibrate(P[ci], Y[ci], alpha=ALPHA, method="aps")
        sm = predict_sets(P[ti], qm, method="aps")
        cov_m = per_class_coverage(sm, Y[ti])
        # mondrian
        qmo = calibrate_mondrian(P[ci], Y[ci], alpha=ALPHA)
        smo = predict_sets_mondrian(P[ti], qmo)
        cov_mo = per_class_coverage(smo, Y[ti])
        results[e] = {"marginal": cov_m.tolist(), "mondrian": cov_mo.tolist(),
                      "marginal_setsize": float(sm.sum(1).mean()),
                      "mondrian_setsize": float(smo.sum(1).mean())}
        # panel: per-class coverage, marginal vs mondrian
        x = np.arange(4); w = 0.38
        ax[j].bar(x - w / 2, cov_m, w, label="marginal", color=ns.NPG[5])
        ax[j].bar(x + w / 2, cov_mo, w, label="Mondrian", color=ns.NPG[0])
        ax[j].axhline(1 - ALPHA, ls="--", c="k", lw=.8)
        ax[j].set_xticks(x); ax[j].set_xticklabels(CLASSES, fontsize=6)
        ax[j].set_ylim(0, 1.05); ax[j].set_title(f"Per-class coverage: {e}")
        ax[j].set_ylabel("coverage"); ax[j].legend()

    # summary panels (d-f): worst-class coverage, mean set-size cost, table
    worst_m = [min(v["marginal"]) for v in results.values()]
    worst_mo = [min(v["mondrian"]) for v in results.values()]
    encs = list(results)
    xb = np.arange(len(encs)); w = 0.38
    ax[3].bar(xb - w / 2, worst_m, w, label="marginal", color=ns.NPG[5])
    ax[3].bar(xb + w / 2, worst_mo, w, label="Mondrian", color=ns.NPG[0])
    ax[3].axhline(1 - ALPHA, ls="--", c="k", lw=.8)
    ax[3].set_xticks(xb); ax[3].set_xticklabels(encs, fontsize=6); ax[3].set_ylim(0, 1.05)
    ax[3].set_title("Worst-class coverage"); ax[3].set_ylabel("coverage"); ax[3].legend()

    ss_m = [v["marginal_setsize"] for v in results.values()]
    ss_mo = [v["mondrian_setsize"] for v in results.values()]
    ax[4].bar(xb - w / 2, ss_m, w, label="marginal", color=ns.NPG[5])
    ax[4].bar(xb + w / 2, ss_mo, w, label="Mondrian", color=ns.NPG[0])
    ax[4].set_xticks(xb); ax[4].set_xticklabels(encs, fontsize=6)
    ax[4].set_title("Mean set size (cost)"); ax[4].set_ylabel("set size"); ax[4].legend()

    ax[5].axis("off")
    rows = ["POLE coverage (target 0.90)", "        marg  mond"]
    for e in encs:
        rows.append(f"{e[:8]:8s} {results[e]['marginal'][0]:.2f}  {results[e]['mondrian'][0]:.2f}")
    ax[5].text(0.0, 0.95, "\n".join(rows), va="top", fontsize=7, family="monospace")

    ns.finalize(fig)
    fig.tight_layout()
    (RES / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RES / "figures/figure9_mondrian.png", dpi=300, bbox_inches="tight")
    fig.savefig(RES / "figures/figure9_mondrian.pdf", bbox_inches="tight")
    json.dump(results, open(RES / "mondrian_coverage.json", "w"), indent=2)
    print("[saved] figure9_mondrian + mondrian_coverage.json")
    for e in encs:
        print(f"  {e}: POLE coverage marginal={results[e]['marginal'][0]:.2f} "
              f"mondrian={results[e]['mondrian'][0]:.2f}; "
              f"worst marginal={min(results[e]['marginal']):.2f} mondrian={min(results[e]['mondrian']):.2f}")


if __name__ == "__main__":
    main()
