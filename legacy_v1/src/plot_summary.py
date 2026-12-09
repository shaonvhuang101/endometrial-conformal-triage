#!/usr/bin/env python
"""Paper main figures from the metrics JSONs (auto-includes whatever encoders exist).

Panel A: per-class one-vs-rest AUROC, FM(s) vs CNN baseline (internal TCGA 5-fold CV)
Panel B: internal TCGA vs external CPTAC macro AUROC per encoder
Panel C: conformal accuracy-coverage curve (internal + external) per encoder

Usage:  python src/plot_summary.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CLASSES = ["POLE", "MMRd", "p53abn", "NSMP"]
# nicer display names + stable colour per encoder
NAMES = {"resnet50": "ResNet-50 (CNN)", "phikon2": "Phikon-v2 (FM)", "uni": "UNI (FM)"}
COLORS = {"resnet50": "#888888", "phikon2": "#1f77b4", "uni": "#d62728"}
MIL = "abmil"


def load(enc):
    f = RES / f"metrics_{enc}_{MIL}.json"
    e = RES / f"external_cptac_{enc}_{MIL}.json"
    if not f.exists():
        return None
    m = json.load(open(f))
    m["_external"] = json.load(open(e)) if e.exists() else None
    return m


def acc_cov(curve):
    cov = [p["coverage"] for p in curve]
    acc = [p["auto_classify_accuracy"] for p in curve]
    rate = [p["auto_classify_rate"] for p in curve]
    return np.array(cov), np.array(acc), np.array(rate)


def main():
    encs = [e for e in ["resnet50", "phikon2", "uni"] if (RES / f"metrics_{e}_{MIL}.json").exists()]
    data = {e: load(e) for e in encs}
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16, 4.6))

    # ---- Panel A: per-class AUROC ----
    x = np.arange(len(CLASSES)); w = 0.8 / max(1, len(encs))
    for i, e in enumerate(encs):
        pc = data[e].get("auroc_per_class", {})
        vals = [pc.get(c, np.nan) for c in CLASSES]
        axA.bar(x + i * w, vals, w, label=NAMES[e], color=COLORS[e])
    axA.set_xticks(x + w * (len(encs) - 1) / 2); axA.set_xticklabels(CLASSES)
    axA.axhline(0.5, ls="--", c="k", lw=0.8); axA.set_ylim(0.4, 1.0)
    axA.set_ylabel("AUROC (one-vs-rest)"); axA.set_title("A. Per-class subtype AUROC (TCGA 5-fold CV)")
    axA.legend(fontsize=8)

    # ---- Panel B: internal vs external macro AUROC ----
    xb = np.arange(len(encs))
    intern = [data[e]["test_auroc_ovr_macro"] for e in encs]
    extern = [data[e]["_external"]["auroc_ovr_macro"] if data[e]["_external"] else np.nan for e in encs]
    axB.bar(xb - 0.2, intern, 0.4, label="TCGA (internal CV)", color="#4c72b0")
    axB.bar(xb + 0.2, extern, 0.4, label="CPTAC (external)", color="#dd8452")
    axB.set_xticks(xb); axB.set_xticklabels([NAMES[e].split(" (")[0] for e in encs], fontsize=8)
    axB.axhline(0.5, ls="--", c="k", lw=0.8); axB.set_ylim(0.4, 1.0)
    axB.set_ylabel("macro AUROC"); axB.set_title("B. Internal vs external generalization")
    axB.legend(fontsize=8)

    # ---- Panel C: conformal accuracy-coverage ----
    for e in encs:
        if "accuracy_coverage_curve" in data[e]:
            cov, acc, rate = acc_cov(data[e]["accuracy_coverage_curve"])
            ok = ~np.isnan(acc)
            axC.plot(rate[ok], acc[ok], "-o", ms=3, color=COLORS[e], label=f"{NAMES[e]} (TCGA)")
        ext = data[e].get("_external")
        if ext and "accuracy_coverage_curve" in ext:
            cov, acc, rate = acc_cov(ext["accuracy_coverage_curve"])
            ok = ~np.isnan(acc)
            axC.plot(rate[ok], acc[ok], "--s", ms=3, color=COLORS[e], alpha=0.6,
                     label=f"{NAMES[e]} (CPTAC)")
    axC.set_xlabel("auto-classification rate (1 - deferral)")
    axC.set_ylabel("accuracy on auto-classified")
    axC.set_title("C. Conformal selective classification"); axC.legend(fontsize=7)
    axC.set_ylim(0.4, 1.02)

    fig.tight_layout()
    out = RES / "figure_main.png"
    fig.savefig(out, dpi=150)
    print(f"[saved] {out}  (encoders: {', '.join(encs)})")


if __name__ == "__main__":
    main()
