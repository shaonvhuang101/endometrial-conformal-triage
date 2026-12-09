#!/usr/bin/env python
"""Plot the accuracy-vs-coverage / cost-saving curve from a metrics JSON.

This is the headline figure: as we tighten the conformal threshold, more cases
are auto-classified (higher coverage) but at lower accuracy; the deferred
fraction is the molecular-testing workload saved.

Usage:
  python src/plot_results.py --metrics results/metrics_resnet50_abmil.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    m = json.load(open(args.metrics))
    curve = m.get("accuracy_coverage_curve")
    if not curve:
        print("no accuracy_coverage_curve in metrics (need a run with cal>=4, test>=1)")
        return

    auto = [r["auto_classify_rate"] for r in curve]
    acc = [r["auto_classify_accuracy"] for r in curve]
    defer = [r["defer_rate"] for r in curve]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(auto, acc, "o-", color="#2b6cb0")
    ax[0].set_xlabel("Auto-classify coverage (fraction of cases)")
    ax[0].set_ylabel("Accuracy on auto-classified cases")
    ax[0].set_title("Accuracy vs coverage (conformal triage)")
    ax[0].grid(alpha=0.3)

    ax[1].plot([r["alpha"] for r in curve], defer, "s-", color="#c05621")
    ax[1].set_xlabel("Target miscoverage α")
    ax[1].set_ylabel("Deferred to molecular testing (fraction)")
    ax[1].set_title("Molecular-testing workload deferred")
    ax[1].grid(alpha=0.3)

    fig.suptitle(f"EC molecular subtyping triage — {m.get('encoder')}/{m.get('mil')}")
    fig.tight_layout()
    out = args.out or str(Path(args.metrics).with_suffix(".png"))
    fig.savefig(out, dpi=150)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
