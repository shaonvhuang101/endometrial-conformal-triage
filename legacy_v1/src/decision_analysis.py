#!/usr/bin/env python
"""Clinical-utility / health-economic analysis of the conformal triage rule (Figure 8).

Recasts the conformal accuracy-coverage trade-off into deployment terms a clinician
or lab director cares about:

  - molecular tests AVOIDED per 100 patients (auto-classified singletons),
  - subtype ERRORS introduced per 100 patients (wrong auto-classifications),
  - NET clinical benefit as a function of how error-averse the lab is,
  - a Vickers decision-curve analysis (DCA) for the p53abn detection sub-decision
    ("send this case for confirmatory p53/TP53 testing?"), which is the strongest
    and a genuinely binary clinical decision,
  - an illustrative cost / tissue / turnaround translation with stated assumptions.

All numbers come from the same out-of-fold predictions used elsewhere; the conformal
operating points are swept on a 50/50 case-level calibration/test split (the protocol
used throughout). Cost/turnaround constants are clearly-labelled illustrative inputs,
not claims.

Run:  python src/decision_analysis.py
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
from src.models.conformal import calibrate, predict_sets, evaluate

ns.apply()
RES = ROOT / "results"
FIG = RES / "figures"
ENCS = ["resnet50", "phikon2", "uni"]
XENC = ns.ENC_NAME
COLORS = ns.ENC
CLASSES = ["POLE", "MMRd", "p53abn", "NSMP"]

# ---- illustrative health-economic assumptions (clearly labelled; vary in legend) ----
PANEL_COST_USD = 600          # representative integrated ProMisE work-up (IHC + POLE seq)
TURNAROUND_DAYS = 14          # representative send-out turnaround for molecular testing


def oof(enc):
    f = RES / f"oof_{enc}_abmil.npz"
    return dict(np.load(f, allow_pickle=True)) if f.exists() else None


def operating_curve(P, Y, seed=0, n_alpha=40):
    """Sweep alpha; return arrays of (auto_rate, auto_acc, defer_rate) on a held-out half."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Y)); h = len(Y) // 2
    ci, ti = perm[:h], perm[h:]
    rates, accs, defers = [], [], []
    for a in np.linspace(0.02, 0.6, n_alpha):
        q = calibrate(P[ci], Y[ci], alpha=a, method="aps")
        s = predict_sets(P[ti], q, method="aps")
        m = evaluate(s, P[ti], Y[ti])
        rates.append(m["auto_classify_rate"])
        accs.append(m["auto_classify_accuracy"])
        defers.append(m["defer_rate"])
    return np.array(rates), np.array(accs), np.array(defers)


def dca_netbenefit(score, label, thresholds):
    """Vickers net benefit for a binary decision over threshold probabilities pt.
    NB = TP/N - FP/N * pt/(1-pt).  Returns model, treat-all, treat-none curves."""
    N = len(label); prev = label.mean()
    nb_model, nb_all = [], []
    for pt in thresholds:
        pred = score >= pt
        tp = np.sum(pred & (label == 1)) / N
        fp = np.sum(pred & (label == 0)) / N
        w = pt / (1 - pt)
        nb_model.append(tp - fp * w)
        nb_all.append(prev - (1 - prev) * w)
    return np.array(nb_model), np.array(nb_all), np.zeros_like(thresholds)


def main():
    curves = {e: operating_curve(oof(e)["P_subtype"], oof(e)["Y_subtype"]) for e in ENCS}
    fig, ax = ns.apply() or None, None
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.8))
    axes = axes.ravel()
    for a in axes:
        a._nat_panel = True

    # (a) molecular tests avoided per 100 patients vs the accuracy you demand of auto-calls
    for e in ENCS:
        r, acc, _ = curves[e]
        ok = ~np.isnan(acc)
        order = np.argsort(acc[ok])
        axes[0].plot(acc[ok][order] * 100, r[ok][order] * 100, "-o", ms=2.5,
                     color=COLORS[e], label=XENC[e])
    axes[0].set_xlabel("required auto-classification accuracy (%)")
    axes[0].set_ylabel("tests avoided / 100 patients")
    axes[0].set_title("Molecular tests saved"); axes[0].legend(loc="upper right")
    axes[0].set_xlim(60, 101)

    # (b) errors introduced per 100 patients vs required accuracy
    for e in ENCS:
        r, acc, _ = curves[e]
        ok = ~np.isnan(acc)
        err = r[ok] * (1 - acc[ok]) * 100
        order = np.argsort(acc[ok])
        axes[1].plot(acc[ok][order] * 100, err[order], "-o", ms=2.5, color=COLORS[e], label=XENC[e])
    axes[1].set_xlabel("required auto-classification accuracy (%)")
    axes[1].set_ylabel("misclassifications / 100")
    axes[1].set_title("Errors introduced"); axes[1].set_xlim(60, 101)

    # (c) Pareto trade-off: tests avoided vs errors introduced
    for e in ENCS:
        r, acc, _ = curves[e]
        ok = ~np.isnan(acc)
        avoided = r[ok] * 100; err = r[ok] * (1 - acc[ok]) * 100
        order = np.argsort(err)
        axes[2].plot(err[order], avoided[order], "-o", ms=2.5, color=COLORS[e], label=XENC[e])
    axes[2].set_xlabel("misclassifications / 100")
    axes[2].set_ylabel("tests avoided / 100")
    axes[2].set_title("Saving–error trade-off")

    # (d) net benefit vs error-aversion weight w (tests-avoided minus w*errors)
    ws = np.linspace(0, 30, 60)
    for e in ENCS:
        r, acc, _ = curves[e]
        ok = ~np.isnan(acc)
        avoided = r[ok] * 100; err = r[ok] * (1 - acc[ok]) * 100
        best = [np.max(avoided - w * err) for w in ws]
        axes[3].plot(ws, best, "-", color=COLORS[e], label=XENC[e])
    axes[3].axhline(0, c="k", lw=.6, ls="--")
    axes[3].set_xlabel("error-aversion weight w (tests per error)")
    axes[3].set_ylabel("net tests saved / 100")
    axes[3].set_title("Net benefit vs error aversion")

    # (e) Vickers decision-curve analysis for p53abn detection (binary, best encoder)
    be = "phikon2"
    o = oof(be); score = o["P_subtype"][:, 2]; label = (o["Y_subtype"] == 2).astype(int)
    pts = np.linspace(0.01, 0.6, 60)
    nb_m, nb_all, nb_none = dca_netbenefit(score, label, pts)
    axes[4].plot(pts, nb_m, "-", color=COLORS[be], label=f"model ({XENC[be]})")
    axes[4].plot(pts, nb_all, "-", color="#999999", label="test all")
    axes[4].plot(pts, nb_none, "--", color="k", lw=.8, label="test none")
    axes[4].set_ylim(min(-0.05, nb_m.min()), max(nb_m.max(), label.mean()) * 1.1)
    axes[4].set_xlabel("threshold probability")
    axes[4].set_ylabel("net benefit")
    axes[4].set_title("Decision curve: p53abn"); axes[4].legend(loc="upper right")

    # (f) illustrative cost + turnaround saved per 100 patients at >=85% accuracy operating point
    saved85, names = [], []
    for e in ENCS:
        r, acc, _ = curves[e]
        ok = (~np.isnan(acc)) & (acc >= 0.85)
        saved85.append((np.max(r[ok]) if ok.any() else 0.0) * 100)
        names.append(XENC[e])
    xb = np.arange(len(ENCS))
    axes[5].bar(xb, saved85, color=[COLORS[e] for e in ENCS], width=0.6)
    for i, v in enumerate(saved85):
        axes[5].text(i, v + 0.3, f"${v*PANEL_COST_USD:,.0f}\n{v:.0f} tests", ha="center",
                     va="bottom", fontsize=5)
    axes[5].set_xticks(xb); axes[5].set_xticklabels(names, fontsize=6)
    axes[5].set_ylabel("tests avoided / 100 (≥85% acc)")
    axes[5].set_title(f"Illustrative saving (@${PANEL_COST_USD}/test)")
    axes[5].set_ylim(0, max(saved85) * 1.35 + 1)

    ns.finalize(fig)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "figure8_decision.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(str(out).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

    # dump the numeric summary for the manuscript / tables
    summ = {}
    for e in ENCS:
        r, acc, _ = curves[e]
        for thr in (0.85, 0.90):
            ok = (~np.isnan(acc)) & (acc >= thr)
            rate = float(np.max(r[ok])) if ok.any() else 0.0
            summ[f"{e}_avoided_per100_acc{int(thr*100)}"] = round(rate * 100, 1)
            summ[f"{e}_usd_saved_per100_acc{int(thr*100)}"] = round(rate * 100 * PANEL_COST_USD)
    summ["_assumptions"] = {"panel_cost_usd": PANEL_COST_USD, "turnaround_days": TURNAROUND_DAYS}
    json.dump(summ, open(RES / "decision_summary.json", "w"), indent=2)
    print(f"[saved] {out}")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
