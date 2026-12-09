#!/usr/bin/env python
"""Figure 9: second demonstration task — MSI prediction in TCGA colorectal cancer.

Shows the same conformal triage pipeline, unchanged, on a different cancer and a
binary task: discrimination (FM vs CNN), conformal coverage validity, and the
test-saving accuracy-coverage trade-off. Establishes that the framework is
task-agnostic, not specific to endometrial four-class subtyping.

Run:  python src/make_fig9_crc.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.nature_style as ns
from src.models.conformal import calibrate, predict_sets, evaluate

ns.apply()
RES = ROOT / "results"
FIG = RES / "figures"
ENCS = ["resnet50", "phikon2"]
XENC = ns.ENC_NAME
COLORS = ns.ENC


def oof(e):
    f = RES / f"oof_crc_{e}_abmil.npz"
    return dict(np.load(f, allow_pickle=True)) if f.exists() else None


def boot_auroc(P, Y, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(Y); vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if 0 < Y[idx].sum() < n:
            vals.append(roc_auc_score(Y[idx], P[idx]))
    return roc_auc_score(Y, P), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def main():
    data = {e: oof(e) for e in ENCS}
    fig, ax = plt.subplots(2, 3, figsize=(7.8, 4.8)); ax = ax.ravel()
    for a in ax:
        a._nat_panel = True

    # (a) AUROC with 95% CI, FM vs CNN
    aur = {e: boot_auroc(data[e]["P_msi"], data[e]["Y_msi"]) for e in ENCS}
    y = np.arange(len(ENCS))
    ax[0].barh(y, [aur[e][0] for e in ENCS], color=[COLORS[e] for e in ENCS],
               xerr=[[aur[e][0]-aur[e][1] for e in ENCS], [aur[e][2]-aur[e][0] for e in ENCS]], capsize=3)
    ax[0].set_yticks(y); ax[0].set_yticklabels([XENC[e] for e in ENCS], fontsize=6)
    ax[0].set_xlim(0.5, 0.9); ax[0].axvline(0.5, ls="--", c="k", lw=.6)
    ax[0].set_title("CRC MSI AUROC (95% CI)"); ax[0].set_xlabel("AUROC")

    # (b) ROC curves
    for e in ENCS:
        fpr, tpr, _ = roc_curve(data[e]["Y_msi"], data[e]["P_msi"])
        ax[1].plot(fpr, tpr, color=COLORS[e], label=f"{XENC[e]} ({aur[e][0]:.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.6); ax[1].legend(loc="lower right")
    ax[1].set_title("ROC: MSI detection"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")

    # (c) conformal coverage validity (binary APS), best encoder
    be = "phikon2"
    P = data[be]["P_msi"]; Y = data[be]["Y_msi"]; P2 = np.stack([1 - P, P], 1)
    rng = np.random.default_rng(0); perm = rng.permutation(len(Y)); h = len(Y) // 2
    ci, ti = perm[:h], perm[h:]
    targets = np.linspace(0.5, 0.95, 10); emp = []
    for t in targets:
        q = calibrate(P2[ci], Y[ci], alpha=1 - t, method="aps")
        emp.append(evaluate(predict_sets(P2[ti], q, method="aps"), P2[ti], Y[ti])["coverage"])
    ax[2].plot([0.5, 0.95], [0.5, 0.95], "k--", lw=.8); ax[2].plot(targets, emp, "-o", ms=3, color=COLORS[be])
    ax[2].set_title(f"Coverage validity ({XENC[be]})"); ax[2].set_xlabel("target coverage"); ax[2].set_ylabel("empirical coverage")

    # (d) deferral rate vs target coverage (cost of demanding higher coverage)
    def defer_curve(e, seed=0):
        Pe = data[e]["P_msi"]; Ye = data[e]["Y_msi"]; P2e = np.stack([1 - Pe, Pe], 1)
        rng = np.random.default_rng(seed); pm = rng.permutation(len(Ye)); hh = len(Ye) // 2
        c, t = pm[:hh], pm[hh:]
        tg = np.linspace(0.5, 0.95, 10); dr = []
        for tt in tg:
            q = calibrate(P2e[c], Ye[c], alpha=1 - tt, method="aps")
            dr.append(evaluate(predict_sets(P2e[t], q, method="aps"), P2e[t], Ye[t])["defer_rate"])
        return tg, np.array(dr)
    for e in ENCS:
        tg, dr = defer_curve(e)
        ax[3].plot(tg, dr * 100, "-o", ms=2.5, color=COLORS[e], label=XENC[e])
    ax[3].set_title("Deferral vs target coverage"); ax[3].set_xlabel("target coverage (1−α)")
    ax[3].set_ylabel("deferred / 100 patients"); ax[3].legend(loc="upper left")

    # (e) reliability diagram for the MSI probability (calibration carries over)
    def relia(ax_, P, Y, color, label, bins=8, mincount=15):
        ed = np.linspace(0, 1, bins + 1); xs, ys, ns_ = [], [], []
        for lo, hi in zip(ed[:-1], ed[1:]):
            m = (P > lo) & (P <= hi)
            if m.sum() >= mincount:
                xs.append(P[m].mean()); ys.append(Y[m].mean()); ns_.append(int(m.sum()))
        ax_.plot([0, 1], [0, 1], "k--", lw=.8)
        ax_.plot(xs, ys, "-", lw=1.0, color=color)
        if ns_:
            ax_.scatter(xs, ys, s=8 + 30 * np.array(ns_) / max(ns_), color=color,
                        label=label, zorder=3, edgecolor="white", linewidth=0.4)
    for e in ENCS:
        relia(ax[4], data[e]["P_msi"], data[e]["Y_msi"], COLORS[e], XENC[e])
    ax[4].set_xlim(0, 1); ax[4].set_ylim(0, 1)
    ax[4].set_title("MSI calibration"); ax[4].set_xlabel("predicted P(MSI-H)"); ax[4].set_ylabel("observed frequency")
    ax[4].legend(loc="upper left")

    # (f) confusion at 0.5 threshold, best encoder
    cm = confusion_matrix(Y, (P >= 0.5).astype(int))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    ax[5].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for r0 in range(2):
        for c0 in range(2):
            ax[5].text(c0, r0, f"{cmn[r0,c0]:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if cmn[r0, c0] > 0.5 else "black")
    ax[5].set_xticks([0, 1]); ax[5].set_xticklabels(["MSS", "MSI-H"], fontsize=6)
    ax[5].set_yticks([0, 1]); ax[5].set_yticklabels(["MSS", "MSI-H"], fontsize=6)
    ax[5].set_title(f"Confusion ({XENC[be]})"); ax[5].set_xlabel("pred"); ax[5].set_ylabel("true")

    ns.finalize(fig); fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "figure9_crc.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(str(out).replace(".png", ".pdf"), bbox_inches="tight"); plt.close(fig)

    summ = {e: {"auroc": round(aur[e][0], 3), "ci": [round(aur[e][1], 3), round(aur[e][2], 3)]} for e in ENCS}
    json.dump(summ, open(RES / "crc_summary.json", "w"), indent=2)
    print(f"[saved] {out}")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
