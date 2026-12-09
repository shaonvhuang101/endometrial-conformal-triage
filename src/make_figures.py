#!/usr/bin/env python
"""Main-text figures 1-5, 7, 8 and Supplementary Fig. S1 (revised version).

  Figure 1  Encoder benchmark, internal cross-validation            (unchanged data)
  Figure 2  External validation on CPTAC (20 final models per encoder)
  Figure 3  Calibration and reliability
  Figure 4  Conformal prediction sets: coverage, set size, singletons
  Figure 5  Class-conditional (Mondrian) vs marginal coverage
  Figure 6  Attention on H&E                                         [make_fig6_overlay.py]
  Figure 7  Feature space, auxiliary tasks and ablations
  Figure 8  Selective-risk control and decision analysis
  Fig. S1   Second task (colorectal MSI)

All numbers come from results/revision_summary.json (src/revision_analysis.py) and the
prediction files next to it.

Run:  python src/make_figures.py [--only F4,F8]
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.nature_style as ns

ns.apply()
RES = ROOT / "results"
FIG = RES / "figures"
CLASSES = ["POLE", "MMRd", "p53abn", "NSMP"]
NAMES = {"resnet50": "ResNet-50 (CNN)", "phikon2": "Phikon-v2 (FM)", "uni": "UNI (FM)"}
XENC = ns.ENC_NAME
COLORS = ns.ENC
CCOLOR = ns.CLS
ENCS = ["resnet50", "phikon2", "uni"]
S = None                                   # revision_summary.json, loaded in main()


# ---------- loaders ----------
def norm(P):
    P = np.asarray(P, dtype=np.float64)
    return P / P.sum(1, keepdims=True)


def oof(enc, mil="abmil"):
    o = dict(np.load(RES / f"oof_{enc}_{mil}.npz", allow_pickle=True))
    o["P_subtype"] = norm(o["P_subtype"])
    return o


def finals(enc, mil="abmil"):
    """All final-model prediction files of one encoder, ordered by seed."""
    files = sorted(glob.glob(str(RES / f"final_{enc}_{mil}_seed*.npz")),
                   key=lambda f: int(f.split("seed")[-1].split(".")[0]))
    return [dict(np.load(f, allow_pickle=True)) for f in files]


def stats():
    return json.load(open(RES / "stats_summary.json"))


def per_class_auroc(P, Y):
    return {c: roc_auc_score((Y == i).astype(int), P[:, i])
            for i, c in enumerate(CLASSES) if (Y == i).sum() and (Y != i).sum()}


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0; n = len(conf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return e


def reliability(ax, conf, correct, color, label, bins=10, mincount=8):
    """Reliability curve; bins with < mincount samples are dropped and marker area
    scales with bin count."""
    edges = np.linspace(0, 1, bins + 1); xs, ys, ns_ = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= mincount:
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns_.append(int(m.sum()))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.plot(xs, ys, "-", lw=1.0, color=color)
    if ns_:
        sizes = 8 + 30 * (np.array(ns_) / max(ns_))
        ax.scatter(xs, ys, s=sizes, color=color, label=label, zorder=3, edgecolor="white", linewidth=0.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def confmat(ax, cmn, cmap, title):
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=45, fontsize=6)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES, fontsize=6)
    for r in range(4):
        for c in range(4):
            ax.text(c, r, f"{cmn[r, c]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if cmn[r, c] > 0.5 else "black")
    ax.set_title(title); ax.set_ylabel("true"); ax.set_xlabel("pred")


def cm_norm(Y, pred):
    cm = confusion_matrix(Y, pred, labels=range(4))
    return cm / cm.sum(1, keepdims=True).clip(min=1)


def grid(n, ncol, w=2.6, h=2.3):
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow))
    axes = np.array(axes).reshape(-1)
    for a in axes:
        a._nat_panel = True
    return fig, axes


def save(fig, name, tight=True):
    FIG.mkdir(parents=True, exist_ok=True)
    ns.finalize(fig)
    if tight:
        fig.tight_layout()
    p = FIG / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    fig.savefig(str(p).replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {p}")


def enc_ticks(ax, encs=ENCS):
    ax.set_xticks(np.arange(len(encs))); ax.set_xticklabels([XENC[e] for e in encs], fontsize=6)


# ============== FIGURE 1: encoder benchmark (internal) ==============
def fig1():
    fig, ax = grid(9, 3)
    x = np.arange(4); w = 0.8 / len(ENCS)
    for i, e in enumerate(ENCS):
        o = oof(e)
        pc = per_class_auroc(o["P_subtype"], o["Y_subtype"])
        ax[0].bar(x + i * w, [pc.get(c, np.nan) for c in CLASSES], w, label=NAMES[e], color=COLORS[e])
    ax[0].set_xticks(x + w); ax[0].set_xticklabels(CLASSES); ax[0].axhline(0.5, ls="--", c="k", lw=.6)
    ax[0].set_ylim(0.4, 1); ax[0].set_title("Per-class AUROC"); ax[0].legend(); ax[0].set_ylabel("AUROC")

    macro = [S["internal"][e]["macro_auroc"] for e in ENCS]
    bacc = [S["internal"][e]["balanced_acc"] for e in ENCS]
    xb = np.arange(len(ENCS))
    ax[1].bar(xb - 0.2, macro, 0.4, label="macro AUROC", color=ns.NPG[3])
    ax[1].bar(xb + 0.2, bacc, 0.4, label="balanced acc", color=ns.NPG[0])
    enc_ticks(ax[1]); ax[1].axhline(0.5, ls="--", c="k", lw=.6)
    ax[1].axhline(0.25, ls=":", c="k", lw=.6); ax[1].set_ylim(0, 1); ax[1].set_title("Overall metrics"); ax[1].legend()

    best = "uni"
    o = oof(best)
    for i, c in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve((o["Y_subtype"] == i).astype(int), o["P_subtype"][:, i])
        ax[2].plot(fpr, tpr, color=CCOLOR[c], label=f"{c} ({auc(fpr, tpr):.2f})")
    ax[2].plot([0, 1], [0, 1], "k--", lw=.6); ax[2].legend(); ax[2].set_title(f"ROC per class ({XENC[best]})")
    ax[2].set_xlabel("FPR"); ax[2].set_ylabel("TPR")

    for j, e in enumerate(ENCS):
        o = oof(e)
        confmat(ax[3 + j], cm_norm(o["Y_subtype"], o["P_subtype"].argmax(1)), "Blues", f"Confusion: {XENC[e]}")

    o = oof(best)
    for i, c in enumerate(CLASSES):
        pr, rc, _ = precision_recall_curve((o["Y_subtype"] == i).astype(int), o["P_subtype"][:, i])
        ax[6].plot(rc, pr, color=CCOLOR[c], label=c)
    ax[6].set_title(f"PR per class ({XENC[best]})"); ax[6].set_xlabel("recall"); ax[6].set_ylabel("precision"); ax[6].legend()

    st = {r["encoder"]: r for r in stats() if r["cohort"].startswith("TCGA")}
    xerr = np.array([[macro[i] - st[e]["auroc_lo"] for i, e in enumerate(ENCS)],
                     [st[e]["auroc_hi"] - macro[i] for i, e in enumerate(ENCS)]])
    ax[7].barh([NAMES[e] for e in ENCS], macro, color=[COLORS[e] for e in ENCS], xerr=xerr, capsize=3)
    ax[7].set_xlim(0.5, 0.85); ax[7].set_title("Macro AUROC (95% CI)"); ax[7].axvline(0.5, ls="--", c="k", lw=.6)

    pred = o["P_subtype"].argmax(1)
    accs = [(pred[o["Y_subtype"] == i] == i).mean() for i in range(4)]
    ax[8].bar(CLASSES, accs, color=[CCOLOR[c] for c in CLASSES]); ax[8].set_ylim(0, 1)
    ax[8].set_title(f"Recall per class ({XENC[best]})")
    save(fig, "figure1_benchmark.png")


# ============== FIGURE 2: external validation (20 final models per encoder) ==============
def fig2():
    fig, ax = grid(7, 3)
    st_int = {r["encoder"]: r for r in stats() if r["cohort"].startswith("TCGA")}
    E = S["external_stats"]
    xb = np.arange(len(ENCS))
    intern = [S["internal"][e]["macro_auroc"] for e in ENCS]
    extern = [E["mean_over_models"][e]["macro_auroc"] for e in ENCS]
    ei = np.array([[intern[i] - st_int[e]["auroc_lo"] for i, e in enumerate(ENCS)],
                   [st_int[e]["auroc_hi"] - intern[i] for i, e in enumerate(ENCS)]])
    ee = np.array([[extern[i] - E["mean_over_models"][e]["macro_auroc_ci"][0] for i, e in enumerate(ENCS)],
                   [E["mean_over_models"][e]["macro_auroc_ci"][1] - extern[i] for i, e in enumerate(ENCS)]])
    ax[0].bar(xb - 0.2, intern, 0.4, yerr=ei, capsize=3, label="TCGA (internal CV)", color=ns.NPG[3])
    ax[0].bar(xb + 0.2, extern, 0.4, yerr=ee, capsize=3, label="CPTAC (external, mean of 20 models)", color=ns.NPG[0])
    rng = np.random.default_rng(0)
    for i, e in enumerate(ENCS):
        v = [p["macro_auroc"] for p in S["external"][e]["per_seed"]]
        ax[0].scatter(i + 0.2 + rng.uniform(-0.12, 0.12, len(v)), v, s=5, color="k", alpha=0.45, zorder=4, linewidths=0)
    enc_ticks(ax[0]); ax[0].set_ylim(0.4, 0.9)
    ax[0].axhline(0.5, ls="--", c="k", lw=.6); ax[0].legend(loc="upper left", fontsize=5)
    ax[0].set_title("Internal vs external macro AUROC"); ax[0].set_ylabel("macro AUROC")

    for i, e in enumerate(ENCS):
        v = np.array([p["macro_auroc"] for p in S["external"][e]["per_seed"]])
        gap = intern[i] - v
        ax[1].bar(i, gap.mean(), color=COLORS[e], width=0.6)
        ax[1].scatter(i + rng.uniform(-0.18, 0.18, len(gap)), gap, s=5, color="k", alpha=0.45, zorder=4, linewidths=0)
    ax[1].set_title("Internal − external gap"); ax[1].axhline(0, c="k", lw=.6)
    enc_ticks(ax[1]); ax[1].set_ylabel("Δ macro AUROC")

    x = np.arange(4); w = 0.8 / len(ENCS)
    for i, e in enumerate(ENCS):
        pcs = np.array([[p["auroc_per_class"][c] for c in CLASSES] for p in S["external"][e]["per_seed"]])
        m = pcs.mean(0)
        ax[2].bar(x + i * w, m, w, color=COLORS[e], label=XENC[e],
                  yerr=[m - pcs.min(0), pcs.max(0) - m], capsize=1.5, error_kw={"lw": 0.6})
    cn = S["cohorts"]["cptac_external"]["by_class"]
    ax[2].set_xticks(x + w); ax[2].set_xticklabels([f"{c}\n(n={cn[c]})" for c in CLASSES], fontsize=6)
    ax[2].axhline(0.5, ls="--", c="k", lw=.6)
    ax[2].set_ylim(0.2, 1.12); ax[2].set_title("External per-class AUROC")
    ax[2].legend(loc="upper center", ncol=3, fontsize=5, columnspacing=1.0, handlelength=1.2)

    for j, e in enumerate(ENCS):
        cms = [cm_norm(d["ext_Y_subtype"], norm(d["ext_P_subtype"]).argmax(1)) for d in finals(e)]
        confmat(ax[3 + j], np.mean(cms, 0), "Oranges", f"CPTAC confusion: {XENC[e]}")

    be = "phikon2"
    aucs = {c: [] for c in CLASSES}
    for d in finals(be):
        P, Y = norm(d["ext_P_subtype"]), d["ext_Y_subtype"]
        for i, c in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve((Y == i).astype(int), P[:, i])
            ax[6].plot(fpr, tpr, color=CCOLOR[c], lw=0.4, alpha=0.35)
            aucs[c].append(auc(fpr, tpr))
    for c in CLASSES:
        ax[6].plot([], [], color=CCOLOR[c], label=f"{c} ({np.mean(aucs[c]):.2f})")
    ax[6].plot([0, 1], [0, 1], "k--", lw=.6); ax[6].legend(); ax[6].set_title(f"CPTAC ROC ({XENC[be]}, 20 models)")
    ax[6].set_xlabel("FPR"); ax[6].set_ylabel("TPR")
    save(fig, "figure2_external.png")


# ============== FIGURE 3: calibration ==============
def fig3():
    fig, ax = grid(6, 3)
    for j, e in enumerate(ENCS):
        o = oof(e)
        conf = o["P_subtype"].max(1); correct = (o["P_subtype"].argmax(1) == o["Y_subtype"]).astype(float)
        reliability(ax[j], conf, correct, COLORS[e], XENC[e])
        ax[j].set_title(f"Reliability: {XENC[e]}"); ax[j].set_xlabel("confidence"); ax[j].set_ylabel("accuracy")
        ax[j].legend(loc="upper left")
    xb = np.arange(len(ENCS))
    ax[3].bar(xb - 0.2, [S["internal"][e]["ece"] for e in ENCS], 0.4, color=[COLORS[e] for e in ENCS], label="TCGA (internal CV)")
    em = [S["external"][e]["across_seeds"]["ece"]["mean"] for e in ENCS]
    lo = [em[i] - S["external"][e]["across_seeds"]["ece"]["min"] for i, e in enumerate(ENCS)]
    hi = [S["external"][e]["across_seeds"]["ece"]["max"] - em[i] for i, e in enumerate(ENCS)]
    ax[3].bar(xb + 0.2, em, 0.4, color=[COLORS[e] for e in ENCS], hatch="////", edgecolor="k", lw=.4,
              yerr=[lo, hi], capsize=2, error_kw={"lw": 0.6}, label="CPTAC (mean, range of 20 models)")
    enc_ticks(ax[3]); ax[3].set_title("Expected calibration error"); ax[3].set_ylabel("ECE")
    ax[3].legend(fontsize=5, loc="upper left")
    for e in ENCS:
        o = oof(e)
        ax[4].hist(o["P_subtype"].max(1), bins=20, histtype="step", lw=1.1, color=COLORS[e], label=XENC[e])
    ax[4].set_yscale("log")
    ax[4].set_title("Confidence histogram"); ax[4].set_xlabel("max softmax")
    ax[4].set_ylabel("count (log)"); ax[4].legend(loc="upper left")
    for e in ENCS:
        conf, corr = [], []
        for d in finals(e):
            P, Y = norm(d["ext_P_subtype"]), d["ext_Y_subtype"]
            conf.append(P.max(1)); corr.append((P.argmax(1) == Y).astype(float))
        reliability(ax[5], np.concatenate(conf), np.concatenate(corr), COLORS[e], XENC[e], mincount=20)
    ax[5].set_title("External reliability (CPTAC, 20 models pooled)"); ax[5].set_xlabel("confidence")
    ax[5].set_ylabel("accuracy"); ax[5].legend(loc="upper left")
    save(fig, "figure3_calibration.png")


# ============== FIGURE 4: conformal prediction sets ==============
def fig4():
    fig, ax = grid(6, 3)
    T = np.array(S["settings"]["targets"])
    # (a) internal coverage vs target, APS, 1,000 random splits
    for e in ENCS:
        r = S["internal"][e]["repeated"]["aps"]
        m = np.array([x["coverage_mean"] for x in r]); lo = np.array([x["coverage_p2.5"] for x in r]); hi = np.array([x["coverage_p97.5"] for x in r])
        ax[0].fill_between(T, lo, hi, color=COLORS[e], alpha=0.15, lw=0)
        ax[0].plot(T, m, "-o", ms=2.5, color=COLORS[e], label=XENC[e])
    ax[0].plot([0.5, 0.95], [0.5, 0.95], "k--", lw=.8)
    ax[0].set_title("Coverage, TCGA (internal)"); ax[0].set_xlabel("target coverage (1−α)"); ax[0].set_ylabel("empirical coverage")
    ax[0].legend(loc="lower right"); ax[0].set_ylim(0.38, 1.02)
    # (b) external coverage vs target, APS, 20 final models
    for e in ENCS:
        a = S["external"][e]["across_seeds"]["aps_sweep"]
        ax[1].fill_between(T, a["coverage_min"], a["coverage_max"], color=COLORS[e], alpha=0.15, lw=0)
        ax[1].plot(T, a["coverage_mean"], "-s", ms=2.5, color=COLORS[e], label=XENC[e])
    ax[1].plot([0.5, 0.95], [0.5, 0.95], "k--", lw=.8)
    ax[1].set_title("Coverage, CPTAC (TCGA-calibrated)"); ax[1].set_xlabel("target coverage (1−α)"); ax[1].set_ylabel("empirical coverage")
    ax[1].set_ylim(0.38, 1.02)
    # (c) mean set size vs target
    for e in ENCS:
        ax[2].plot(T, [x["set_size_mean"] for x in S["internal"][e]["repeated"]["aps"]], "-o", ms=2.5, color=COLORS[e])
        ax[2].plot(T, S["external"][e]["across_seeds"]["aps_sweep"]["set_size_mean"], "--s", ms=2.5, color=COLORS[e])
    ax[2].plot([], [], "-o", ms=2.5, color="k", label="TCGA"); ax[2].plot([], [], "--s", ms=2.5, color="k", label="CPTAC")
    ax[2].set_ylim(1, 4.1); ax[2].set_title("Mean prediction-set size"); ax[2].set_xlabel("target coverage (1−α)")
    ax[2].set_ylabel("classes per set (of 4)"); ax[2].legend(loc="upper left")
    # (d) set-size distribution at the 90% target, internal primary split
    xs = np.arange(1, 5); w = 0.8 / len(ENCS)
    for i, e in enumerate(ENCS):
        h = np.array(S["internal"][e]["split0"]["aps_90"]["set_size_hist"], float)
        ax[3].bar(xs + (i - 1) * w, h / h.sum(), w, color=COLORS[e], label=XENC[e])
    ax[3].set_xticks(xs); ax[3].set_xlabel("set size"); ax[3].set_ylabel("fraction of cases")
    ax[3].set_title("Set size at the 90% target (TCGA)"); ax[3].legend(loc="upper left")
    # (e) singleton fraction vs target
    for e in ENCS:
        ax[4].plot(T, [100 * x["auto_rate_mean"] for x in S["internal"][e]["repeated"]["aps"]], "-o", ms=2.5, color=COLORS[e])
        sw = np.array([[row["n_auto"] / row["n"] for row in p["aps_sweep"]] for p in S["external"][e]["per_seed"]])
        ax[4].plot(T, 100 * sw.mean(0), "--s", ms=2.5, color=COLORS[e])
    ax[4].plot([], [], "-o", ms=2.5, color="k", label="TCGA"); ax[4].plot([], [], "--s", ms=2.5, color="k", label="CPTAC")
    ax[4].set_title("Singleton sets"); ax[4].set_xlabel("target coverage (1−α)"); ax[4].set_ylabel("singleton sets (% of cases)")
    ax[4].legend(loc="upper right")
    # (f) accuracy among singletons vs nominal coverage: coverage is not selective accuracy
    for e in ENCS:
        acc = np.array([x["auto_acc_pooled"] for x in S["internal"][e]["repeated"]["aps"]])
        rate = np.array([x["auto_rate_mean"] for x in S["internal"][e]["repeated"]["aps"]])
        ok = rate >= 0.005
        ax[5].plot(T[ok], acc[ok], "-o", ms=2.5, color=COLORS[e])
        na = np.array([[row["n_auto"] for row in p["aps_sweep"]] for p in S["external"][e]["per_seed"]]).sum(0)
        nc = np.array([[row["n_auto_correct"] for row in p["aps_sweep"]] for p in S["external"][e]["per_seed"]]).sum(0)
        ok = na >= 0.005 * len(S["external"][e]["per_seed"]) * S["external"][e]["per_seed"][0]["n_ext"]
        ax[5].plot(T[ok], (nc / np.maximum(na, 1))[ok], "--s", ms=2.5, color=COLORS[e])
    ax[5].plot([0.5, 0.95], [0.5, 0.95], "k--", lw=.8)
    ax[5].set_ylim(0.3, 1.02); ax[5].set_title("Accuracy among singleton sets")
    ax[5].set_xlabel("target coverage (1−α)"); ax[5].set_ylabel("top-1 accuracy of singletons")
    save(fig, "figure4_conformal.png")


# ============== FIGURE 5: Mondrian conformal ==============
def fig5():
    fig, ax = grid(6, 3)
    CM, CO = ns.PAIR["marginal"], ns.PAIR["mondrian"]
    x = np.arange(4); w = 0.38
    for j, e in enumerate(ENCS):
        m = S["internal"][e]["repeated"]["mondrian"]
        ax[j].bar(x - w / 2, [m["marginal_cov_mean"][c] for c in CLASSES], w, color=CM)
        ax[j].bar(x + w / 2, [m["mondrian_cov_mean"][c] for c in CLASSES], w, color=CO)
        s0 = S["internal"][e]["split0"]
        ax[j].scatter(x - w / 2, [s0["aps_90"]["per_class"][c]["covered"] / s0["aps_90"]["per_class"][c]["n"] for c in CLASSES],
                      s=9, marker="D", color="k", zorder=4, linewidths=0)
        ax[j].scatter(x + w / 2, [s0["mondrian_90"]["per_class"][c]["covered"] / s0["mondrian_90"]["per_class"][c]["n"] for c in CLASSES],
                      s=9, marker="D", color="k", zorder=4, linewidths=0)
        ax[j].axhline(0.9, ls="--", c="k", lw=.8); ax[j].set_xticks(x); ax[j].set_xticklabels(CLASSES, fontsize=6)
        ax[j].set_ylim(0, 1.12); ax[j].set_title(f"Per-class coverage: {XENC[e]}"); ax[j].set_ylabel("coverage")
    xb = np.arange(len(ENCS))
    R = {e: S["internal"][e]["repeated"]["mondrian"] for e in ENCS}
    ax[3].bar(xb - w / 2, [R[e]["worst_class_marginal_mean"] for e in ENCS], w, color=CM)
    ax[3].bar(xb + w / 2, [R[e]["worst_class_mondrian_mean"] for e in ENCS], w, color=CO)
    ax[3].axhline(0.9, ls="--", c="k", lw=.8); enc_ticks(ax[3])
    ax[3].set_ylim(0, 1.12); ax[3].set_title("Worst-class coverage"); ax[3].set_ylabel("coverage")
    ax[4].bar(xb - w / 2, [R[e]["size_marginal_mean"] for e in ENCS], w, color=CM)
    ax[4].bar(xb + w / 2, [R[e]["size_mondrian_mean"] for e in ENCS], w, color=CO)
    enc_ticks(ax[4]); ax[4].set_ylim(0, 4.3); ax[4].set_title("Mean set size (cost)"); ax[4].set_ylabel("classes per set (of 4)")
    data, pos, cols = [], [], []
    for i, e in enumerate(ENCS):
        data += [R[e]["pole_marginal"], R[e]["pole_mondrian"]]; pos += [i - w / 2, i + w / 2]; cols += [CM, CO]
    bp = ax[5].boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                       medianprops={"color": "k", "lw": 0.8}, whis=(2.5, 97.5),
                       boxprops={"lw": 0.5}, whiskerprops={"lw": 0.5}, capprops={"lw": 0.5})
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c)
    ax[5].axhline(0.9, ls="--", c="k", lw=.8); enc_ticks(ax[5]); ax[5].set_xlim(-0.6, 2.6)
    ax[5].set_ylim(0, 1.12); ax[5].set_title("POLE coverage over 1,000 splits"); ax[5].set_ylabel("coverage")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CM), plt.Rectangle((0, 0), 1, 1, color=CO),
               plt.Line2D([0], [0], ls="--", c="k", lw=.8),
               plt.Line2D([0], [0], marker="D", c="k", ls="", ms=3)]
    fig.legend(handles, ["marginal", "Mondrian", "1−α = 0.90 target", "primary split"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), frameon=False)
    save(fig, "figure5_mondrian.png")


# ============== FIGURE 7: feature space, auxiliary tasks, ablations ==============
def slide_embedding(be):
    """2-D coordinates (PCA, t-SNE) of the slide-mean patch features of one encoder.

    Computed from the patch features when these are present (data/features/<encoder>/*.h5) and
    stored in results/embedding_<encoder>.npz; read from that file otherwise, so that the figure
    can be redrawn from the released files alone."""
    cache = RES / f"embedding_{be}.npz"
    files = sorted(glob.glob(str(ROOT / f"data/features/{be}/*.h5")))
    if not files:
        d = np.load(cache, allow_pickle=True)
        return d["pca"], d["tsne"], d["y"]
    import h5py
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    o = oof(be); case2y = {c: y for c, y in zip(o["cases"], o["Y_subtype"])}
    X, Yc, cases = [], [], []
    for f in files:
        case = "-".join(Path(f).stem.split("-")[:3])
        if case in case2y:
            with h5py.File(f, "r") as h:
                X.append(h["features"][:].mean(0)); Yc.append(case2y[case]); cases.append(case)
    X = np.array(X); Yc = np.array(Yc)
    Z = PCA(n_components=2).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-6))
    Z2 = TSNE(n_components=2, init="pca", perplexity=30, random_state=0).fit_transform(X)
    np.savez_compressed(cache, pca=Z, tsne=Z2, y=Yc, cases=np.array(cases))
    return Z, Z2, Yc


def fig7():
    fig, ax = grid(8, 3)
    be = "phikon2"
    Z, Z2, Yc = slide_embedding(be)
    for i, c in enumerate(CLASSES):
        m = Yc == i; ax[0].scatter(Z[m, 0], Z[m, 1], s=8, color=CCOLOR[c], label=c, alpha=0.6)
    ax[0].legend(); ax[0].set_title(f"Slide-mean PCA ({XENC[be]})")
    for i, c in enumerate(CLASSES):
        m = Yc == i; ax[1].scatter(Z2[m, 0], Z2[m, 1], s=8, color=CCOLOR[c], alpha=0.6)
    ax[1].set_title(f"t-SNE ({XENC[be]})")

    xb = np.arange(len(ENCS))
    for k, (key, ttl) in enumerate((("auroc_msi", "MSI-high AUROC (aux)"), ("auroc_tp53", "TP53 AUROC (aux)"))):
        a = ax[2 + k]
        a.bar(xb - 0.2, [S["internal"][e][key] for e in ENCS], 0.4, label="TCGA", color=ns.NPG[3])
        em = np.array([S["external"][e]["across_seeds"][key]["mean"] for e in ENCS])
        lo = em - np.array([S["external"][e]["across_seeds"][key]["min"] for e in ENCS])
        hi = np.array([S["external"][e]["across_seeds"][key]["max"] for e in ENCS]) - em
        a.bar(xb + 0.2, em, 0.4, label="CPTAC (20 models)", color=ns.NPG[0], yerr=[lo, hi], capsize=2, error_kw={"lw": 0.6})
        enc_ticks(a); a.axhline(0.5, ls="--", c="k", lw=.6); a.set_ylim(0.4, 1); a.set_title(ttl); a.legend(fontsize=5)
    o = oof(be)
    fpr, tpr, _ = roc_curve(o["Y_msi"], o["P_msi"]); ax[4].plot(fpr, tpr, color=ns.NPG[3], label=f"MSI ({auc(fpr, tpr):.2f})")
    fpr, tpr, _ = roc_curve(o["Y_p53"], o["P_p53"]); ax[4].plot(fpr, tpr, color=ns.NPG[0], label=f"TP53 ({auc(fpr, tpr):.2f})")
    ax[4].plot([0, 1], [0, 1], "k--", lw=.6); ax[4].legend(); ax[4].set_title(f"Aux ROC ({XENC[be]})"); ax[4].set_xlabel("FPR"); ax[4].set_ylabel("TPR")

    MILN = {"abmil": "ABMIL", "transmil": "TransMIL"}; hatch = {"abmil": "", "transmil": "////"}; w = 0.38
    vals = {"abmil": [S["internal"][e]["macro_auroc"] for e in ENCS],
            "transmil": [S["internal_transmil"][e]["macro_auroc"] for e in ENCS]}
    for k, mil in enumerate(("abmil", "transmil")):
        ax[5].bar(xb + (k - 0.5) * w, vals[mil], w, label=MILN[mil], color=[COLORS[e] for e in ENCS], hatch=hatch[mil], edgecolor="k", lw=.4)
    enc_ticks(ax[5]); ax[5].set_ylim(0.5, 0.8); ax[5].axhline(0.5, ls="--", c="k", lw=.6)
    ax[5].set_title("MIL ablation: internal AUROC"); ax[5].legend()
    nseed = S["external_transmil"][ENCS[0]]["n_seeds"]
    for k, mil in enumerate(("abmil", "transmil")):
        src = S["external"] if mil == "abmil" else S["external_transmil"]
        v = np.array([[p["macro_auroc"] for p in src[e]["per_seed"][:nseed]] for e in ENCS])
        m = v.mean(1)
        ax[6].bar(xb + (k - 0.5) * w, m, w, label=MILN[mil], color=[COLORS[e] for e in ENCS], hatch=hatch[mil], edgecolor="k", lw=.4,
                  yerr=[m - v.min(1), v.max(1) - m], capsize=2, error_kw={"lw": 0.6})
    enc_ticks(ax[6]); ax[6].set_ylim(0.5, 0.8); ax[6].axhline(0.5, ls="--", c="k", lw=.6)
    ax[6].set_title(f"MIL ablation: external AUROC ({nseed} models)"); ax[6].legend()

    ft = S.get("finetune")
    if ft:
        arms = ["frozen", "top2", "all"]; lab = ["frozen", "top-2 blocks", "all blocks"]
        cols = [ns.NPG[3], ns.NPG[0], ns.NPG[2]]
        rng = np.random.default_rng(0)
        for i, a in enumerate(arms):
            v = [r["auroc"] for r in ft["runs"] if r["arm"] == a]
            ax[7].bar(i, np.mean(v), color=cols[i], width=0.6)
            ax[7].scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=9, color="k", zorder=4, linewidths=0)
        ax[7].set_xticks(range(3)); ax[7].set_xticklabels(lab, fontsize=6)
        ax[7].set_ylim(0.4, 0.75); ax[7].axhline(0.5, ls="--", c="k", lw=.6)
        ax[7].set_title("Backbone fine-tuning (Phikon-v2, 160 slides)"); ax[7].set_ylabel("macro AUROC")
    save(fig, "figure7_features_ablation.png")


# ============== FIGURE 8: selective-risk control and decision analysis ==============
def dca_netbenefit(score, label, thresholds):
    N = len(label); prev = label.mean(); nb_model, nb_all = [], []
    for pt in thresholds:
        pred = score >= pt
        tp = np.sum(pred & (label == 1)) / N; fp = np.sum(pred & (label == 0)) / N
        wt = pt / (1 - pt)
        nb_model.append(tp - fp * wt); nb_all.append(prev - (1 - prev) * wt)
    return np.array(nb_model), np.array(nb_all)


def fig8():
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.8)); ax = axes.ravel()
    for a in ax:
        a._nat_panel = True
    RS = np.array(S["settings"]["r_stars"])

    def acc_cov(a, key_curve, key_sgr, title, ymin):
        for e in ENCS:
            c = S["internal"][e]["split0"][key_curve]
            n = np.array(c["n_auto"], float); k = np.array(c["n_correct"], float)
            ok = n >= 10
            a.plot(100 * n[ok] / n[-1], k[ok] / n[ok], "-", color=COLORS[e], label=XENC[e])
            for row in S["internal"][e]["split0"][key_sgr]:
                if row["certified"] and row["r_star"] in (0.15, 0.20, 0.40, 0.45) and row["test_n_auto"] < 0.95 * row["test_n"]:
                    a.scatter(100 * row["test_auto_rate"], row["test_auto_acc"], marker="*", s=42, color=COLORS[e],
                              edgecolor="k", linewidth=0.4, zorder=5)
                    a.annotate(f"≤{row['r_star']:.2f}", (100 * row["test_auto_rate"], row["test_auto_acc"]),
                               textcoords="offset points", xytext=(4, 3), fontsize=5)
        a.set_xlabel("auto-classified (% of held-out cases)"); a.set_ylabel("accuracy among auto-classified")
        a.set_ylim(ymin, 1.01); a.set_title(title)
    acc_cov(ax[0], "softmax_response_curve", "sgr_4class", "Four-class: accuracy vs auto-classified", 0.4)
    acc_cov(ax[1], "p53_binary_curve", "sgr_p53_binary", "p53abn vs rest: accuracy vs auto-classified", 0.6)

    for e in ENCS:
        ax[2].plot(RS, [100 * r["frac_splits_certified"] for r in S["internal"][e]["repeated"]["sgr_4class"]], "-o", ms=2.5, color=COLORS[e])
        ax[2].plot(RS, [100 * r["frac_splits_certified"] for r in S["internal"][e]["repeated"]["sgr_p53_binary"]], "--s", ms=2.5, color=COLORS[e])
    ax[2].set_xlabel("target selective error r*"); ax[2].set_ylabel("splits with a certified rule (%)")
    ax[2].set_title("Certification rate (1,000 splits)")

    for e in ENCS:
        ax[3].plot(RS, [100 * r["test_auto_rate_mean"] for r in S["internal"][e]["repeated"]["sgr_4class"]], "-o", ms=2.5, color=COLORS[e])
        ax[3].plot(RS, [100 * r["test_auto_rate_mean"] for r in S["internal"][e]["repeated"]["sgr_p53_binary"]], "--s", ms=2.5, color=COLORS[e])
    ax[3].set_xlabel("target selective error r*"); ax[3].set_ylabel("auto-classified (% of held-out cases)")
    ax[3].set_title("Certified auto-classification")

    be = "phikon2"
    o = oof(be); score = o["P_subtype"][:, 2]; label = (o["Y_subtype"] == 2).astype(int)
    pts = np.linspace(0.01, 0.6, 60)
    nb_m, nb_all = dca_netbenefit(score, label, pts)
    ax[4].plot(pts, nb_m, "-", color=COLORS[be], label=f"model ({XENC[be]})")
    ax[4].plot(pts, nb_all, "-", color="#999999", label="test all")
    ax[4].plot(pts, np.zeros_like(pts), "--", color="k", lw=.8, label="test none")
    ax[4].set_ylim(min(-0.05, nb_m.min()), max(nb_m.max(), label.mean()) * 1.1)
    ax[4].set_xlabel("threshold probability"); ax[4].set_ylabel("net benefit")
    ax[4].set_title("Decision curve: p53abn"); ax[4].legend(loc="upper right")

    for e in ENCS:
        rows = S["external"][e]["across_seeds"]["sgr_p53_binary"]
        xs = [r["r_star"] for r in rows if r["ext_auto_pooled"][1] >= 30]
        ys = [1 - r["ext_acc_pooled"] for r in rows if r["ext_auto_pooled"][1] >= 30]
        ax[5].plot(xs, ys, "-s", ms=2.5, color=COLORS[e], label=XENC[e])
    ax[5].plot([0.1, 0.5], [0.1, 0.5], "k--", lw=.8)
    ax[5].set_xlabel("target selective error r* (TCGA-certified)"); ax[5].set_ylabel("observed error on CPTAC")
    ax[5].set_title("p53abn vs rest: transfer to CPTAC"); ax[5].set_ylim(0, 0.5)
    handles = [plt.Line2D([0], [0], color=COLORS[e], lw=1.2) for e in ENCS] + [
        plt.Line2D([0], [0], color="k", ls="-", marker="o", ms=2.5, lw=1.0),
        plt.Line2D([0], [0], color="k", ls="--", marker="s", ms=2.5, lw=1.0),
        plt.Line2D([0], [0], color="w", marker="*", markerfacecolor="#bbbbbb", markeredgecolor="k", ms=7, lw=0)]
    fig.legend(handles, [XENC[e] for e in ENCS] + ["four-class (c, d)", "p53abn vs rest (c, d)",
                                                    "certified rule, primary split (bound on error)"],
               loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=6,
               columnspacing=1.2, handlelength=1.6)
    save(fig, "figure8_selective.png")


# ============== SUPPLEMENTARY FIG. S1: second task (CRC MSI) ==============
def figS1():
    from src.models.conformal import calibrate, evaluate, predict_sets  # noqa: F401
    encs = ["resnet50", "phikon2"]
    data = {e: dict(np.load(RES / f"oof_crc_{e}_abmil.npz", allow_pickle=True)) for e in encs}
    fig, ax = plt.subplots(2, 3, figsize=(7.8, 4.8)); ax = ax.ravel()
    for a in ax:
        a._nat_panel = True
    y = np.arange(len(encs))
    au = [S["crc"][e]["auroc"] for e in encs]
    ax[0].barh(y, au, color=[COLORS[e] for e in encs],
               xerr=[[au[i] - S["crc"][e]["auroc_ci"][0] for i, e in enumerate(encs)],
                     [S["crc"][e]["auroc_ci"][1] - au[i] for i, e in enumerate(encs)]], capsize=3)
    ax[0].set_yticks(y); ax[0].set_yticklabels([XENC[e] for e in encs], fontsize=6)
    ax[0].set_xlim(0.5, 0.9); ax[0].axvline(0.5, ls="--", c="k", lw=.6)
    ax[0].set_title("CRC MSI AUROC (95% CI)"); ax[0].set_xlabel("AUROC")
    for e in encs:
        fpr, tpr, _ = roc_curve(data[e]["Y_msi"], data[e]["P_msi"])
        ax[1].plot(fpr, tpr, color=COLORS[e], label=f"{XENC[e]} ({auc(fpr, tpr):.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.6); ax[1].legend(loc="lower right")
    ax[1].set_title("ROC: MSI detection"); ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")
    T = np.array(S["settings"]["targets"])
    for e in encs:
        r = S["crc"][e]["repeated"]
        m = np.array([x["coverage_mean"] for x in r]); lo = [x["coverage_p2.5"] for x in r]; hi = [x["coverage_p97.5"] for x in r]
        ax[2].fill_between(T, lo, hi, color=COLORS[e], alpha=0.15, lw=0)
        ax[2].plot(T, m, "-o", ms=2.5, color=COLORS[e], label=XENC[e])
        ax[3].plot(T, [100 * (1 - x["auto_rate_mean"]) for x in r], "-o", ms=2.5, color=COLORS[e], label=XENC[e])
    ax[2].plot([0.5, 0.95], [0.5, 0.95], "k--", lw=.8); ax[2].set_ylim(0.45, 1.02)
    ax[2].set_title("Coverage (1,000 splits)"); ax[2].set_xlabel("target coverage (1−α)"); ax[2].set_ylabel("empirical coverage")
    ax[2].legend(loc="lower right")
    ax[3].set_title("Deferral vs target coverage"); ax[3].set_xlabel("target coverage (1−α)")
    ax[3].set_ylabel("deferred (% of cases)")

    def relia(ax_, P, Y, color, label, bins=8, mincount=15):
        ed = np.linspace(0, 1, bins + 1); xs, ys, ns_ = [], [], []
        for lo, hi in zip(ed[:-1], ed[1:]):
            m = (P > lo) & (P <= hi)
            if m.sum() >= mincount:
                xs.append(P[m].mean()); ys.append(Y[m].mean()); ns_.append(int(m.sum()))
        ax_.plot([0, 1], [0, 1], "k--", lw=.8); ax_.plot(xs, ys, "-", lw=1.0, color=color)
        if ns_:
            ax_.scatter(xs, ys, s=8 + 30 * np.array(ns_) / max(ns_), color=color, label=label, zorder=3,
                        edgecolor="white", linewidth=0.4)
    for e in encs:
        relia(ax[4], data[e]["P_msi"], data[e]["Y_msi"], COLORS[e], XENC[e])
    ax[4].set_xlim(0, 1); ax[4].set_ylim(0, 1)
    ax[4].set_title("MSI calibration"); ax[4].set_xlabel("predicted P(MSI-H)"); ax[4].set_ylabel("observed frequency")
    ax[4].legend(loc="upper left")
    P, Y = data["phikon2"]["P_msi"], data["phikon2"]["Y_msi"]
    cm = confusion_matrix(Y, (P >= 0.5).astype(int)); cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    ax[5].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for r0 in range(2):
        for c0 in range(2):
            ax[5].text(c0, r0, f"{cmn[r0, c0]:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if cmn[r0, c0] > 0.5 else "black")
    ax[5].set_xticks([0, 1]); ax[5].set_xticklabels(["MSS", "MSI-H"], fontsize=6)
    ax[5].set_yticks([0, 1]); ax[5].set_yticklabels(["MSS", "MSI-H"], fontsize=6)
    ax[5].set_title(f"Confusion ({XENC['phikon2']})"); ax[5].set_xlabel("pred"); ax[5].set_ylabel("true")
    save(fig, "figureS1_crc.png")


FIGS = {"F1": fig1, "F2": fig2, "F3": fig3, "F4": fig4, "F5": fig5, "F7": fig7, "F8": fig8, "S1": figS1}


def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    S = json.load(open(RES / "revision_summary.json"))
    for k in (args.only.split(",") if args.only else list(FIGS)):
        try:
            FIGS[k]()
        except Exception as ex:
            import traceback
            print(f"[FAIL] {k}: {ex}"); traceback.print_exc()


if __name__ == "__main__":
    main()
