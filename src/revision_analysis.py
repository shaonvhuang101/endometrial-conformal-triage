#!/usr/bin/env python
"""All conformal / selective-prediction analyses reported in the revised paper.

Reads   results/oof_<enc>_<mil>.npz               pooled out-of-fold predictions (TCGA)
        results/final_<enc>_<mil>_seed<k>.npz     final-model predictions (TCGA-cal, CPTAC)
        results/oof_crc_<enc>_abmil.npz           second task (TCGA colorectal, MSI)
        results/finetune_phikon2_<arm>_seed<k>.json
Writes  results/revision_summary.json  (every number quoted in the text and tables;
        src/make_tables.py turns it into the supplementary tables, results/tables/*.csv)

Run:  python src/revision_analysis.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.conformal import (binom_upper, calibrate, calibrate_mondrian, evaluate,
                                   per_class_coverage, predict_sets, predict_sets_mondrian,
                                   selective_eval, sgr_threshold)

RES = ROOT / "results"
TAB = RES / "tables"
CLASSES = ["POLE", "MMRd", "p53abn", "NSMP"]
ENCS = ["resnet50", "phikon2", "uni"]
TARGETS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
R_STARS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
DELTA = 0.10
N_SPLITS = 1000


# ------------------------------------------------------------------ helpers
def cp_ci(k, n, level=0.95):
    """Clopper-Pearson two-sided interval for a binomial proportion."""
    if n == 0:
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def norm(P):
    P = np.asarray(P, dtype=np.float64)
    return P / P.sum(1, keepdims=True)


def half_split(n, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    h = n // 2
    return perm[:h], perm[h:]


def macro_auroc(P, Y):
    return float(roc_auc_score(Y, P, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))


def ece(P, Y, bins=10):
    conf = P.max(1); correct = (P.argmax(1) == Y).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            e += m.sum() / len(conf) * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def boot_ci(fn, n, B=2000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        b = rng.integers(0, n, n)
        try:
            v = fn(b)
        except Exception:
            continue
        if v is not None and not np.isnan(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_boot(Pa, Pb, Y, B=2000, seed=0):
    """Paired case-level bootstrap of the macro-AUROC difference a - b."""
    rng = np.random.default_rng(seed); n = len(Y); d = []
    for _ in range(B):
        b = rng.integers(0, n, n)
        if len(set(Y[b])) < 4:
            continue
        d.append(macro_auroc(Pa[b], Y[b]) - macro_auroc(Pb[b], Y[b]))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta": macro_auroc(Pa, Y) - macro_auroc(Pb, Y),
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_two_sided": float(min(1.0, p))}


def conf_stats(Pc, Yc, Pt, Yt, alpha, method="aps"):
    q = calibrate(Pc, Yc, alpha=alpha, method=method)
    s = predict_sets(Pt, q, method=method)
    ev = evaluate(s, Pt, Yt)
    ev["qhat"] = q
    ev["trivial"] = bool(method == "aps" and q >= 1.0)
    ev["coverage_ci"] = cp_ci(ev["n_covered"], ev["n"])
    ev["set_size_hist"] = np.bincount(s.sum(1), minlength=Pt.shape[1] + 1)[1:].tolist()
    return ev, s


def sweep(Pc, Yc, Pt, Yt, method="aps", targets=TARGETS):
    rows = []
    for t in targets:
        ev, _ = conf_stats(Pc, Yc, Pt, Yt, 1 - t, method)
        ev["target"] = t
        rows.append(ev)
    return rows


def sgr_block(conf_c, corr_c, conf_t, corr_t, r_stars=R_STARS, delta=DELTA):
    out = []
    for r in r_stars:
        g = sgr_threshold(conf_c, corr_c, r, delta=delta)
        t = selective_eval(conf_t, corr_t, g["theta"])
        out.append({"r_star": r, "certified": g["certified"], "cal_n": int(len(conf_c)),
                    "cal_n_sel": g["n_sel"], "cal_n_err": g["n_err"], "bound": g["bound"],
                    "theta": g["theta"], "k_tests": g["k_tests"],
                    "test_n": t["n"], "test_n_auto": t["n_auto"],
                    "test_n_correct": t["n_auto_correct"],
                    "test_auto_rate": t["auto_rate"], "test_auto_acc": t["auto_accuracy"],
                    "test_acc_ci": cp_ci(t["n_auto_correct"], t["n_auto"])})
    return out


def p53_binary(P, Y):
    """Binary 'p53abn vs not' read off the four-class head."""
    p = norm(P)[:, 2]
    yb = (np.asarray(Y) == 2).astype(int)
    pred = (p >= 0.5).astype(int)
    return np.maximum(p, 1 - p), (pred == yb), pred, yb


# ------------------------------------------------------------------ cohorts
def cohorts():
    lab = pd.read_csv(ROOT / "data/labels/labels.csv")
    o = np.load(RES / "oof_phikon2_abmil.npz", allow_pickle=True)
    modelled = set(o["cases"].tolist())
    lab["modelled"] = lab["case"].isin(modelled)
    out = {"tcga_label_table": {"n": int(len(lab)),
                                "by_class": lab["promise"].value_counts().reindex(CLASSES).astype(int).to_dict()},
           "tcga_modelled": {"n": int(lab["modelled"].sum()),
                             "by_class": lab[lab.modelled]["promise"].value_counts().reindex(CLASSES).astype(int).to_dict(),
                             "msi_high": int(lab[lab.modelled]["msi_high"].sum()),
                             "tp53_mut": int(lab[lab.modelled]["tp53_mut"].sum())},
           "tcga_labelled_without_slide": {"n": int((~lab["modelled"]).sum()),
                                           "by_class": lab[~lab.modelled]["promise"].value_counts().reindex(CLASSES).fillna(0).astype(int).to_dict()}}
    lc = pd.read_csv(ROOT / "data/labels/labels_cptac.csv")
    f = sorted(glob.glob(str(RES / "final_phikon2_abmil_seed0.npz")))
    if f:
        e = np.load(f[0], allow_pickle=True)
        ext_cases = set(e["ext_cases"].tolist())
        lc = lc[lc["case"].isin(ext_cases)]
    out["cptac_external"] = {"n": int(len(lc)),
                             "by_class": lc["promise"].value_counts().reindex(CLASSES).astype(int).to_dict()}
    crc = np.load(RES / "oof_crc_phikon2_abmil.npz", allow_pickle=True)
    out["crc"] = {"n": int(len(crc["Y_msi"])), "msi_high": int(crc["Y_msi"].sum())}
    return out


# ------------------------------------------------------------------ internal
def internal(enc, mil="abmil", suffix=""):
    o = np.load(RES / f"oof_{enc}_{mil}{suffix}.npz", allow_pickle=True)
    P, Y = norm(o["P_subtype"]), o["Y_subtype"]
    n = len(Y)
    out = {"n": int(n), "class_counts": np.bincount(Y, minlength=4).tolist()}

    # ---- discrimination / calibration (unchanged by the revision) ----
    out["macro_auroc"] = macro_auroc(P, Y)
    out["macro_auroc_ci"] = boot_ci(lambda b: macro_auroc(P[b], Y[b]) if len(set(Y[b])) == 4 else None, n)
    out["balanced_acc"] = float(balanced_accuracy_score(Y, P.argmax(1)))
    out["top1_acc"] = float((P.argmax(1) == Y).mean())
    rank = np.argsort(-P, 1)
    out["topk_acc"] = [float((rank[:, :k] == Y[:, None]).any(1).mean()) for k in (1, 2, 3)]
    out["true_class_ranked_last"] = float((rank[:, 3] == Y).mean())
    out["auroc_per_class"] = {c: float(roc_auc_score((Y == i).astype(int), P[:, i])) for i, c in enumerate(CLASSES)}
    out["recall_per_class"] = {c: float((P.argmax(1)[Y == i] == i).mean()) for i, c in enumerate(CLASSES)}
    out["ece"] = ece(P, Y)
    out["max_prob_gt_0.99"] = float((P.max(1) > 0.99).mean())
    if "P_msi" in o.files:
        out["auroc_msi"] = float(roc_auc_score(o["Y_msi"], o["P_msi"]))
        out["auroc_tp53"] = float(roc_auc_score(o["Y_p53"], o["P_p53"]))

    # ---- primary split (seed 0, the split used throughout) ----
    ci, ti = half_split(n, 0)
    out["split0"] = {"n_cal": int(len(ci)), "n_test": int(len(ti)),
                     "cal_class_counts": np.bincount(Y[ci], minlength=4).tolist(),
                     "test_class_counts": np.bincount(Y[ti], minlength=4).tolist()}
    for meth in ("aps", "lac"):
        ev, s = conf_stats(P[ci], Y[ci], P[ti], Y[ti], 0.10, meth)
        cov, k, nk = per_class_coverage(s, Y[ti], counts=True)
        ev["per_class"] = {c: {"covered": int(k[i]), "n": int(nk[i])} for i, c in enumerate(CLASSES)}
        out["split0"][f"{meth}_90"] = ev
        out["split0"][f"{meth}_sweep"] = sweep(P[ci], Y[ci], P[ti], Y[ti], meth)
    # Mondrian (APS)
    qm = calibrate_mondrian(P[ci], Y[ci], alpha=0.10)
    sm = predict_sets_mondrian(P[ti], qm)
    cov, k, nk = per_class_coverage(sm, Y[ti], counts=True)
    evm = evaluate(sm, P[ti], Y[ti])
    evm["qhat_per_class"] = qm.tolist()
    evm["per_class"] = {c: {"covered": int(k[i]), "n": int(nk[i])} for i, c in enumerate(CLASSES)}
    out["split0"]["mondrian_90"] = evm

    # ---- exploratory accuracy-coverage curves on the held-out half (descriptive) ----
    curve = []
    for a in np.round(np.linspace(0.02, 0.60, 59), 3):
        ev, _ = conf_stats(P[ci], Y[ci], P[ti], Y[ti], float(a), "aps")
        curve.append({"alpha": float(a), "n_auto": ev["n_auto"], "n_correct": ev["n_auto_correct"],
                      "coverage": ev["coverage"]})
    out["split0"]["aps_singleton_curve"] = curve
    best = {}
    for thr in (0.85, 0.90):                         # label-informed choice, as in the first version
        ok = [c for c in curve if c["n_auto"] and c["n_correct"] / c["n_auto"] >= thr]
        b = max(ok, key=lambda c: c["n_auto"]) if ok else None
        best[f"acc>={thr:.2f}"] = b
    out["split0"]["posthoc_operating_points"] = best
    conf, corr = P.max(1), (P.argmax(1) == Y)
    order = np.argsort(-conf[ti]); cs = np.cumsum(corr[ti][order])
    out["split0"]["softmax_response_curve"] = {"n_auto": list(range(1, len(ti) + 1)),
                                               "n_correct": cs.astype(int).tolist()}

    # ---- selective risk control (SGR): calibrate on one half, evaluate on the other ----
    out["split0"]["sgr_4class"] = sgr_block(conf[ci], corr[ci], conf[ti], corr[ti])
    cb, kb, predb, yb = p53_binary(P, Y)
    out["p53_binary_acc"] = float(kb.mean())
    blk = sgr_block(cb[ci], kb[ci], cb[ti], kb[ti])
    for row in blk:                                  # PPV / NPV among auto-classified test cases
        sel = cb[ti] >= row["theta"]
        pp = sel & (predb[ti] == 1); pn = sel & (predb[ti] == 0)
        row["test_pred_pos"] = int(pp.sum()); row["test_pred_pos_correct"] = int((yb[ti][pp] == 1).sum())
        row["test_pred_neg"] = int(pn.sum()); row["test_pred_neg_correct"] = int((yb[ti][pn] == 0).sum())
    out["split0"]["sgr_p53_binary"] = blk
    order = np.argsort(-cb[ti]); cs = np.cumsum(kb[ti][order])
    out["split0"]["p53_binary_curve"] = {"n_auto": list(range(1, len(ti) + 1)),
                                         "n_correct": cs.astype(int).tolist()}

    # ---- repeated random 50/50 splits (stability; not independent replications) ----
    rep = {m: {t: [] for t in TARGETS} for m in ("aps", "lac")}
    mond = {"marginal": [], "mondrian": [], "size_marg": [], "size_mond": []}
    sg4 = {r: [] for r in R_STARS}; sgb = {r: [] for r in R_STARS}
    for b in range(N_SPLITS):
        ci, ti = half_split(n, 1000 + b)
        for meth in ("aps", "lac"):
            for t in TARGETS:
                ev, s = conf_stats(P[ci], Y[ci], P[ti], Y[ti], 1 - t, meth)
                rep[meth][t].append([ev["coverage"], ev["mean_set_size"], ev["n_auto"],
                                     ev["n_auto_correct"], float(ev["trivial"])])
                if meth == "aps" and abs(t - 0.90) < 1e-9:
                    mond["marginal"].append(per_class_coverage(s, Y[ti]))
                    mond["size_marg"].append(ev["mean_set_size"])
        sm = predict_sets_mondrian(P[ti], calibrate_mondrian(P[ci], Y[ci], alpha=0.10))
        mond["mondrian"].append(per_class_coverage(sm, Y[ti]))
        mond["size_mond"].append(float(sm.sum(1).mean()))
        for r in R_STARS:
            g = sgr_threshold(conf[ci], corr[ci], r, delta=DELTA)
            t_ = selective_eval(conf[ti], corr[ti], g["theta"])
            sg4[r].append([float(g["certified"]), t_["n_auto"], t_["n_auto_correct"]])
            g = sgr_threshold(cb[ci], kb[ci], r, delta=DELTA)
            t_ = selective_eval(cb[ti], kb[ti], g["theta"])
            sgb[r].append([float(g["certified"]), t_["n_auto"], t_["n_auto_correct"]])
    out["repeated"] = {"n_splits": N_SPLITS}
    for meth in ("aps", "lac"):
        rows = []
        for t in TARGETS:
            v = np.array(rep[meth][t])
            rows.append({"target": t, "coverage_mean": float(v[:, 0].mean()),
                         "coverage_p2.5": float(np.percentile(v[:, 0], 2.5)),
                         "coverage_p97.5": float(np.percentile(v[:, 0], 97.5)),
                         "frac_splits_below_target": float((v[:, 0] < t).mean()),
                         "set_size_mean": float(v[:, 1].mean()),
                         "auto_rate_mean": float((v[:, 2] / (n - n // 2)).mean()),
                         "auto_acc_pooled": float(v[:, 3].sum() / v[:, 2].sum()) if v[:, 2].sum() else float("nan"),
                         "frac_trivial": float(v[:, 4].mean())})
        out["repeated"][meth] = rows
    M, Mo = np.array(mond["marginal"]), np.array(mond["mondrian"])
    out["repeated"]["mondrian"] = {
        "marginal_cov_mean": dict(zip(CLASSES, M.mean(0).tolist())),
        "mondrian_cov_mean": dict(zip(CLASSES, Mo.mean(0).tolist())),
        "marginal_frac_below_0.90": dict(zip(CLASSES, (M < 0.90).mean(0).tolist())),
        "mondrian_frac_below_0.90": dict(zip(CLASSES, (Mo < 0.90).mean(0).tolist())),
        "pole_marginal": M[:, 0].tolist(), "pole_mondrian": Mo[:, 0].tolist(),
        "worst_class_marginal_mean": float(M.min(1).mean()),
        "worst_class_mondrian_mean": float(Mo.min(1).mean()),
        "size_marginal_mean": float(np.mean(mond["size_marg"])),
        "size_mondrian_mean": float(np.mean(mond["size_mond"]))}

    def summ(d):
        rows = []
        for r in R_STARS:
            v = np.array(d[r]); cert = v[:, 0] > 0
            err = np.where(v[:, 1] > 0, 1 - v[:, 2] / np.maximum(v[:, 1], 1), 0.0)
            rows.append({"r_star": r, "frac_splits_certified": float(cert.mean()),
                         "test_auto_rate_mean": float((v[:, 1] / (n - n // 2)).mean()),
                         "test_auto_rate_mean_if_certified": float((v[cert, 1] / (n - n // 2)).mean()) if cert.any() else 0.0,
                         "test_acc_pooled": float(v[:, 2].sum() / v[:, 1].sum()) if v[:, 1].sum() else float("nan"),
                         "frac_splits_test_err_gt_rstar": float(((err > r) & cert).mean())})
        return rows
    out["repeated"]["sgr_4class"] = summ(sg4)
    out["repeated"]["sgr_p53_binary"] = summ(sgb)
    return out


# ------------------------------------------------------------------ external
def external(enc, mil="abmil"):
    files = sorted(glob.glob(str(RES / f"final_{enc}_{mil}_seed*.npz")),
                   key=lambda f: int(f.split("seed")[-1].split(".")[0]))
    if not files:
        return None
    per_seed = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        Pc, Yc = norm(d["cal_P_subtype"]), d["cal_Y_subtype"]
        Pe, Ye = norm(d["ext_P_subtype"]), d["ext_Y_subtype"]
        r = {"seed": int(d["seed"]), "n_cal": int(len(Yc)), "n_ext": int(len(Ye)),
             "cal_class_counts": np.bincount(Yc, minlength=4).tolist(),
             "macro_auroc": macro_auroc(Pe, Ye),
             "balanced_acc": float(balanced_accuracy_score(Ye, Pe.argmax(1))),
             "top1_acc": float((Pe.argmax(1) == Ye).mean()),
             "auroc_per_class": {c: float(roc_auc_score((Ye == i).astype(int), Pe[:, i])) for i, c in enumerate(CLASSES)},
             "ece": ece(Pe, Ye),
             "cal_macro_auroc": macro_auroc(Pc, Yc), "cal_top1_acc": float((Pc.argmax(1) == Yc).mean()),
             "auroc_msi": float(roc_auc_score(d["ext_Y_msi"], d["ext_P_msi"])),
             "auroc_tp53": float(roc_auc_score(d["ext_Y_p53"], d["ext_P_p53"]))}
        if mil == "abmil":
            for meth in ("aps", "lac"):
                ev, s = conf_stats(Pc, Yc, Pe, Ye, 0.10, meth)
                cov, k, nk = per_class_coverage(s, Ye, counts=True)
                ev["per_class"] = {c: {"covered": int(k[i]), "n": int(nk[i])} for i, c in enumerate(CLASSES)}
                r[f"{meth}_90"] = ev
                r[f"{meth}_sweep"] = sweep(Pc, Yc, Pe, Ye, meth)
            conf_c, corr_c = Pc.max(1), (Pc.argmax(1) == Yc)
            conf_e, corr_e = Pe.max(1), (Pe.argmax(1) == Ye)
            r["sgr_4class"] = sgr_block(conf_c, corr_c, conf_e, corr_e)
            cbc, kbc, _, _ = p53_binary(Pc, Yc); cbe, kbe, _, _ = p53_binary(Pe, Ye)
            r["sgr_p53_binary"] = sgr_block(cbc, kbc, cbe, kbe)
            r["p53_binary_acc"] = float(kbe.mean())
            order = np.argsort(-conf_e); cs = np.cumsum(corr_e[order])
            r["softmax_response_curve"] = {"n_auto": list(range(1, len(Ye) + 1)), "n_correct": cs.astype(int).tolist()}
            curve = []
            for a in np.round(np.linspace(0.02, 0.60, 59), 3):
                ev, _ = conf_stats(Pc, Yc, Pe, Ye, float(a), "aps")
                curve.append({"alpha": float(a), "n_auto": ev["n_auto"], "n_correct": ev["n_auto_correct"],
                              "coverage": ev["coverage"]})
            r["aps_singleton_curve"] = curve
        per_seed.append(r)
    out = {"n_seeds": len(per_seed), "per_seed": per_seed}

    def agg(key, sub=None):
        v = np.array([(p[key] if sub is None else p[key][sub]) for p in per_seed], float)
        return {"median": float(np.median(v)), "mean": float(v.mean()), "min": float(v.min()),
                "max": float(v.max()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    out["across_seeds"] = {k: agg(k) for k in ("macro_auroc", "balanced_acc", "top1_acc", "ece",
                                               "auroc_msi", "auroc_tp53")}
    if mil == "abmil":
        for meth in ("aps", "lac"):
            out["across_seeds"][f"{meth}_90"] = {k: agg(f"{meth}_90", k) for k in
                                                 ("coverage", "mean_set_size", "n_auto", "n_auto_correct")}
            out["across_seeds"][f"{meth}_90"]["frac_seeds_cov_ge_0.90"] = float(
                np.mean([p[f"{meth}_90"]["coverage"] >= 0.90 for p in per_seed]))
            out["across_seeds"][f"{meth}_90"]["frac_seeds_trivial"] = float(
                np.mean([p[f"{meth}_90"]["trivial"] for p in per_seed]))
            out["across_seeds"][f"{meth}_90"]["pooled_cov"] = [
                int(sum(p[f"{meth}_90"]["n_covered"] for p in per_seed)),
                int(sum(p[f"{meth}_90"]["n"] for p in per_seed))]
            out["across_seeds"][f"{meth}_90"]["pooled_auto"] = [
                int(sum(p[f"{meth}_90"]["n_auto_correct"] for p in per_seed)),
                int(sum(p[f"{meth}_90"]["n_auto"] for p in per_seed))]
            sw = np.array([[row["coverage"] for row in p[f"{meth}_sweep"]] for p in per_seed])
            ss = np.array([[row["mean_set_size"] for row in p[f"{meth}_sweep"]] for p in per_seed])
            out["across_seeds"][f"{meth}_sweep"] = {"targets": TARGETS, "coverage_mean": sw.mean(0).tolist(),
                                                    "coverage_min": sw.min(0).tolist(), "coverage_max": sw.max(0).tolist(),
                                                    "set_size_mean": ss.mean(0).tolist()}
        for key in ("sgr_4class", "sgr_p53_binary"):
            rows = []
            for j, r in enumerate(R_STARS):
                c = np.array([p[key][j]["certified"] for p in per_seed])
                na = np.array([p[key][j]["test_n_auto"] for p in per_seed])
                nc = np.array([p[key][j]["test_n_correct"] for p in per_seed])
                rows.append({"r_star": r, "frac_seeds_certified": float(c.mean()),
                             "ext_auto_pooled": [int(nc.sum()), int(na.sum())],
                             "ext_auto_rate_mean": float((na / per_seed[0]["n_ext"]).mean()),
                             "ext_acc_pooled": float(nc.sum() / na.sum()) if na.sum() else float("nan")})
            out["across_seeds"][key] = rows
    return out


def external_stats(B=2000):
    """External discrimination summarised over all final models of each encoder.

    Point estimate: mean, over the final models (seeds), of the CPTAC macro AUROC.
    Uncertainty: case-level bootstrap of that mean (the same resampled cases are scored
    by every model of every encoder, so encoder differences are paired)."""
    D = {e: [np.load(f, allow_pickle=True) for f in
             sorted(glob.glob(str(RES / f"final_{e}_abmil_seed*.npz")),
                    key=lambda f: int(f.split("seed")[-1].split(".")[0]))] for e in ENCS}
    Y = D["phikon2"][0]["ext_Y_subtype"]; cases = D["phikon2"][0]["ext_cases"]
    for e in ENCS:
        for d in D[e]:
            assert (d["ext_cases"] == cases).all()
    P = {e: np.stack([norm(d["ext_P_subtype"]) for d in D[e]]) for e in ENCS}     # (seeds, n, 4)
    n = len(Y)

    def mean_auc(e, idx):
        return float(np.mean([macro_auroc(P[e][s][idx], Y[idx]) for s in range(P[e].shape[0])]))

    def mean_bacc(e, idx):
        return float(np.mean([balanced_accuracy_score(Y[idx], P[e][s][idx].argmax(1)) for s in range(P[e].shape[0])]))

    full = np.arange(n)
    rng = np.random.default_rng(0)
    boots = {e: [] for e in ENCS}; bb = {e: [] for e in ENCS}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(B):
            idx = rng.integers(0, n, n)
            if len(set(Y[idx])) < 4:
                continue
            for e in ENCS:
                boots[e].append(mean_auc(e, idx)); bb[e].append(mean_bacc(e, idx))
        out = {"n": int(n), "n_models": {e: int(P[e].shape[0]) for e in ENCS}, "mean_over_models": {}, "pairwise": {}}
        for e in ENCS:
            out["mean_over_models"][e] = {
                "macro_auroc": mean_auc(e, full),
                "macro_auroc_ci": [float(np.percentile(boots[e], 2.5)), float(np.percentile(boots[e], 97.5))],
                "balanced_acc": mean_bacc(e, full),
                "balanced_acc_ci": [float(np.percentile(bb[e], 2.5)), float(np.percentile(bb[e], 97.5))]}
    for a_, b_ in (("phikon2", "resnet50"), ("uni", "resnet50"), ("uni", "phikon2")):
        d = np.array(boots[a_]) - np.array(boots[b_])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        out["pairwise"][f"{a_}-{b_}"] = {
            "delta": out["mean_over_models"][a_]["macro_auroc"] - out["mean_over_models"][b_]["macro_auroc"],
            "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_two_sided": float(min(1.0, p)),
            "frac_seeds_a_gt_b": float(np.mean([macro_auroc(P[a_][s], Y) > macro_auroc(P[b_][s], Y)
                                                for s in range(min(P[a_].shape[0], P[b_].shape[0]))]))}
    return out


def internal_pairwise():
    o = {e: np.load(RES / f"oof_{e}_abmil.npz", allow_pickle=True) for e in ENCS}
    assert all((o[e]["cases"] == o["phikon2"]["cases"]).all() for e in ENCS)
    Y = o["phikon2"]["Y_subtype"]; P = {e: norm(o[e]["P_subtype"]) for e in ENCS}
    return {f"{a}-{b}": paired_boot(P[a], P[b], Y)
            for a, b in (("phikon2", "resnet50"), ("uni", "resnet50"), ("uni", "phikon2"))}


# ------------------------------------------------------------------ second task (CRC MSI)
def crc(enc):
    o = np.load(RES / f"oof_crc_{enc}_abmil.npz", allow_pickle=True)
    p, Y = o["P_msi"].astype(np.float64), o["Y_msi"].astype(int)
    P2 = np.stack([1 - p, p], 1); n = len(Y)
    out = {"n": int(n), "msi_high": int(Y.sum()), "auroc": float(roc_auc_score(Y, p)),
           "auroc_ci": boot_ci(lambda b: roc_auc_score(Y[b], p[b]) if 0 < Y[b].sum() < len(b) else None, n),
           "acc_at_0.5": float(((p >= 0.5).astype(int) == Y).mean())}
    ci, ti = half_split(n, 0)
    out["split0_sweep"] = sweep(P2[ci], Y[ci], P2[ti], Y[ti], "aps")
    conf, corr = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) == Y)
    out["split0_sgr"] = sgr_block(conf[ci], corr[ci], conf[ti], corr[ti])
    rep = {t: [] for t in TARGETS}
    for b in range(N_SPLITS):
        ci, ti = half_split(n, 1000 + b)
        for t in TARGETS:
            ev, _ = conf_stats(P2[ci], Y[ci], P2[ti], Y[ti], 1 - t, "aps")
            rep[t].append([ev["coverage"], ev["mean_set_size"], ev["auto_classify_rate"]])
    rows = []
    for t in TARGETS:
        v = np.array(rep[t])
        rows.append({"target": t, "coverage_mean": float(v[:, 0].mean()),
                     "coverage_p2.5": float(np.percentile(v[:, 0], 2.5)),
                     "coverage_p97.5": float(np.percentile(v[:, 0], 97.5)),
                     "set_size_mean": float(v[:, 1].mean()), "auto_rate_mean": float(v[:, 2].mean()),
                     "frac_all_deferred": float((v[:, 2] == 0).mean()),
                     "frac_all_auto": float((v[:, 2] == 1).mean())})
    out["repeated"] = rows
    return out


# ------------------------------------------------------------------ fine-tuning check
def finetune():
    rows = []
    for f in sorted(glob.glob(str(RES / "finetune_phikon2_*_seed*.json"))):
        d = json.load(open(f))
        rows.append({k: d[k] for k in ("arm", "seed", "auroc", "bacc", "trainable_blocks",
                                       "trainable_backbone_params", "n_train", "n_test", "epochs", "lr")})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    summ = df.groupby("arm").agg(auroc_mean=("auroc", "mean"), auroc_min=("auroc", "min"),
                                 auroc_max=("auroc", "max"), bacc_mean=("bacc", "mean"),
                                 n_seeds=("seed", "count")).reset_index()
    return {"runs": rows, "summary": summ.to_dict(orient="records")}


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    S = {"settings": {"delta": DELTA, "n_repeated_splits": N_SPLITS, "targets": TARGETS, "r_stars": R_STARS}}
    S["cohorts"] = cohorts()
    S["internal"] = {e: internal(e) for e in ENCS}
    S["internal_pairwise"] = internal_pairwise()
    S["internal_transmil"] = {}
    for e in ENCS:
        o = np.load(RES / f"oof_{e}_transmil.npz", allow_pickle=True)
        S["internal_transmil"][e] = {"macro_auroc": macro_auroc(norm(o["P_subtype"]), o["Y_subtype"])}
    if all((RES / f"oof_{e}_abmil_cw.npz").exists() for e in ENCS):
        S["internal_class_weighted"] = {}
        for e in ENCS:
            r = internal_light(e, "_cw")
            S["internal_class_weighted"][e] = r
    if all(glob.glob(str(RES / f"final_{e}_abmil_seed0.npz")) for e in ENCS):
        S["external"] = {e: external(e) for e in ENCS}
        S["external_stats"] = external_stats()
        S["external_transmil"] = {e: external(e, "transmil") for e in ENCS}
    S["crc"] = {e: crc(e) for e in ("resnet50", "phikon2")}
    S["finetune"] = finetune()
    json.dump(S, open(RES / "revision_summary.json", "w"), indent=1, default=float)
    print("[saved]", RES / "revision_summary.json")


def internal_light(enc, suffix):
    """Discrimination / calibration only (used for the class-weighting sensitivity run)."""
    o = np.load(RES / f"oof_{enc}_abmil{suffix}.npz", allow_pickle=True)
    P, Y = norm(o["P_subtype"]), o["Y_subtype"]; n = len(Y)
    return {"n": int(n), "macro_auroc": macro_auroc(P, Y),
            "macro_auroc_ci": boot_ci(lambda b: macro_auroc(P[b], Y[b]) if len(set(Y[b])) == 4 else None, n),
            "balanced_acc": float(balanced_accuracy_score(Y, P.argmax(1))),
            "top1_acc": float((P.argmax(1) == Y).mean()),
            "auroc_per_class": {c: float(roc_auc_score((Y == i).astype(int), P[:, i])) for i, c in enumerate(CLASSES)},
            "recall_per_class": {c: float((P.argmax(1)[Y == i] == i).mean()) for i, c in enumerate(CLASSES)},
            "pred_frac_per_class": {c: float((P.argmax(1) == i).mean()) for i, c in enumerate(CLASSES)},
            "ece": ece(P, Y), "auroc_msi": float(roc_auc_score(o["Y_msi"], o["P_msi"])),
            "auroc_tp53": float(roc_auc_score(o["Y_p53"], o["P_p53"]))}


if __name__ == "__main__":
    main()
