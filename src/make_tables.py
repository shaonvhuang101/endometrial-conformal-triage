"""Supplementary tables of the article as CSV files, built from the analysis outputs.

Reads   results/revision_summary.json   (src/revision_analysis.py)
        results/stats_summary.json      (src/stats_ci.py)
        results/patch_counts.json
Writes  results/tables/<name>.csv

    python src/make_tables.py
"""
import csv
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
E = ["resnet50", "phikon2", "uni"]
NAME = {"resnet50": "ResNet-50", "phikon2": "Phikon-v2", "uni": "UNI"}
C = ["POLE", "MMRd", "p53abn", "NSMP"]

# Counts obtained from the repositories themselves (not derivable from the label tables):
N_TCGA_WITH_DIAGNOSTIC_SLIDE = 505      # GDC: TCGA-UCEC patients with a diagnostic H&E slide
N_TCGA_SLIDE_NO_SUBTYPE = 37            # of those, patients without a subtype in cBioPortal
N_CPTAC_WITH_SLIDE = 250                # IDC collection cptac_ucec: patients with a slide


def f3(x):
    return "n/a" if x is None or x != x else f"{x:.3f}"


def f2(x):
    return "n/a" if x is None or x != x else f"{x:.2f}"


def p1(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}"


def by_target(rows):
    return {round(r["target"], 2): r for r in rows}


def by_r(rows):
    return {round(r["r_star"], 2): r for r in rows}


def build_tables(S=None):
    """-> OrderedDict name -> (headers, rows); every cell is a string or a number."""
    S = S or json.load(open(RES / "revision_summary.json"))
    I, X, XS = S["internal"], S["external"], S["external_stats"]["mean_over_models"]
    RS, TG = S["settings"]["r_stars"], S["settings"]["targets"]
    ST = {r["encoder"]: r for r in json.load(open(RES / "stats_summary.json")) if r["cohort"].startswith("TCGA")}
    T = OrderedDict()

    # ---- cohort assembly
    co = S["cohorts"]
    cls = lambda d: [d["by_class"][c] for c in C]
    T["cohort"] = (["Cohort / step", "Patients", *C], [
        ["TCGA-UCEC: patients with a molecular subtype in cBioPortal (ucec_tcga_pan_can_atlas_2018)", co["tcga_label_table"]["n"], *cls(co["tcga_label_table"])],
        ["TCGA-UCEC: patients with a diagnostic H&E slide in the GDC", N_TCGA_WITH_DIAGNOSTIC_SLIDE, "–", "–", "–", "–"],
        ["Excluded: subtype available, no diagnostic slide", co["tcga_labelled_without_slide"]["n"], *cls(co["tcga_labelled_without_slide"])],
        ["Excluded: diagnostic slide available, no subtype", N_TCGA_SLIDE_NO_SUBTYPE, "–", "–", "–", "–"],
        ["TCGA-UCEC development cohort (modelled)", co["tcga_modelled"]["n"], *cls(co["tcga_modelled"])],
        ["CPTAC-UCEC: patients with a slide in the IDC (cptac_ucec)", N_CPTAC_WITH_SLIDE, "–", "–", "–", "–"],
        ["CPTAC-UCEC external cohort (slide and genomic subtype in ucec_cptac_2020)", co["cptac_external"]["n"], *cls(co["cptac_external"])],
    ])

    # ---- patches per slide
    PCN = json.load(open(RES / "patch_counts.json"))
    rows = []
    for key, lab, capn in (("tcga", "TCGA-UCEC", "8,000"), ("cptac", "CPTAC-UCEC", "4,000"), ("crc", "TCGA-COAD/READ", "8,000")):
        for e in E:
            d = PCN.get(f"{key}_{e}")
            if d:
                rows.append([lab, NAME[e], d["n_cases"], capn, f"{d['min']:,}", f"{int(d['median']):,}", f"{d['max']:,}", p1(d["frac_at_max"])])
    T["patches"] = (["Cohort", "Encoder", "Slides", "Cap", "Minimum", "Median", "Maximum", "Slides at cap (%)"], rows)

    # ---- external summary
    A = lambda e: X[e]["across_seeds"]

    def cov_stats(e, m, sel):
        v = np.array([p[f"{m}_90"]["coverage"] for p in X[e]["per_seed"] if sel(p[f"{m}_90"])])
        return "n/a" if len(v) == 0 else f"{f3(v.mean())} ({f3(v.min())}–{f3(v.max())}); {int((v >= 0.90).sum())}/{len(v)}"

    def pooled(e, m):
        a = A(e)[f"{m}_90"]["pooled_auto"]
        return f"{a[0]}/{a[1]}" if a[1] else "0"
    spec = [
        ("Final models (seeds)", lambda e: X[e]["n_seeds"]),
        ("Macro AUROC, mean [95% CI]", lambda e: f"{f3(XS[e]['macro_auroc'])} [{f3(XS[e]['macro_auroc_ci'][0])}–{f3(XS[e]['macro_auroc_ci'][1])}]"),
        ("Macro AUROC, range over models", lambda e: f"{f3(A(e)['macro_auroc']['min'])}–{f3(A(e)['macro_auroc']['max'])}"),
        ("Balanced accuracy, mean [95% CI]", lambda e: f"{f3(XS[e]['balanced_acc'])} [{f3(XS[e]['balanced_acc_ci'][0])}–{f3(XS[e]['balanced_acc_ci'][1])}]"),
        ("ECE, mean (range)", lambda e: f"{f2(A(e)['ece']['mean'])} ({f2(A(e)['ece']['min'])}–{f2(A(e)['ece']['max'])})"),
        ("Per-class AUROC, mean: POLE / MMRd / p53abn / NSMP", lambda e: " / ".join(f2(np.mean([p["auroc_per_class"][c] for p in X[e]["per_seed"]])) for c in C)),
        ("APS 90%: models with trivial threshold", lambda e: f"{sum(p['aps_90']['trivial'] for p in X[e]['per_seed'])}/{X[e]['n_seeds']}"),
        ("APS 90%: coverage, all models: mean (range); models ≥ 0.90", lambda e: cov_stats(e, "aps", lambda p: True)),
        ("APS 90%: coverage, models with informative threshold: mean (range); models ≥ 0.90", lambda e: cov_stats(e, "aps", lambda p: not p["trivial"])),
        ("APS 90%: mean set size", lambda e: f2(A(e)["aps_90"]["mean_set_size"]["mean"])),
        ("APS 90%: single-label sets, correct/n (pooled over models)", lambda e: pooled(e, "aps")),
        ("LAC 90%: coverage, all models: mean (range); models ≥ 0.90", lambda e: cov_stats(e, "lac", lambda p: True)),
        ("LAC 90%: mean set size", lambda e: f2(A(e)["lac_90"]["mean_set_size"]["mean"])),
        ("LAC 90%: single-label sets, correct/n (pooled over models)", lambda e: pooled(e, "lac")),
    ]
    T["ext_summary"] = (["Quantity (CPTAC-UCEC, 95 cases)", *[NAME[e] for e in E]], [[lab, *[fn(e) for e in E]] for lab, fn in spec])

    # ---- external, every model
    rows = []
    for e in E:
        for p in X[e]["per_seed"]:
            a, l = p["aps_90"], p["lac_90"]
            rows.append([NAME[e], p["seed"], f3(p["macro_auroc"]), f3(p["balanced_acc"]), f2(p["ece"]),
                         "yes" if a["trivial"] else "no", f"{a['n_covered']}/{a['n']}", f2(a["mean_set_size"]),
                         f"{a['n_auto_correct']}/{a['n_auto']}" if a["n_auto"] else "0",
                         f"{l['n_covered']}/{l['n']}", f2(l["mean_set_size"]), f"{l['n_auto_correct']}/{l['n_auto']}" if l["n_auto"] else "0"])
    T["ext_models"] = (["Encoder", "Seed", "Macro AUROC", "Bal. acc.", "ECE", "APS trivial", "APS covered", "APS size", "APS single: correct/n",
                        "LAC covered", "LAC size", "LAC single: correct/n"], rows)

    # ---- internal conformal, 90% target
    rows = []
    for e in E:
        s0 = I[e]["split0"]
        for m, lab in (("aps", "APS"), ("lac", "LAC")):
            a = s0[f"{m}_90"]; r = by_target(I[e]["repeated"][m])[0.9]
            rows.append([NAME[e], lab, f"{a['n_covered']}/{a['n']}", f2(a["mean_set_size"]),
                         f"{a['n_auto_correct']}/{a['n_auto']}" if a["n_auto"] else "0",
                         f"{f3(r['coverage_mean'])} ({f3(r['coverage_p2.5'])}–{f3(r['coverage_p97.5'])})",
                         p1(r["frac_splits_below_target"]), p1(r["frac_trivial"]), f2(r["set_size_mean"]),
                         p1(r["auto_rate_mean"]), f3(r["auto_acc_pooled"]) if r["auto_rate_mean"] >= 0.0005 else "n/a"])
    T["int_conformal"] = (["Encoder", "Score", "Coverage (primary split)", "Set size", "Single-label: correct/n", "Coverage, mean (central 95%)",
                           "Splits below target (%)", "Trivial threshold (%)", "Set size", "Single-label (%)", "Accuracy of single-label"], rows)

    # ---- external coverage by target
    rows = []
    for j, t in enumerate(TG):
        r = [f"{t:.2f}"]
        for m in ("aps", "lac"):
            for e in E:
                sw = A(e)[f"{m}_sweep"]
                r.append(f"{f3(sw['coverage_mean'][j])} ({f2(sw['coverage_min'][j])}–{f2(sw['coverage_max'][j])})")
        rows.append(r)
    T["ext_sweep"] = (["Target", *[f"APS, {NAME[e]}" for e in E], *[f"LAC, {NAME[e]}" for e in E]], rows)

    # ---- Mondrian
    rows = []
    for e in E:
        M = I[e]["repeated"]["mondrian"]; s0 = I[e]["split0"]
        for kind, lab in (("marginal", "Marginal"), ("mondrian", "Mondrian")):
            pcd = s0["aps_90" if kind == "marginal" else "mondrian_90"]["per_class"]
            rows.append([NAME[e], lab, *[f"{f2(M[f'{kind}_cov_mean'][c])} ({pcd[c]['covered']}/{pcd[c]['n']})" for c in C],
                         f2(M[f"worst_class_{kind}_mean"]), f2(M[f"size_{kind}_mean"]), p1(M[f"{kind}_frac_below_0.90"]["POLE"])])
    T["mondrian"] = (["Encoder", "Calibration", *[f"{c} coverage" for c in C], "Worst-class coverage", "Set size",
                      "Splits with POLE coverage < 0.90 (%)"], rows)

    # ---- aggregator ablation
    XT = S["external_transmil"]
    rows = []
    for e in E:
        n = XT[e]["n_seeds"]
        ab = np.array([p["macro_auroc"] for p in X[e]["per_seed"][:n]]); tm = np.array([p["macro_auroc"] for p in XT[e]["per_seed"][:n]])
        rows.append([NAME[e], f3(I[e]["macro_auroc"]), f3(S["internal_transmil"][e]["macro_auroc"]), n,
                     f"{f3(ab.mean())} ({f3(ab.min())}–{f3(ab.max())})", f"{f3(tm.mean())} ({f3(tm.min())}–{f3(tm.max())})"])
    T["aggregator"] = (["Encoder", "Internal, ABMIL", "Internal, TransMIL", "Final models", "CPTAC, ABMIL: mean (range)",
                        "CPTAC, TransMIL: mean (range)"], rows)

    # ---- class weighting
    CW = S["internal_class_weighted"]
    rows = []
    for e in E:
        for lab, d, ci in (("Unweighted (reported models)", I[e], (ST[e]["auroc_lo"], ST[e]["auroc_hi"])),
                           ("Inverse-frequency weights", CW[e], CW[e]["macro_auroc_ci"])):
            rows.append([NAME[e], lab, f"{f3(d['macro_auroc'])} ({f3(ci[0])}–{f3(ci[1])})", f3(d["balanced_acc"]), f2(d["ece"]),
                         *[f2(d["recall_per_class"][c]) for c in C]])
    T["weighting"] = (["Encoder", "Subtype loss", "Macro AUROC (95% CI)", "Bal. acc.", "ECE", *[f"Recall {c}" for c in C]], rows)

    # ---- fine-tuning
    FT = S["finetune"]
    rows = []
    for arm, lab in (("frozen", "Frozen backbone (head only)"), ("top2", "Last two transformer blocks trainable"),
                     ("all", "All 24 transformer blocks trainable")):
        runs = sorted([r for r in FT["runs"] if r["arm"] == arm], key=lambda r: r["seed"])
        rows.append([lab, runs[0]["trainable_blocks"], f"{runs[0]['trainable_backbone_params']:,}", *[f3(r["auroc"]) for r in runs],
                     f3(np.mean([r["auroc"] for r in runs]))])
    T["finetune"] = (["Arm", "Trainable blocks", "Trainable backbone parameters", "Split 0", "Split 1", "Split 2", "Mean"], rows)

    # ---- SGR, internal
    def cell_primary(row):
        if not row["certified"]:
            return "not certified"
        return (f"{row['test_n_correct']}/{row['test_n_auto']} ({100 * row['test_auto_acc']:.1f}%); "
                f"cal. {row['cal_n_sel'] - row['cal_n_err']}/{row['cal_n_sel']}")
    for key, tag in (("sgr_4class", "sgr_a_internal_4class"), ("sgr_p53_binary", "sgr_b_internal_p53")):
        rows = []
        for r in RS:
            row = [f"{r:.2f}"] + [cell_primary(by_r(I[e]["split0"][key])[r]) for e in E]
            for e in E:
                q = by_r(I[e]["repeated"][key])[r]
                row.append(f"{p1(q['frac_splits_certified'])} / {p1(q['test_auto_rate_mean'])} / {f3(q['test_acc_pooled'])} / "
                           f"{p1(q['frac_splits_test_err_gt_rstar'])}")
            rows.append(row)
        T[tag] = (["r*", *[f"Primary split, {NAME[e]}" for e in E], *[f"1,000 splits, {NAME[e]}" for e in E]], rows)

    # ---- SGR, external
    for key, tag in (("sgr_4class", "sgr_c_external_4class"), ("sgr_p53_binary", "sgr_d_external_p53")):
        rows = []
        for j, r in enumerate(RS):
            row = [f"{r:.2f}"]
            for e in E:
                ps = [p[key][j] for p in X[e]["per_seed"]]
                cert = [x for x in ps if x["certified"] and x["test_n_auto"] > 0]
                if not cert:
                    row.append(f"0/{len(ps)}")
                    continue
                na = sum(x["test_n_auto"] for x in cert); nc = sum(x["test_n_correct"] for x in cert)
                viol = sum((1 - x["test_auto_acc"]) > r for x in cert)
                row.append(f"{len(cert)}/{len(ps)}; {nc}/{na} ({nc / na:.3f}); {viol}")
            rows.append(row)
        T[tag] = (["r*", *[NAME[e] for e in E]], rows)
    return T


def main():
    out = RES / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, (headers, rows) in build_tables().items():
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)
        print(f"[saved] {out / (name + '.csv')}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
