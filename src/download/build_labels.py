#!/usr/bin/env python
"""Build ProMisE-equivalent molecular labels for TCGA-UCEC from cBioPortal.

Primary label = the published TCGA integrated molecular subtype (clinical
attribute SUBTYPE), which already encodes the POLE-first hierarchy and maps
1:1 to the ProMisE four classes:

    UCEC_POLE     -> POLE     (POLEmut, ultramutated)
    UCEC_MSI      -> MMRd     (hypermutated / MMR-deficient)
    UCEC_CN_HIGH  -> p53abn   (copy-number high, serous-like)
    UCEC_CN_LOW   -> NSMP     (copy-number low, no specific molecular profile)

Auxiliary multi-task labels:
    msi_high  : MSI MANTIS score >= 0.4  (or SUBTYPE == UCEC_MSI)
    tp53_mut  : any TP53 mutation (proxy for p53abn / p53 IHC)

Output: data/labels/labels.csv  (one row per TCGA case)

Usage:
    python src/download/build_labels.py
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

CB = "https://www.cbioportal.org/api"
STUDY = "ucec_tcga_pan_can_atlas_2018"
ROOT = Path(__file__).resolve().parents[2]

SUBTYPE_TO_PROMISE = {
    "UCEC_POLE": "POLE",
    "UCEC_MSI": "MMRd",
    "UCEC_CN_HIGH": "p53abn",
    "UCEC_CN_LOW": "NSMP",
}
MANTIS_MSI_THRESHOLD = 0.4
ENTREZ = {"TP53": 7157, "POLE": 5426}


def clinical(attr, level):
    """Fetch one clinical attribute as {case_id: value}."""
    url = f"{CB}/studies/{STUDY}/clinical-data"
    params = {"clinicalDataType": level, "attributeId": attr,
              "projection": "SUMMARY", "pageSize": 100000}
    r = requests.get(url, params=params, headers={"accept": "application/json"}, timeout=60)
    r.raise_for_status()
    return {x["patientId"]: x["value"] for x in r.json()}


def mutated_cases(gene):
    """Return set of patient ids with a mutation in `gene`."""
    prof = f"{STUDY}_mutations"
    url = f"{CB}/molecular-profiles/{prof}/mutations/fetch"
    body = {"entrezGeneIds": [ENTREZ[gene]], "sampleListId": f"{STUDY}_all"}
    r = requests.post(url, json=body, params={"projection": "ID"},
                      headers={"accept": "application/json"}, timeout=120)
    r.raise_for_status()
    return {m["patientId"] for m in r.json()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/labels/labels.csv"))
    args = ap.parse_args()

    print("[1/3] SUBTYPE …")
    subtype = clinical("SUBTYPE", "PATIENT")
    print("[2/3] MSI MANTIS …")
    mantis = clinical("MSI_SCORE_MANTIS", "SAMPLE")
    print("[3/3] TP53 mutations …")
    tp53 = mutated_cases("TP53")

    rows = []
    for case, st in subtype.items():
        promise = SUBTYPE_TO_PROMISE.get(st)
        if promise is None:
            continue
        m = mantis.get(case)
        try:
            mval = float(m) if m not in (None, "", "NA") else None
        except ValueError:
            mval = None
        msi_high = int((mval is not None and mval >= MANTIS_MSI_THRESHOLD) or st == "UCEC_MSI")
        rows.append({
            "case": case,
            "subtype_tcga": st,
            "promise": promise,
            "msi_mantis": mval,
            "msi_high": msi_high,
            "tp53_mut": int(case in tp53),
            "p53abn": int(promise == "p53abn"),
        })

    df = pd.DataFrame(rows).sort_values("case").reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"\n[done] {len(df)} cases -> {args.out}")
    print("\nProMisE class distribution:")
    print(df["promise"].value_counts().to_string())
    print(f"\nMSI-high: {df.msi_high.sum()}  |  TP53-mut: {df.tp53_mut.sum()}")


if __name__ == "__main__":
    main()
