#!/usr/bin/env python
"""Build ProMisE-equivalent labels for the CPTAC-UCEC external cohort.

Source: cBioPortal study `ucec_cptac_2020` (Dou et al., Cell 2020).
We construct ProMisE by the clinical hierarchy (same order as TCGA ProMisE):
    1. POLE   : POLE_SUBTYPE indicates POLE / pathogenic POLE mutation
    2. MMRd   : MSI_STATUS == MSI-H
    3. p53abn : abnormal p53 (P53 attr) or TP53 mutation
    4. NSMP   : remainder
Also emits GENOMICS_SUBTYPE (CPTAC's own integrated call) for cross-check, and
the binary aux labels (msi_high, tp53_mut) used by the multi-task heads.

Patient IDs here are CPTAC barcodes (e.g. C3N-02274) — they match the IDC
`PatientID` for the slides, so labels join directly to the WSI features.

Usage:
    python src/download/build_labels_cptac.py
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

CB = "https://www.cbioportal.org/api"
STUDY = "ucec_cptac_2020"
ROOT = Path(__file__).resolve().parents[2]
ENTREZ = {"TP53": 7157, "POLE": 5426}


def clinical(attr):
    """Fetch a clinical attribute as {patientId: value}, trying PATIENT then SAMPLE."""
    for level in ("PATIENT", "SAMPLE"):
        url = f"{CB}/studies/{STUDY}/clinical-data"
        params = {"clinicalDataType": level, "attributeId": attr,
                  "projection": "SUMMARY", "pageSize": 100000}
        r = requests.get(url, params=params, headers={"accept": "application/json"}, timeout=60)
        if r.ok and r.json():
            return {x["patientId"]: x["value"] for x in r.json()}
    return {}


def mutated(gene):
    prof = f"{STUDY}_mutations"
    url = f"{CB}/molecular-profiles/{prof}/mutations/fetch"
    body = {"entrezGeneIds": [ENTREZ[gene]], "sampleListId": f"{STUDY}_all"}
    r = requests.post(url, json=body, params={"projection": "ID"},
                      headers={"accept": "application/json"}, timeout=120)
    return {m["patientId"] for m in r.json()} if r.ok else set()


# CPTAC's integrated GENOMICS_SUBTYPE maps 1:1 to ProMisE (same scheme as TCGA
# SUBTYPE), so we prefer it. Fall back to the clinical hierarchy if it's missing.
GSUB_TO_PROMISE = {
    "POLE": "POLE", "MSI-H": "MMRd", "CNV_high": "p53abn", "CNV_low": "NSMP",
}


def promise_of(case, gsub, pole, msi, p53attr, tp53mut):
    g = GSUB_TO_PROMISE.get(str(gsub.get(case, "")).strip())
    if g:
        return g
    # fallback hierarchy (cases lacking an integrated call)
    if str(pole.get(case, "")).strip().upper() in ("POLE", "POLE MUTANT", "YES", "TRUE", "POLEMUT"):
        return "POLE"
    if "MSI-H" in str(msi.get(case, "")).upper() or "HIGH" in str(msi.get(case, "")).upper():
        return "MMRd"
    if case in tp53mut or "ABNORMAL" in str(p53attr.get(case, "")).upper():
        return "p53abn"
    return "NSMP"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/labels/labels_cptac.csv"))
    args = ap.parse_args()

    print("[cptac] fetching clinical + mutations …")
    gsub = clinical("GENOMICS_SUBTYPE")
    msi = clinical("MSI_STATUS")
    pole = clinical("POLE_SUBTYPE")
    p53 = clinical("P53")
    tp53mut = mutated("TP53")

    cases = set(gsub) | set(msi) | set(pole) | set(p53) | tp53mut
    rows = []
    for c in sorted(cases):
        msi_high = int("MSI-H" in str(msi.get(c, "")).upper() or "HIGH" in str(msi.get(c, "")).upper())
        rows.append({
            "case": c,
            "genomics_subtype": gsub.get(c, ""),
            "promise": promise_of(c, gsub, pole, msi, p53, tp53mut),
            "msi_status": msi.get(c, ""),
            "msi_high": msi_high,
            "tp53_mut": int(c in tp53mut),
            "p53abn": int(promise_of(c, gsub, pole, msi, p53, tp53mut) == "p53abn"),
        })
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\n[done] {len(df)} cases -> {args.out}")
    print("\nProMisE distribution:\n" + df["promise"].value_counts().to_string())
    print(f"\nMSI-high: {df.msi_high.sum()} | TP53-mut: {df.tp53_mut.sum()}")
    if any(df.genomics_subtype != ""):
        print("\nCPTAC GENOMICS_SUBTYPE (cross-check):\n" +
              df[df.genomics_subtype != ""]["genomics_subtype"].value_counts().to_string())


if __name__ == "__main__":
    main()
