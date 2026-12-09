#!/usr/bin/env python
"""Build MSI-high labels for TCGA colorectal (COAD+READ) from cBioPortal.

Second demonstration task for the conformal triage framework: microsatellite-
instability (MSI) prediction from H&E — the canonical, well-validated molecular-
from-morphology task (Kather et al., 2019) — in a different cancer from the
endometrial discovery cohort, to show the framework is task-agnostic.

    msi_high : MSI MANTIS score >= 0.4  (same threshold as the EC cohort)

Output: data/labels/labels_crc.csv  (one row per TCGA case)

Usage:
    python src/download/build_labels_crc.py
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

CB = "https://www.cbioportal.org/api"
STUDY = "coadread_tcga_pan_can_atlas_2018"
ROOT = Path(__file__).resolve().parents[2]
MANTIS_MSI_THRESHOLD = 0.4


def clinical(attr, level):
    url = f"{CB}/studies/{STUDY}/clinical-data"
    params = {"clinicalDataType": level, "attributeId": attr,
              "projection": "SUMMARY", "pageSize": 100000}
    r = requests.get(url, params=params, headers={"accept": "application/json"}, timeout=60)
    r.raise_for_status()
    return {x["patientId"]: x["value"] for x in r.json()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/labels/labels_crc.csv"))
    args = ap.parse_args()

    print("[1/1] MSI MANTIS …")
    mantis = clinical("MSI_SCORE_MANTIS", "SAMPLE")

    rows = []
    for case, m in mantis.items():
        try:
            mval = float(m) if m not in (None, "", "NA") else None
        except ValueError:
            mval = None
        if mval is None:
            continue
        rows.append({"case": case, "msi_mantis": mval,
                     "msi_high": int(mval >= MANTIS_MSI_THRESHOLD)})

    df = pd.DataFrame(rows).sort_values("case").reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\n[done] {len(df)} cases -> {args.out}")
    print(f"MSI-high: {df.msi_high.sum()} / {len(df)} ({100*df.msi_high.mean():.1f}%)")


if __name__ == "__main__":
    main()
