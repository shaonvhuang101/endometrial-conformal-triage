#!/usr/bin/env python
"""Download TCGA-UCEC diagnostic H&E whole-slide images from the GDC.

Open-access slide images need no token. Strategy:
  1. Query the GDC /files endpoint for TCGA-UCEC "Diagnostic Slide" images.
  2. Keep one diagnostic (DX) slide per case (the primary tumor slide).
  3. Stream each .svs via the /data/{uuid} endpoint with resume support.

Usage:
  python src/download/gdc_download.py --n 20         # prototype: 20 slides
  python src/download/gdc_download.py --all          # full cohort (~500 GB)
  python src/download/gdc_download.py --manifest-only # just write the manifest
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import requests

GDC_FILES = "https://api.gdc.cancer.gov/files"
GDC_DATA = "https://api.gdc.cancer.gov/data"
ROOT = Path(__file__).resolve().parents[2]


def query_slides(project="TCGA-UCEC"):
    """Return list of dicts: file_id, file_name, file_size, case."""
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
        ],
    }
    params = {
        "filters": filters,
        "fields": "file_id,file_name,file_size,cases.submitter_id",
        "format": "JSON",
        "size": "10000",
    }
    r = requests.post(GDC_FILES, json=params, timeout=60)
    r.raise_for_status()
    hits = r.json()["data"]["hits"]
    rows = []
    for h in hits:
        case = h.get("cases", [{}])[0].get("submitter_id", "NA")
        rows.append(
            {
                "file_id": h["file_id"],
                "file_name": h["file_name"],
                "file_size": int(h["file_size"]),
                "case": case,
            }
        )
    return rows


def dedup_one_per_case(rows):
    """Keep a single diagnostic slide per case (prefer DX1, smallest index)."""
    best = {}
    for r in sorted(rows, key=lambda x: x["file_name"]):
        c = r["case"]
        if c not in best:  # first (alphabetically: -DX1 before -DX2) wins
            best[c] = r
    return list(best.values())


def write_manifest(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "file_id", "file_name", "file_size"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"[manifest] wrote {len(rows)} slides -> {path}")


def download_one(file_id, file_name, dest_dir, retries=3):
    """Stream a single file with resume. Returns True on success."""
    dest = dest_dir / file_name
    part = dest_dir / (file_name + ".part")
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {file_name} already present")
        return True
    for attempt in range(1, retries + 1):
        try:
            resume = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={resume}-"} if resume else {}
            with requests.get(f"{GDC_DATA}/{file_id}", headers=headers, stream=True, timeout=120) as r:
                if r.status_code in (200, 206):
                    mode = "ab" if resume and r.status_code == 206 else "wb"
                    done = resume if mode == "ab" else 0
                    with open(part, mode) as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                            done += len(chunk)
                    part.rename(dest)
                    print(f"[ok]   {file_name}  ({done/1e9:.2f} GB)")
                    return True
                else:
                    print(f"[warn] HTTP {r.status_code} for {file_name} (attempt {attempt})")
        except (requests.RequestException, OSError) as e:
            print(f"[warn] {file_name} attempt {attempt} failed: {e}")
        time.sleep(5 * attempt)
    print(f"[FAIL] {file_name}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="number of slides (prototype)")
    ap.add_argument("--all", action="store_true", help="download the full cohort")
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data/raw/wsi"))
    ap.add_argument("--manifest", default=str(ROOT / "data/raw/gdc_manifest.csv"))
    args = ap.parse_args()

    rows = dedup_one_per_case(query_slides())
    rows.sort(key=lambda x: x["file_name"])
    write_manifest(rows, Path(args.manifest))
    total_gb = sum(r["file_size"] for r in rows) / 1e9
    print(f"[info] {len(rows)} cases, full cohort ≈ {total_gb:.0f} GB")

    if args.manifest_only:
        return

    todo = rows if args.all else rows[: args.n]
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    sel_gb = sum(r["file_size"] for r in todo) / 1e9
    print(f"[info] downloading {len(todo)} slides ≈ {sel_gb:.1f} GB -> {dest}")

    ok = 0
    for i, r in enumerate(todo, 1):
        print(f"--- [{i}/{len(todo)}] {r['case']} ---")
        ok += download_one(r["file_id"], r["file_name"], dest)
    print(f"[done] {ok}/{len(todo)} downloaded")
    if ok < len(todo):
        sys.exit(1)


if __name__ == "__main__":
    main()
