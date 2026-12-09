#!/usr/bin/env python
"""Re-stream a subset of slides and save K raw patches each (for FM fine-tuning).

The frozen-feature pipeline deleted the WSIs, so end-to-end fine-tuning needs the
raw pixels back. This downloads each slide, tiles it, samples K tissue patches,
saves them as uint8 (K,224,224,3) in an h5, and deletes the slide — disk-frugal.

Usage (SLURM):  python src/stream_patches.py --limit 160 --k 96
"""
import argparse
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import openslide
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.download.gdc_download import download_one
from src.preprocess.tiling import tile_slide

SUB = {"POLE": 0, "MMRd": 1, "p53abn": 2, "NSMP": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/raw/gdc_manifest.csv"))
    ap.add_argument("--labels", default=str(ROOT / "data/labels/labels.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/patches"))
    ap.add_argument("--tmp", default=str(ROOT / "data/external/ft_wsi"))
    ap.add_argument("--k", type=int, default=96)              # patches saved per slide
    ap.add_argument("--limit", type=int, default=160)         # slides (subset for demo)
    ap.add_argument("--patch", type=int, default=224)
    args = ap.parse_args()

    lab = pd.read_csv(args.labels).set_index("case")
    man = pd.read_csv(args.manifest)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # one slide per labelled case, balanced-ish by taking manifest order
    seen, todo = set(), []
    for _, r in man.iterrows():
        case = "-".join(str(r["file_name"]).split("-")[:3])
        if case in lab.index and case not in seen:
            seen.add(case); todo.append((case, r))
        if len(todo) >= args.limit:
            break
    print(f"[patches] {len(todo)} slides, k={args.k}/slide", flush=True)

    done = fail = 0
    for i, (case, r) in enumerate(todo, 1):
        dst = out / f"{case}.h5"
        if dst.exists():
            continue
        wdir = Path(args.tmp) / case
        wdir.mkdir(parents=True, exist_ok=True)
        try:
            fname = r["file_name"]
            if not download_one(r["file_id"], fname, wdir):
                fail += 1; continue
            svs = next(wdir.rglob("*.svs"))
            res = tile_slide(str(svs))
            if res is None:
                fail += 1; continue
            coords, level, read_size, meta = res
            if len(coords) > args.k:
                coords = coords[rng.choice(len(coords), args.k, replace=False)]
            sl = openslide.OpenSlide(str(svs))
            buf = np.empty((len(coords), args.patch, args.patch, 3), np.uint8)
            for j, (x, y) in enumerate(coords):
                im = sl.read_region((int(x), int(y)), level, (read_size, read_size)).convert("RGB")
                if im.size != (args.patch, args.patch):
                    im = im.resize((args.patch, args.patch))
                buf[j] = np.asarray(im)
            sl.close()
            with h5py.File(dst, "w") as h:
                h.create_dataset("patches", data=buf, compression="gzip", compression_opts=4)
                h.attrs["case"] = case
                h.attrs["subtype"] = SUB[lab.loc[case]["promise"]]
                h.attrs["msi"] = int(lab.loc[case]["msi_high"])
                h.attrs["p53"] = int(lab.loc[case]["tp53_mut"])
            done += 1
            print(f"[{i}/{len(todo)}] {case}: {buf.shape} -> {dst.name}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(todo)}] {case}: ERROR {repr(e)[:140]}", flush=True)
            fail += 1
        finally:
            shutil.rmtree(wdir, ignore_errors=True)
    print(f"[patches] done={done} fail={fail} saved={len(list(out.glob('*.h5')))}")


if __name__ == "__main__":
    main()
