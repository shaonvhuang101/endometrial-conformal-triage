#!/usr/bin/env python
"""Tissue segmentation + patch coordinate extraction for WSIs.

For each .svs we:
  1. read a low-res thumbnail and segment tissue (Otsu on HSV saturation),
  2. build a grid of patches at a target magnification (~20x / 0.5 mpp),
  3. keep patches whose tissue fraction exceeds a threshold,
  4. save level-0 coordinates + read geometry to one .h5 per slide.

Feature extraction (extract_features.py) reads these coords and crops patches
on the fly, so we never write millions of image files to disk.

Usage:
  python src/preprocess/tiling.py --slides data/raw/wsi --out data/interim/patches
"""
import argparse
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import openslide
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]


def base_mpp(slide):
    """Microns-per-pixel at level 0, with objective-power fallback."""
    for k in ("openslide.mpp-x", "aperio.MPP"):
        if k in slide.properties:
            try:
                return float(slide.properties[k])
            except ValueError:
                pass
    op = slide.properties.get("openslide.objective-power")
    if op:  # 40x ~ 0.25 mpp, 20x ~ 0.5 mpp
        return 0.25 if float(op) >= 40 else 0.5
    return 0.5  # last-resort assumption


def tissue_mask(slide, seg_level_dim=2048):
    """Binary tissue mask + the thumbnail downsample factor (level-0 px / mask px)."""
    w0, h0 = slide.dimensions
    scale = max(w0, h0) / seg_level_dim
    tw, th = int(w0 / scale), int(h0 / scale)
    thumb = np.array(slide.get_thumbnail((tw, th)).convert("RGB"))
    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    sat = cv2.medianBlur(sat, 7)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    # drop near-white (background) and fill small holes
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return (mask > 0), scale


def tile_slide(path, target_mpp=0.5, patch_size=256, tissue_thr=0.10, max_patches=4000):
    """Return (coords_level0, read_level, read_size, meta) or None if unusable."""
    slide = openslide.OpenSlide(str(path))
    mpp = base_mpp(slide)
    ds = target_mpp / mpp                      # desired downsample from level 0
    if ds < 1:                                  # slide coarser than target; use level 0
        ds = 1.0
    level = slide.get_best_level_for_downsample(ds)
    level_ds = slide.level_downsamples[level]
    read_size = max(1, int(round(patch_size * ds / level_ds)))   # px to read at `level`
    step0 = int(round(patch_size * ds))         # grid step in level-0 coords

    mask, mscale = tissue_mask(slide)
    mh, mw = mask.shape
    w0, h0 = slide.dimensions

    coords = []
    for y in range(0, h0 - step0, step0):
        for x in range(0, w0 - step0, step0):
            mx0, my0 = int(x / mscale), int(y / mscale)
            mx1, my1 = int((x + step0) / mscale), int((y + step0) / mscale)
            mx1, my1 = min(mx1, mw), min(my1, mh)
            if mx1 <= mx0 or my1 <= my0:
                continue
            if mask[my0:my1, mx0:mx1].mean() >= tissue_thr:
                coords.append((x, y))
    slide.close()

    if not coords:
        return None
    coords = np.array(coords, dtype=np.int64)
    if len(coords) > max_patches:               # random subsample for prototype
        idx = np.linspace(0, len(coords) - 1, max_patches).astype(int)
        coords = coords[idx]
    meta = dict(base_mpp=mpp, target_mpp=target_mpp, read_level=level,
                read_size=read_size, patch_size=patch_size, level0_step=step0)
    return coords, level, read_size, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", default=str(ROOT / "data/raw/wsi"))
    ap.add_argument("--out", default=str(ROOT / "data/interim/patches"))
    ap.add_argument("--target-mpp", type=float, default=0.5)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--tissue-thr", type=float, default=0.10)
    ap.add_argument("--max-patches", type=int, default=4000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    svs = sorted(Path(args.slides).glob("*.svs"))
    if not svs:
        print(f"no .svs in {args.slides}")
        sys.exit(1)

    for path in tqdm(svs, desc="tiling"):
        # TCGA patient barcode = first 3 fields, e.g. TCGA-2E-A9G8-01Z-00-DX1.. -> TCGA-2E-A9G8
        case = "-".join(path.name.split("-")[:3])
        dst = out / f"{path.stem}.h5"
        if dst.exists():
            continue
        try:
            res = tile_slide(path, args.target_mpp, args.patch_size,
                             args.tissue_thr, args.max_patches)
        except Exception as e:
            print(f"[skip] {path.name}: {e}")
            continue
        if res is None:
            print(f"[empty] {path.name}: no tissue patches")
            continue
        coords, level, read_size, meta = res
        with h5py.File(dst, "w") as f:
            d = f.create_dataset("coords", data=coords)
            d.attrs.update(meta)
            f.attrs["case"] = case
            f.attrs["slide"] = path.name
            f.attrs["n_patches"] = len(coords)
        tqdm.write(f"{path.name}: {len(coords)} patches @level{level} read{read_size}")


if __name__ == "__main__":
    main()
