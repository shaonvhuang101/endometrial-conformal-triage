#!/usr/bin/env python
"""Streaming feature extraction for the CPTAC-UCEC external cohort (IDC DICOM WSI).

Per slide series, in sequence:
    idc download (DICOM) -> wsidicom read -> tile @ level0 -> FM features -> delete

CPTAC slides live in the NCI Imaging Data Commons (collection `cptac_ucec`,
modality SM) as DICOM whole-slide images; we read them with wsidicom (openslide
3.4.1 can't). One slide per patient (the largest series) keeps it 1:1 with labels.
Disk-frugal: the DICOM is deleted right after its features are written.

Usage (inside slurm/stream_cptac.sbatch):
    python src/stream_cptac.py --encoder phikon2
"""
import argparse
import os
import shutil
from pathlib import Path

os.environ["HF_ENDPOINT"] = "https://huggingface.co"
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hfcache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import cv2
import h5py
import numpy as np
import torch
from wsidicom import WsiDicom

import sys
sys.path.insert(0, str(ROOT))
from src.preprocess.extract_features import build_encoder


def base_mpp(slide):
    try:
        return float(slide.levels.base_level.pixel_spacing.width) * 1000.0
    except Exception:
        return 0.5


def tissue_mask(slide, dim=2048):
    w0, h0 = slide.size.width, slide.size.height
    scale = max(w0, h0) / dim
    th = slide.read_thumbnail((int(w0 / scale), int(h0 / scale)))
    img = np.array(th.convert("RGB"))
    sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[:, :, 1]
    sat = cv2.medianBlur(sat, 7)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return (m > 0), scale


@torch.no_grad()
def features_for_series(dcmdir, model, tfm, device, bs, target_mpp=0.5,
                        patch=256, tissue_thr=0.10, max_patches=4000):
    slide = WsiDicom.open(dcmdir)
    mpp = base_mpp(slide)
    read = max(1, int(round(patch * target_mpp / mpp)))   # level-0 region per patch
    mask, mscale = tissue_mask(slide)
    mh, mw = mask.shape
    w0, h0 = slide.size.width, slide.size.height

    coords = []
    for y in range(0, h0 - read, read):
        for x in range(0, w0 - read, read):
            mx0, my0 = int(x / mscale), int(y / mscale)
            mx1, my1 = min(int((x + read) / mscale), mw), min(int((y + read) / mscale), mh)
            if mx1 > mx0 and my1 > my0 and mask[my0:my1, mx0:mx1].mean() >= tissue_thr:
                coords.append((x, y))
    if not coords:
        slide.close()
        return None
    coords = np.array(coords)
    if len(coords) > max_patches:
        coords = coords[np.linspace(0, len(coords) - 1, max_patches).astype(int)]

    feats, batch = [], []
    use_amp = device.type == "cuda"
    for (x, y) in coords:
        img = slide.read_region((int(x), int(y)), 0, (read, read)).convert("RGB")
        if img.size != (patch, patch):
            img = img.resize((patch, patch))
        batch.append(tfm(img))
        if len(batch) == bs:
            t = torch.stack(batch).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                feats.append(model(t).float().cpu())
            batch = []
    if batch:
        t = torch.stack(batch).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            feats.append(model(t).float().cpu())
    slide.close()
    return torch.cat(feats).numpy().astype(np.float32), coords


def slide_list():
    """Largest SM series per CPTAC-UCEC patient (1 slide/patient)."""
    from idc_index import index
    df = index.IDCClient().index
    sm = df[(df.collection_id == "cptac_ucec") & (df.Modality == "SM")].copy()
    sm = sm.sort_values("series_size_MB", ascending=False).drop_duplicates("PatientID")
    return sm[["PatientID", "SeriesInstanceUID", "series_size_MB"]].to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="phikon2")
    ap.add_argument("--out", default=str(ROOT / "data/features_cptac"))
    ap.add_argument("--tmp", default=str(ROOT / "data/external/cptac_dcm"))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-patches", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tfm, dim = build_encoder(args.encoder, device)
    out_dir = Path(args.out) / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.tmp).mkdir(parents=True, exist_ok=True)

    from idc_index import index
    client = index.IDCClient()
    slides = slide_list()
    if args.limit:
        slides = slides[: args.limit]
    print(f"[cptac] encoder={args.encoder} dim={dim} device={device} | {len(slides)} slides")

    done = skip = fail = 0
    for i, s in enumerate(slides, 1):
        case = s["PatientID"]
        dst = out_dir / f"{case}.h5"
        if dst.exists():
            skip += 1
            continue
        sdir = Path(args.tmp) / case
        try:
            client.download_from_selection(seriesInstanceUID=s["SeriesInstanceUID"],
                                           downloadDir=str(sdir))
            dcmdir = next(p.parent for p in sdir.rglob("*.dcm"))
            res = features_for_series(str(dcmdir), model, tfm, device,
                                      args.batch_size, max_patches=args.max_patches)
            if res is None:
                print(f"[{i}/{len(slides)}] {case}: no tissue", flush=True)
                fail += 1
            else:
                feats, coords = res
                with h5py.File(dst, "w") as f:
                    f.create_dataset("features", data=feats)
                    f.create_dataset("coords", data=coords)
                    f.attrs["case"] = case
                    f.attrs["slide"] = case
                    f.attrs["encoder"] = args.encoder
                    f.attrs["dim"] = dim
                done += 1
                print(f"[{i}/{len(slides)}] {case}: {feats.shape} -> {dst.name}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(slides)}] {case}: ERROR {repr(e)[:160]}", flush=True)
            fail += 1
        finally:
            shutil.rmtree(sdir, ignore_errors=True)   # free disk immediately

    print(f"[cptac] done={done} skip={skip} fail={fail} features={len(list(out_dir.glob('*.h5')))}")


if __name__ == "__main__":
    main()
