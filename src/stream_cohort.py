#!/usr/bin/env python
"""Streaming full-cohort feature extraction (disk-frugal).

For each case in the GDC manifest, in sequence:
    download .svs  ->  tile  ->  extract FM features (.h5)  ->  delete .svs

The raw WSI never all lands on disk at once (peak = a few slides), so the full
505-case cohort needs only ~8 GB for features instead of ~758 GB for slides.
Fully resumable: cases that already have a feature .h5 are skipped, and the
slide is deleted as soon as its features are written.

Run inside a SLURM GPU job (slurm/stream.sbatch). Keep --keep-slides off unless
you specifically need the WSI later (e.g. attention heatmaps for a few cases).

Usage:
    python src/stream_cohort.py --encoder uni
    python src/stream_cohort.py --encoder resnet50 --limit 50   # partial
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import h5py
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from src.download.gdc_download import download_one, dedup_one_per_case, query_slides, write_manifest
from src.preprocess.extract_features import PatchDataset, build_encoder
from src.preprocess.tiling import tile_slide
from torch.utils.data import DataLoader


def load_manifest(path, projects=("TCGA-UCEC",)):
    if not Path(path).exists():
        allrows = []
        for proj in projects:
            allrows += query_slides(project=proj)
        rows = dedup_one_per_case(allrows)
        rows.sort(key=lambda x: x["file_name"])
        write_manifest(rows, Path(path))
    with open(path) as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def features_for_slide(slide_path, model, tfm, device, bs, nw,
                       target_mpp, patch_size, tissue_thr, max_patches):
    res = tile_slide(slide_path, target_mpp, patch_size, tissue_thr, max_patches)
    if res is None:
        return None
    coords, level, read_size, meta = res
    ds = PatchDataset(slide_path, coords, level, read_size, patch_size, tfm)
    dl = DataLoader(ds, batch_size=bs, num_workers=nw, pin_memory=True)
    feats = []
    use_amp = device.type == "cuda"
    for batch in dl:
        batch = batch.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(batch)
        feats.append(out.float().cpu())
    return torch.cat(feats).numpy(), coords, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--manifest", default=str(ROOT / "data/raw/gdc_manifest.csv"))
    ap.add_argument("--projects", default="TCGA-UCEC",
                    help="comma-separated GDC project ids to build the manifest from")
    ap.add_argument("--wsi-dir", default=str(ROOT / "data/raw/wsi"))
    ap.add_argument("--out", default=str(ROOT / "data/features"))
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=16)
    ap.add_argument("--target-mpp", type=float, default=0.5)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--tissue-thr", type=float, default=0.10)
    ap.add_argument("--max-patches", type=int, default=8000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--keep-slides", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tfm, dim = build_encoder(args.encoder, device)
    print(f"[stream] encoder={args.encoder} dim={dim} device={device}")

    out_dir = Path(args.out) / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    wsi_dir = Path(args.wsi_dir)
    wsi_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest, projects=tuple(args.projects.split(",")))
    if args.limit:
        rows = rows[: args.limit]
    print(f"[stream] {len(rows)} cases")

    done = skipped = failed = 0
    for i, r in enumerate(rows, 1):
        fname = r["file_name"]
        dst = out_dir / (Path(fname).stem + ".h5")
        if dst.exists():
            skipped += 1
            continue
        slide_path = wsi_dir / fname
        case = "-".join(fname.split("-")[:3])
        try:
            if not slide_path.exists():
                if not download_one(r["file_id"], fname, wsi_dir):
                    failed += 1
                    continue
            out = features_for_slide(slide_path, model, tfm, device,
                                     args.batch_size, args.num_workers,
                                     args.target_mpp, args.patch_size,
                                     args.tissue_thr, args.max_patches)
            if out is None:
                print(f"[{i}/{len(rows)}] {case}: no tissue, skip")
                failed += 1
            else:
                feats, coords, meta = out
                with h5py.File(dst, "w") as f:
                    f.create_dataset("features", data=feats)
                    f.create_dataset("coords", data=coords)
                    f.attrs["case"] = case
                    f.attrs["slide"] = fname
                    f.attrs["encoder"] = args.encoder
                    f.attrs["dim"] = dim
                done += 1
                print(f"[{i}/{len(rows)}] {case}: {feats.shape} -> {dst.name}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(rows)}] {case}: ERROR {repr(e)[:160]}", flush=True)
            failed += 1
        finally:
            if not args.keep_slides and slide_path.exists():
                slide_path.unlink()  # free disk immediately

    print(f"[stream] done={done} skipped={skipped} failed={failed} "
          f"features={len(list(out_dir.glob('*.h5')))}")


if __name__ == "__main__":
    main()
