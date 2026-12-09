#!/usr/bin/env python
"""Extract patch features with a pathology foundation model (or a fallback).

Reads the per-slide coordinate .h5 from tiling.py, crops patches on the fly via
OpenSlide, runs an encoder, and writes one feature .h5 per slide:
    data/features/<encoder>/<slide>.h5  with  features (N, D) + coords (N, 2)

Encoders:
    phikon2   owkin/phikon-v2 (1024-d) — OPEN pathology FM, no login/license  ← recommended
    phikon    owkin/phikon    (768-d)  — OPEN pathology FM, no login/license
    resnet50  ImageNet ResNet50 (2048-d) — non-pathology CNN baseline
    uni       MahmoodLab/UNI (1024-d)    — gated: needs HF login + license approval
    gigapath  prov-gigapath  (1536-d)    — gated: needs HF login + license approval

Phikon needs no HuggingFace login. For gated models: `hf auth login` after approval.

Usage:
    python src/preprocess/extract_features.py --encoder resnet50
    python src/preprocess/extract_features.py --encoder uni
"""
import argparse
import os
from pathlib import Path

# HF download fixes for this cluster:
#  - HF_ENDPOINT: the env defaults to an unreachable mirror (hf-mirror.com).
#  - HF_HOME: the home partition is full; cache on /groups instead.
#  - HF_HUB_DISABLE_XET: the node cannot follow HF's Xet CDN redirects.
_ROOT = Path(__file__).resolve().parents[2]
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
os.environ.setdefault("HF_HOME", str(_ROOT / ".hfcache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import h5py
import numpy as np
import openslide
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _PhikonWrapper(nn.Module):
    """Owkin Phikon ViT -> CLS-token embedding. Open, no HF gating/license."""

    def __init__(self, hf_name):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(hf_name)

    def forward(self, x):
        out = self.backbone(pixel_values=x)
        return out.last_hidden_state[:, 0]  # (B, dim)


def build_encoder(name, device):
    """Return (model, transform, feature_dim)."""
    name = name.lower()
    tfm = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if name == "phikon":          # Owkin Phikon, ViT-B, open
        model = _PhikonWrapper("owkin/phikon")
        dim = 768
    elif name == "phikon2" or name == "phikon-v2":   # Owkin Phikon-v2, ViT-L, open
        model = _PhikonWrapper("owkin/phikon-v2")
        dim = 1024
    elif name == "resnet50":
        # torchvision weights come from download.pytorch.org (works on this node;
        # timm's resnet50 pulls from the HF Xet CDN which the cluster blocks).
        from torchvision.models import ResNet50_Weights, resnet50
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Identity()  # 2048-d pooled features
        dim = 2048
    elif name == "uni":
        import timm
        model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True,
                                  init_values=1e-5, dynamic_img_size=True)
        dim = 1024
    elif name == "gigapath":
        import timm
        model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
        dim = 1536
    else:
        raise ValueError(f"unknown encoder {name!r} (resnet50|uni|gigapath)")
    model.eval().to(device)
    return model, tfm, dim


class PatchDataset(Dataset):
    """Crop patches from one slide given level-0 coords + read geometry."""

    def __init__(self, slide_path, coords, read_level, read_size, patch_size, tfm):
        self.slide_path = str(slide_path)
        self.coords = coords
        self.read_level = int(read_level)
        self.read_size = int(read_size)
        self.patch_size = int(patch_size)
        self.tfm = tfm
        self._slide = None  # opened lazily per worker

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        if self._slide is None:
            self._slide = openslide.OpenSlide(self.slide_path)
        x, y = int(self.coords[i][0]), int(self.coords[i][1])
        img = self._slide.read_region((x, y), self.read_level,
                                      (self.read_size, self.read_size)).convert("RGB")
        if img.size != (self.patch_size, self.patch_size):
            img = img.resize((self.patch_size, self.patch_size))
        return self.tfm(img)


@torch.no_grad()
def encode_slide(coord_h5, slide_dir, model, tfm, dim, device, bs, nw):
    with h5py.File(coord_h5, "r") as f:
        coords = f["coords"][:]
        a = dict(f["coords"].attrs)
        slide_name = f.attrs["slide"]
        case = f.attrs["case"]
    slide_path = Path(slide_dir) / slide_name
    if not slide_path.exists():
        return None
    ds = PatchDataset(slide_path, coords, a["read_level"], a["read_size"],
                      a["patch_size"], tfm)
    dl = DataLoader(ds, batch_size=bs, num_workers=nw, pin_memory=True)
    feats = []
    use_amp = device.type == "cuda"
    for batch in dl:
        batch = batch.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(batch)
        feats.append(out.float().cpu())
    feats = torch.cat(feats).numpy().astype(np.float32)
    return feats, coords, slide_name, case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--patches", default=str(ROOT / "data/interim/patches"))
    ap.add_argument("--slides", default=str(ROOT / "data/raw/wsi"))
    ap.add_argument("--out", default=str(ROOT / "data/features"))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    model, tfm, dim = build_encoder(args.encoder, device)
    print(f"[encoder] {args.encoder}  dim={dim}")

    out_dir = Path(args.out) / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    coord_files = sorted(Path(args.patches).glob("*.h5"))
    if not coord_files:
        print(f"no coord .h5 in {args.patches} — run tiling.py first")
        return

    for ch5 in tqdm(coord_files, desc=f"encode/{args.encoder}"):
        dst = out_dir / ch5.name
        if dst.exists():
            continue
        res = encode_slide(ch5, args.slides, model, tfm, dim, device,
                           args.batch_size, args.num_workers)
        if res is None:
            tqdm.write(f"[skip] no slide for {ch5.name}")
            continue
        feats, coords, slide_name, case = res
        with h5py.File(dst, "w") as f:
            f.create_dataset("features", data=feats)
            f.create_dataset("coords", data=coords)
            f.attrs["case"] = case
            f.attrs["slide"] = slide_name
            f.attrs["encoder"] = args.encoder
            f.attrs["dim"] = dim
        tqdm.write(f"{slide_name}: {feats.shape}")


if __name__ == "__main__":
    main()
