#!/usr/bin/env python
"""Small-scale backbone fine-tuning check for Phikon-v2 + gated-attention MIL.

Three arms are trained on the SAME slides, patches, split, initial head weights and
optimiser settings; they differ only in which backbone blocks receive gradients:

    frozen   no backbone block is trainable (MIL head only)
    top2     the last 2 transformer blocks are trainable
    all      all 24 transformer blocks are trainable (patch/position embeddings fixed)

Correction (revision).  The first release selected the trainable blocks with
`layers[-unfreeze:]`.  For the "frozen" arm `unfreeze` was 0, and in Python
`layers[-0:]` is `layers[0:]`, i.e. EVERY block.  The arm labelled "frozen" therefore
trained all 24 blocks, and the published comparison (0.643 vs 0.614) was in fact
"all blocks trainable" vs "top-2 blocks trainable".  Block selection is now explicit
and the number of trainable backbone parameters is written to the result file.

Usage (GPU):  python src/finetune.py --arm frozen --seed 0 --epochs 15
"""
import argparse
import glob
import json
import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hfcache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from transformers import AutoModel

import sys
sys.path.insert(0, str(ROOT))
from src.models.mil import GatedAttention

RES = ROOT / "results"
ARMS = {"frozen": 0, "top2": 2, "all": None}       # number of trainable blocks (None = all)


class SlidePatches(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with h5py.File(self.files[i], "r") as h:
            x = torch.from_numpy(h["patches"][:]).permute(0, 3, 1, 2).float() / 255.0
            y = int(h.attrs["subtype"])
        return x, y


class FTModel(nn.Module):
    """Phikon-v2 backbone (last `n_trainable` blocks trainable) + gated-attention MIL."""

    def __init__(self, n_trainable=0, hidden=512, nclass=4):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("owkin/phikon-v2")
        dim = self.backbone.config.hidden_size
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = self.backbone.encoder.layer
        if n_trainable is None:
            n_trainable = len(layers)
        # explicit selection: 0 -> no block (NOT layers[-0:], which is every block)
        trainable = list(layers)[len(layers) - n_trainable:] if n_trainable > 0 else []
        for blk in trainable:
            for p in blk.parameters():
                p.requires_grad = True
        self.n_trainable_blocks = len(trainable)
        self.backbone_frozen = self.n_trainable_blocks == 0
        if not self.backbone_frozen:
            self.backbone.gradient_checkpointing_enable()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean); self.register_buffer("std", std)
        self.proj = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.25))
        self.attn = GatedAttention(hidden, 256, 0.25)
        self.head = nn.Linear(hidden, nclass)

    def forward(self, patches):                       # patches: (N,3,224,224) in [0,1]
        x = (patches - self.mean) / self.std
        if self.backbone_frozen:
            with torch.no_grad():
                feats = self.backbone(pixel_values=x).last_hidden_state[:, 0]
        else:
            feats = self.backbone(pixel_values=x).last_hidden_state[:, 0]   # CLS (N, dim)
        h = self.proj(feats)
        z, _ = self.attn(h)
        return self.head(z)


def run(files_tr, files_te, arm, epochs, lr, device, seed):
    torch.manual_seed(seed)                            # same head initialisation in every arm
    head_proj = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.25))
    head_attn = GatedAttention(512, 256, 0.25)
    head_out = nn.Linear(512, 4)
    model = FTModel(n_trainable=ARMS[arm])
    model.proj.load_state_dict(head_proj.state_dict())
    model.attn.load_state_dict(head_attn.state_dict())
    model.head.load_state_dict(head_out.state_dict())
    model = model.to(device)
    n_bb = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    n_head = sum(p.numel() for n, p in model.named_parameters()
                 if p.requires_grad and not n.startswith("backbone."))
    print(f"[{arm}] trainable blocks={model.n_trainable_blocks}  "
          f"trainable backbone params={n_bb:,}  head params={n_head:,}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    tr, te = SlidePatches(files_tr), SlidePatches(files_te)
    torch.manual_seed(seed + 1)                        # same dropout stream in every arm
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, y in tr:
            x = x.to(device); y = torch.tensor([y]).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = ce(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        print(f"  [{arm}] epoch {ep}/{epochs} train loss {tot / len(tr):.4f}", flush=True)
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in te:
            x = x.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                P.append(F.softmax(model(x).float(), 1)[0].cpu().numpy())
            Y.append(y)
    P, Y = np.array(P), np.array(Y)
    auroc = roc_auc_score(Y, P, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]) \
        if len(set(Y)) > 1 else float("nan")
    bacc = balanced_accuracy_score(Y, P.argmax(1)) if len(set(Y)) > 1 else float("nan")
    return {"arm": arm, "auroc": float(auroc), "bacc": float(bacc),
            "trainable_blocks": model.n_trainable_blocks,
            "trainable_backbone_params": int(n_bb), "trainable_head_params": int(n_head),
            "P": P.tolist(), "Y": Y.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default=str(ROOT / "data/patches"))
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(glob.glob(str(Path(args.patches) / "*.h5")))
    print(f"[finetune] {len(files)} slides with saved patches; arm={args.arm} seed={args.seed}",
          flush=True)
    rng = np.random.default_rng(args.seed); rng.shuffle(files)
    cut = int(0.75 * len(files))
    tr, te = files[:cut], files[cut:]
    res = run(tr, te, args.arm, args.epochs, args.lr, device, args.seed)
    res.update({"seed": args.seed, "n_train": len(tr), "n_test": len(te),
                "epochs": args.epochs, "lr": args.lr,
                "test_cases": [Path(f).stem for f in te]})
    RES.mkdir(exist_ok=True)
    out = RES / f"finetune_phikon2_{args.arm}_seed{args.seed}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"[finetune] {args.arm} seed={args.seed}: AUROC={res['auroc']:.3f} "
          f"bACC={res['bacc']:.3f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
