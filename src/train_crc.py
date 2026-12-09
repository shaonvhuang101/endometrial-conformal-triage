#!/usr/bin/env python
"""Second-task training: binary MSI-high prediction in TCGA colorectal (CRC) from H&E.

A deliberately minimal, single-task instance of the same pipeline used for EC, to
show the conformal selective-classification framework is task-agnostic: frozen
encoder features (data/features_crc/<enc>) -> gated-attention MIL (ABMIL, MSI head)
-> 5-fold out-of-fold predictions -> split-conformal triage (auto-classify confident
cases, defer the rest to MSI assay).

Outputs (results/):
    oof_crc_<enc>_abmil.npz      P_msi, Y_msi, cases
    metrics_crc_<enc>_abmil.json AUROC, balanced acc, conformal coverage/triage

Run:  python src/train_crc.py --encoder phikon2
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.mil import build_mil
from src.models.conformal import calibrate, predict_sets, evaluate, accuracy_coverage_curve

RES = ROOT / "results"


class CRCBags(Dataset):
    """One bag of patch features per CRC case, with a binary MSI-high label."""
    def __init__(self, feature_dir, labels_csv):
        import pandas as pd
        lab = pd.read_csv(labels_csv).set_index("case")
        self.items = []
        for f in sorted(Path(feature_dir).glob("*.h5")):
            case = "-".join(f.stem.split("-")[:3])
            if case in lab.index:
                self.items.append({"f": f, "case": case,
                                   "msi": int(lab.loc[case, "msi_high"])})

    def cases(self):
        return [it["case"] for it in self.items]

    def labels(self):
        return np.array([it["msi"] for it in self.items])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        with h5py.File(it["f"], "r") as h:
            x = torch.from_numpy(h["features"][:]).float()
        return x, it["msi"], it["case"]


def train_one(ds, tr_idx, va_idx, in_dim, device, epochs=40, patience=8, lr=1e-4, wd=1e-4):
    model = build_mil("abmil", in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    y_tr = ds.labels()[tr_idx]
    w = torch.tensor([1.0 / max(1, (y_tr == 0).sum()), 1.0 / max(1, (y_tr == 1).sum())],
                     dtype=torch.float32, device=device)
    w = w / w.sum() * 2
    ce = nn.CrossEntropyLoss(weight=w)
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for i in tr_idx:
            x, y, _ = ds[i]
            x = x.to(device); y = torch.tensor([y], device=device)
            opt.zero_grad()
            loss = ce(model(x)["msi"], y)
            loss.backward(); opt.step()
        # validation balanced accuracy
        model.eval(); vp, vy = [], []
        with torch.no_grad():
            for i in va_idx:
                x, y, _ = ds[i]
                vp.append(int(model(x.to(device))["msi"].argmax(1))); vy.append(y)
        ba = balanced_accuracy_score(vy, vp)
        if ba > best:
            best, best_state, bad = ba, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, ds, idx, device):
    model.eval(); P, Y, C = [], [], []
    for i in idx:
        x, y, c = ds[i]
        p = F.softmax(model(x.to(device))["msi"], dim=1)[0, 1].item()
        P.append(p); Y.append(y); C.append(c)
    return np.array(P), np.array(Y), C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="phikon2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = CRCBags(ROOT / f"data/features_crc/{args.encoder}", ROOT / "data/labels/labels_crc.csv")
    in_dim = ds[0][0].shape[1]
    y = ds.labels()
    print(f"[crc] encoder={args.encoder} n={len(ds)} MSI-high={int(y.sum())} "
          f"({100*y.mean():.1f}%) in_dim={in_dim} device={device}", flush=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oP, oY, oC = [], [], []
    for ki, (tr, te) in enumerate(skf.split(np.arange(len(ds)), y)):
        # carve a val set out of train for early stopping
        rng = np.random.default_rng(args.seed + ki)
        tr = rng.permutation(tr); nv = max(8, len(tr) // 6)
        va, trr = tr[:nv], tr[nv:]
        model = train_one(ds, list(trr), list(va), in_dim, device)
        P, Y, C = predict(model, ds, list(te), device)
        oP.append(P); oY.append(Y); oC += C
        print(f"  [fold {ki+1}/{args.folds}] test={len(te)} AUROC={roc_auc_score(Y,P):.3f}", flush=True)

    P = np.concatenate(oP); Y = np.concatenate(oY)
    np.savez(RES / f"oof_crc_{args.encoder}_abmil.npz", P_msi=P, Y_msi=Y, cases=np.array(oC))

    # binary conformal triage (2-class APS on [1-p, p])
    P2 = np.stack([1 - P, P], 1)
    rng = np.random.default_rng(args.seed); perm = rng.permutation(len(Y)); h = len(Y) // 2
    ci, ti = perm[:h], perm[h:]
    q = calibrate(P2[ci], Y[ci], alpha=0.10, method="aps")
    sets = predict_sets(P2[ti], q, method="aps")
    metrics = {
        "encoder": args.encoder, "task": "CRC-MSI", "n": len(Y), "msi_high": int(Y.sum()),
        "auroc": float(roc_auc_score(Y, P)),
        "balanced_acc": float(balanced_accuracy_score(Y, (P >= 0.5).astype(int))),
        "conformal_alpha0.10": evaluate(sets, P2[ti], Y[ti]),
        "accuracy_coverage_curve": accuracy_coverage_curve(P2[ci], Y[ci], P2[ti], Y[ti], method="aps"),
    }
    json.dump(metrics, open(RES / f"metrics_crc_{args.encoder}_abmil.json", "w"), indent=2)
    print(f"[done] {args.encoder} AUROC={metrics['auroc']:.3f} "
          f"balAcc={metrics['balanced_acc']:.3f} "
          f"cov@90={metrics['conformal_alpha0.10']['coverage']:.3f}", flush=True)


if __name__ == "__main__":
    main()
