#!/usr/bin/env python
"""Cross-validated training of the multi-task MIL model on slide features.

Pipeline:
  features (.h5) -> case-level stratified 5-fold cross-validation
                    (3 folds train / 1 fold early-stopping validation / 1 fold held out)
                 -> multi-task ABMIL/TransMIL (subtype + MSI + TP53)
                 -> pooled out-of-fold (OOF) predictions -> results/oof_<tag>.npz
                 -> discrimination metrics + a first conformal summary

The final models used for external (CPTAC) validation are trained separately by
src/train_final.py, which keeps the early-stopping validation set and the conformal
calibration set disjoint.

Loss note (revision).  Slides are processed one at a time (batch size 1).  The first
release built `nn.CrossEntropyLoss(weight=w)` with the default mean reduction; with a
single target per step the weighted mean divides the weighted loss by the same weight,
so the class weights cancelled and the subtype loss was plain, UNWEIGHTED
cross-entropy.  `--class-weighting none` (default) reproduces exactly that, i.e. the
objective behind every result reported in the paper.  `--class-weighting balanced`
applies inverse-frequency class weights that really take effect (sum reduction) and
is reported as a sensitivity analysis.

Usage:
  python src/train.py --encoder phikon2 --mil abmil
  python src/train.py --encoder phikon2 --mil abmil --class-weighting balanced --suffix _cw
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import Subset

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.conformal import accuracy_coverage_curve, calibrate, evaluate, predict_sets
from src.models.dataset import FeatureBagDataset, kfold_cases
from src.models.mil import build_mil


def subset_by_cases(ds, cases):
    idx = [i for i, it in enumerate(ds.items) if it["case"] in cases]
    return Subset(ds, idx)


def class_weights(ds, idxs):
    """Inverse-frequency ('balanced') class weights N / (K * n_k)."""
    y = np.array([ds.items[i]["subtype"] for i in idxs])
    counts = np.bincount(y, minlength=4).astype(float)
    counts[counts == 0] = 1
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w, dtype=torch.float32)


def run_epoch(model, subset, device, opt=None, w_subtype=None, lambdas=(1.0, 0.5, 0.5)):
    """One pass over `subset`, one slide per step.

    w_subtype=None  -> unweighted cross-entropy (what the reported models used).
    w_subtype=tensor-> class-weighted cross-entropy that takes effect: with one
                       target per step the loss must be sum-reduced, otherwise the
                       weighted mean cancels the weight.
    """
    train = opt is not None
    model.train(train)
    tot = 0.0
    if w_subtype is None:
        ce = nn.CrossEntropyLoss()
    else:
        ce = nn.CrossEntropyLoss(weight=w_subtype.to(device), reduction="sum")
    ce_bin = nn.CrossEntropyLoss()
    torch.set_grad_enabled(train)
    for feats, labels, _ in subset:
        feats = feats.to(device)
        out = model(feats)
        ls = ce(out["subtype"], labels["subtype"].view(1).to(device))
        lm = ce_bin(out["msi"], labels["msi"].view(1).to(device))
        lp = ce_bin(out["p53"], labels["p53"].view(1).to(device))
        loss = lambdas[0] * ls + lambdas[1] * lm + lambdas[2] * lp
        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()
        tot += float(loss)
    torch.set_grad_enabled(True)
    return tot / max(1, len(subset))


@torch.no_grad()
def collect_all(model, subset, device):
    """Predictions for every slide in `subset`.

    Subtype probabilities are returned in float64, computed from the logits with a
    float64 softmax, so that downstream conformal scores do not inherit float32
    rounding.  The raw logits are returned as well."""
    model.eval()
    ps, lg, pm, pp, ys, ym, yp, cases = [], [], [], [], [], [], [], []
    for feats, labels, case in subset:
        out = model(feats.to(device))
        z = out["subtype"].double().cpu()
        lg.append(z.numpy()[0])
        ps.append(F.softmax(z, dim=1).numpy()[0])
        pm.append(F.softmax(out["msi"].double(), dim=1).cpu().numpy()[0, 1])
        pp.append(F.softmax(out["p53"].double(), dim=1).cpu().numpy()[0, 1])
        ys.append(int(labels["subtype"])); ym.append(int(labels["msi"])); yp.append(int(labels["p53"]))
        cases.append(case)
    return {"P_subtype": np.array(ps), "logits_subtype": np.array(lg),
            "P_msi": np.array(pm), "P_p53": np.array(pp),
            "Y_subtype": np.array(ys), "Y_msi": np.array(ym), "Y_p53": np.array(yp),
            "cases": np.array(cases)}


def train_one(ds, train_cases, val_cases, mil, in_dim, device, args):
    """Train one model; keep the epoch with the best validation balanced accuracy.

    `val_cases` are used for checkpoint selection only.  Anything used here must
    NOT be reused as a conformal calibration set."""
    s_tr = subset_by_cases(ds, train_cases)
    s_va = subset_by_cases(ds, val_cases)
    model = build_mil(mil, in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    w = class_weights(ds, s_tr.indices) if args.class_weighting == "balanced" else None
    best, best_state, patience = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        run_epoch(model, s_tr, device, opt, w_subtype=w)
        o = collect_all(model, s_va, device)
        y, p = o["Y_subtype"], o["P_subtype"]
        ba = balanced_accuracy_score(y, p.argmax(1)) if len(set(y)) > 1 else 0.0
        if ba > best:                                  # keep earliest best
            best, best_state, patience = ba, {k: v.cpu().clone()
                                              for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= args.patience:              # early stop
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, best


def add_training_args(ap):
    ap.add_argument("--encoder", default="resnet50")
    ap.add_argument("--mil", default="abmil")
    ap.add_argument("--features", default=None)
    ap.add_argument("--labels", default=str(ROOT / "data/labels/labels.csv"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--class-weighting", choices=["none", "balanced"], default="none",
                    help="none = unweighted CE (reported models); balanced = effective "
                         "inverse-frequency weights (sensitivity analysis)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    return ap


def main():
    ap = add_training_args(argparse.ArgumentParser())
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="appended to output file names")
    args = ap.parse_args()

    feat_dir = args.features or str(ROOT / "data/features" / args.encoder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    ds = FeatureBagDataset(feat_dir, args.labels)
    print(f"[data] {len(ds)} slides  class-weighting={args.class_weighting}")
    in_dim = ds[0][0].shape[1]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.encoder}_{args.mil}{args.suffix}"

    # ---- k-fold cross-validation: out-of-fold prediction for every case ----
    folds = kfold_cases(ds, k=args.folds, seed=args.seed)
    parts, fold_id = [], []
    for ki in range(args.folds):
        test_cases = folds[ki]
        val_cases = folds[(ki + 1) % args.folds]            # early stopping only
        train_cases = set().union(*[folds[j] for j in range(args.folds)
                                    if j not in (ki, (ki + 1) % args.folds)])
        model, vba = train_one(ds, train_cases, val_cases, args.mil, in_dim, device, args)
        o = collect_all(model, subset_by_cases(ds, test_cases), device)
        parts.append(o); fold_id.append(np.full(len(o["Y_subtype"]), ki))
        print(f"  [fold {ki + 1}/{args.folds}] train={len(train_cases)} "
              f"test={len(test_cases)} val_bACC={vba:.3f}", flush=True)
    oof = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    oof["fold"] = np.concatenate(fold_id)
    np.savez(out_dir / f"oof_{tag}.npz", **oof)
    P, Y = oof["P_subtype"], oof["Y_subtype"]

    metrics = {"encoder": args.encoder, "mil": args.mil, "n_cases": int(len(Y)),
               "folds": args.folds, "cv": "out-of-fold pooled",
               "class_weighting": args.class_weighting}
    metrics["test_auroc_ovr_macro"] = float(
        roc_auc_score(Y, P, multi_class="ovr", average="macro", labels=[0, 1, 2, 3]))
    metrics["test_balanced_acc"] = float(balanced_accuracy_score(Y, P.argmax(1)))
    metrics["auroc_per_class"] = {
        name: float(roc_auc_score((Y == i).astype(int), P[:, i]))
        for i, name in enumerate(["POLE", "MMRd", "p53abn", "NSMP"]) if (Y == i).sum() > 0}
    metrics["recall_per_class"] = {
        name: float((P.argmax(1)[Y == i] == i).mean())
        for i, name in enumerate(["POLE", "MMRd", "p53abn", "NSMP"]) if (Y == i).sum() > 0}

    # ---- conformal summary on a random 50/50 split of the pooled OOF predictions ----
    # (the full analysis, incl. repeated splits, lives in src/revision_analysis.py)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(Y))
    half = len(Y) // 2
    ci, ti = perm[:half], perm[half:]
    qhat = calibrate(P[ci], Y[ci], alpha=0.10, method="aps")
    metrics["conformal_alpha0.10"] = evaluate(predict_sets(P[ti], qhat, method="aps"), P[ti], Y[ti])
    metrics["accuracy_coverage_curve"] = accuracy_coverage_curve(
        P[ci], Y[ci], P[ti], Y[ti], method="aps")

    with open(out_dir / f"metrics_{tag}.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[done] metrics -> {out_dir / f'metrics_{tag}.json'}")
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "accuracy_coverage_curve"}, indent=2))


if __name__ == "__main__":
    main()
