#!/usr/bin/env python
"""Final TCGA models for external (CPTAC-UCEC) validation, with model selection and
conformal calibration kept on DISJOINT cases.

For every seed the TCGA cohort is split, case-level and subtype-stratified, into

    train (60%)  gradient updates
    val   (20%)  early stopping / checkpoint selection only
    cal   (20%)  conformal calibration only -- never seen by training or selection

i.e. exactly the 3/1/1 proportions of one cross-validation round.  The selected model
is then applied unchanged to the calibration cases and to every CPTAC slide.

Why this script exists (revision): in the first release the 15% hold-out of the
all-data model served both as the early-stopping set and as the conformal calibration
set.  Calibration scores that have been used for checkpoint selection are not
exchangeable with the scores of new cases, so the split-conformal premise was not met.

Outputs (results/):
    final_<enc>_<mil>_seed<k>.npz   predictions on TCGA-cal, TCGA-val and CPTAC
    model_<enc>_<mil>.pt            weights of the primary model (seed given by --save-seed)

Usage:
    python src/train_final.py --encoder phikon2 --mil abmil --seeds 0-19
"""
import argparse
from pathlib import Path

import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.dataset import FeatureBagDataset, stratified_three_way
from src.train import add_training_args, collect_all, subset_by_cases, train_one


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = add_training_args(argparse.ArgumentParser())
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--save-seed", type=int, default=0, help="seed whose weights are saved")
    ap.add_argument("--fracs", default="0.6,0.2,0.2", help="train,val,cal fractions")
    ap.add_argument("--ext-features", default=None)
    ap.add_argument("--ext-labels", default=str(ROOT / "data/labels/labels_cptac.csv"))
    ap.add_argument("--suffix", default="")
    ap.add_argument("--no-cache", action="store_true", help="do not keep feature bags in RAM")
    ap.add_argument("--skip-existing", action="store_true", help="skip seeds already on disk")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fracs = tuple(float(x) for x in args.fracs.split(","))
    feat_dir = args.features or str(ROOT / "data/features" / args.encoder)
    ext_dir = args.ext_features or str(ROOT / "data/features_cptac" / args.encoder)
    ds = FeatureBagDataset(feat_dir, args.labels, cache=not args.no_cache)
    ds_ext = FeatureBagDataset(ext_dir, args.ext_labels, cache=not args.no_cache)
    in_dim = ds[0][0].shape[1]
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.encoder}_{args.mil}{args.suffix}"
    print(f"[final] {tag}: TCGA n={len(ds)}  CPTAC n={len(ds_ext)}  fracs={fracs} "
          f"class-weighting={args.class_weighting}", flush=True)

    for seed in parse_seeds(args.seeds):
        if args.skip_existing and (out_dir / f"final_{tag}_seed{seed}.npz").exists():
            print(f"  [seed {seed}] exists, skipped", flush=True)
            continue
        torch.manual_seed(seed)
        tr, va, ca = stratified_three_way(ds, fracs=fracs, seed=seed)
        model, vba = train_one(ds, tr, va, args.mil, in_dim, device, args)
        o_cal = collect_all(model, subset_by_cases(ds, ca), device)
        o_val = collect_all(model, subset_by_cases(ds, va), device)
        o_ext = collect_all(model, ds_ext, device)
        save = {f"cal_{k}": v for k, v in o_cal.items()}
        save.update({f"val_{k}": v for k, v in o_val.items()})
        save.update({f"ext_{k}": v for k, v in o_ext.items()})
        save["train_cases"] = np.array(sorted(tr))
        save["seed"] = seed; save["val_bacc"] = vba
        np.savez(out_dir / f"final_{tag}_seed{seed}.npz", **save)
        if seed == args.save_seed:
            torch.save({"state_dict": model.state_dict(), "in_dim": in_dim,
                        "mil": args.mil, "encoder": args.encoder, "seed": seed,
                        "fracs": fracs, "class_weighting": args.class_weighting,
                        "train_cases": sorted(tr), "val_cases": sorted(va),
                        "cal_cases": sorted(ca)},
                       out_dir / f"model_{tag}.pt")
        acc_ext = float((o_ext["P_subtype"].argmax(1) == o_ext["Y_subtype"]).mean())
        print(f"  [seed {seed}] train={len(tr)} val={len(va)} cal={len(ca)} "
              f"val_bACC={vba:.3f} ext_top1={acc_ext:.3f}", flush=True)
    print("[final] done")


if __name__ == "__main__":
    main()
