#!/usr/bin/env python
"""External validation on CPTAC-UCEC.

Loads a model trained on TCGA, applies it to CPTAC features, and reports:
  - per-class / macro AUROC, balanced accuracy on CPTAC
  - conformal prediction sets on CPTAC using the TCGA calibration thresholds
    (tests whether the 1-alpha coverage GUARANTEE survives the domain shift)

Usage:
  python src/eval_external.py --encoder phikon2 --mil abmil
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.conformal import accuracy_coverage_curve, calibrate, evaluate, predict_sets
from src.models.dataset import FeatureBagDataset
from src.models.mil import build_mil


@torch.no_grad()
def collect(model, ds, device):
    model.eval()
    probs, ys, pm, pp, ym, yp, cases = [], [], [], [], [], [], []
    for feats, labels, case in ds:
        out = model(feats.to(device))
        probs.append(F.softmax(out["subtype"], dim=1).cpu().numpy()[0])
        pm.append(F.softmax(out["msi"], dim=1).cpu().numpy()[0, 1])
        pp.append(F.softmax(out["p53"], dim=1).cpu().numpy()[0, 1])
        ys.append(int(labels["subtype"])); ym.append(int(labels["msi"])); yp.append(int(labels["p53"]))
        cases.append(case)
    collect.aux = dict(P_msi=np.array(pm), Y_msi=np.array(ym),
                       P_p53=np.array(pp), Y_p53=np.array(yp), cases=np.array(cases))
    return np.array(probs), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="phikon2")
    ap.add_argument("--mil", default="abmil")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--features", default=None)
    ap.add_argument("--labels", default=str(ROOT / "data/labels/labels_cptac.csv"))
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    tag = f"{args.encoder}_{args.mil}"
    ckpt_path = args.ckpt or str(ROOT / f"results/model_{tag}.pt")
    feat_dir = args.features or str(ROOT / "data/features_cptac" / args.encoder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_mil(ck["mil"], ck["in_dim"]).to(device)
    model.load_state_dict(ck["state_dict"])

    ds = FeatureBagDataset(feat_dir, args.labels)
    print(f"[external] {len(ds)} CPTAC slides with features+labels")
    p_ext, y_ext = collect(model, ds, device)

    m = {"cohort": "CPTAC-UCEC", "encoder": args.encoder, "mil": args.mil, "n": len(ds)}
    try:
        m["auroc_ovr_macro"] = float(roc_auc_score(y_ext, p_ext, multi_class="ovr",
                                                   average="macro", labels=[0, 1, 2, 3]))
    except Exception as e:
        m["auroc_ovr_macro"] = None
    if len(set(y_ext)) > 1:
        m["balanced_acc"] = float(balanced_accuracy_score(y_ext, p_ext.argmax(1)))

    # conformal using the TCGA calibration set -> does coverage hold out-of-domain?
    p_cal, y_cal = ck["cal_probs"], ck["cal_labels"]
    if len(y_cal) >= 4 and len(ds) >= 1:
        qhat = calibrate(p_cal, y_cal, alpha=args.alpha, method="aps")
        sets = predict_sets(p_ext, qhat, method="aps")
        m["conformal_source_calibrated"] = evaluate(sets, p_ext, y_ext)
        m["conformal_source_calibrated"]["target_coverage"] = 1 - args.alpha
        m["accuracy_coverage_curve"] = accuracy_coverage_curve(p_cal, y_cal, p_ext, y_ext, method="aps")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(args.out) / f"oof_external_{tag}.npz",
             P_subtype=p_ext, Y_subtype=y_ext, **collect.aux)
    with open(Path(args.out) / f"external_cptac_{tag}.json", "w") as f:
        json.dump(m, f, indent=2)
    print(json.dumps({k: v for k, v in m.items() if k != "accuracy_coverage_curve"}, indent=2))


if __name__ == "__main__":
    main()
