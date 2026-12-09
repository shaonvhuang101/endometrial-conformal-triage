"""Slide-level feature-bag dataset + case-stratified splits."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SUBTYPE_IDX = {"POLE": 0, "MMRd": 1, "p53abn": 2, "NSMP": 3}


def patient_barcode(s):
    """First 3 TCGA barcode fields: TCGA-2E-A9G8-01Z-00-DX1.. -> TCGA-2E-A9G8."""
    return "-".join(str(s).split("-")[:3])


class FeatureBagDataset(Dataset):
    """Each item = (features [N,D] tensor, label dict, case id)."""

    def __init__(self, feature_dir, labels_csv, cases=None, cache=False):
        """cache=True keeps every bag in RAM after its first read (identical tensors,
        far fewer reads from a shared file system when many epochs/seeds are run)."""
        self.feature_dir = Path(feature_dir)
        self._cache = {} if cache else None
        lab = pd.read_csv(labels_csv).set_index("case")
        files = sorted(self.feature_dir.glob("*.h5"))
        self.items = []
        for f in files:
            with h5py.File(f, "r") as h:
                case = patient_barcode(h.attrs.get("slide", h.attrs["case"]))
            if case not in lab.index:
                continue
            if cases is not None and case not in cases:
                continue
            row = lab.loc[case]
            self.items.append({
                "file": f,
                "case": case,
                "subtype": SUBTYPE_IDX[row["promise"]],
                "msi": int(row["msi_high"]),
                "p53": int(row["tp53_mut"]),
            })

    def cases(self):
        return [it["case"] for it in self.items]

    def subtypes(self):
        return [it["subtype"] for it in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if self._cache is not None and i in self._cache:
            feats = self._cache[i]
        else:
            with h5py.File(it["file"], "r") as h:
                feats = torch.from_numpy(h["features"][:]).float()
            if self._cache is not None:
                self._cache[i] = feats
        labels = {
            "subtype": torch.tensor(it["subtype"]),
            "msi": torch.tensor(it["msi"]),
            "p53": torch.tensor(it["p53"]),
        }
        return feats, labels, it["case"]


def kfold_cases(dataset, k=5, seed=0):
    """Subtype-stratified case-level k-fold -> list of k case-sets (test folds)."""
    rng = np.random.default_rng(seed)
    cases = np.array(dataset.cases())
    y = np.array(dataset.subtypes())
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for j, i in enumerate(idx):          # round-robin keeps folds balanced
            folds[j % k].append(cases[i])
    return [set(f) for f in folds]


def stratified_three_way(dataset, fracs=(0.6, 0.2, 0.2), seed=0):
    """Case-level, subtype-stratified split -> (train, val, cal) case sets.

    The three parts are mutually disjoint and have distinct roles:
        train  gradient updates
        val    early stopping / checkpoint selection ONLY
        cal    conformal calibration ONLY (never seen by training or model selection)
    Keeping `val` and `cal` separate is what makes the calibration scores
    exchangeable with those of new cases (split-conformal requirement).
    """
    rng = np.random.default_rng(seed)
    cases = np.array(dataset.cases())
    y = np.array(dataset.subtypes())
    train, val, cal = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_va = int(round(fracs[1] * n))
        n_ca = int(round(fracs[2] * n))
        val += list(cases[idx[:n_va]])
        cal += list(cases[idx[n_va:n_va + n_ca]])
        train += list(cases[idx[n_va + n_ca:]])
    assert not (set(train) & set(val)) and not (set(train) & set(cal)) and not (set(val) & set(cal))
    return set(train), set(val), set(cal)


def stratified_split(dataset, fracs=(0.6, 0.2, 0.2), seed=0):
    """Case-level stratified split by subtype -> (train, cal, test) case lists.

    (Kept for backward compatibility with the first release; the final-model
    pipeline now uses `stratified_three_way`.)
    """
    rng = np.random.default_rng(seed)
    cases = np.array(dataset.cases())
    y = np.array(dataset.subtypes())
    train, cal, test = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(fracs[0] * n))
        n_ca = int(round(fracs[1] * n))
        train += list(cases[idx[:n_tr]])
        cal += list(cases[idx[n_tr:n_tr + n_ca]])
        test += list(cases[idx[n_tr + n_ca:]])
    return set(train), set(cal), set(test)
