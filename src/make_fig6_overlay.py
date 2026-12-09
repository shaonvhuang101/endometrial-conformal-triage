#!/usr/bin/env python
"""Figure 6 (publication version): attention heat-maps overlaid on the H&E thumbnail.

Self-contained: for each molecular subtype it selects a *good* representative slide
(correctly predicted, high-confidence, and with the most tissue so the overlay is
informative — this avoids tiny / pen-marked sections) among TCGA cases the primary
final model did not train on, looks up its GDC file UUID,
downloads it, reads it with OpenSlide, runs the trained MIL to get per-patch
attention, and overlays the attention on the low-res H&E. Slides are deleted after.

Usage:  python src/make_fig6_overlay.py [--encoder uni] [--topk 8]
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys as _sys
ROOT = Path(__file__).resolve().parents[1]
_sys.path.insert(0, str(ROOT))
import src.nature_style as ns
ns.apply()
RES = ROOT / "results"
CLASSES = ["POLE", "MMRd", "p53abn", "NSMP"]


def gdc_download(uuid, dst, tries=40):
    """Download one open-access GDC file; the data endpoint occasionally resets the
    connection, so retry and resume (-C -) until the transfer completes."""
    import time
    url = f"https://api.gdc.cancer.gov/data/{uuid}"
    for k in range(tries):
        r = subprocess.run(["curl", "-s", "-L", "-C", "-", "-o", str(dst), url])
        if r.returncode == 0:
            return
        time.sleep(3)
    raise RuntimeError(f"GDC download failed after {tries} attempts (curl exit {r.returncode})")


def gdc_uuid(file_name):
    """Resolve a diagnostic-slide file name to its GDC file UUID."""
    filt = json.dumps({"op": "=", "content": {"field": "file_name", "value": file_name}})
    out = subprocess.run(
        ["curl", "-s", "https://api.gdc.cancer.gov/files", "--get",
         "--data-urlencode", f"filters={filt}",
         "--data-urlencode", "fields=file_id", "--data-urlencode", "size=1"],
        capture_output=True, text=True).stdout
    hits = json.loads(out)["data"]["hits"]
    return hits[0]["file_id"] if hits else None


def select_examples(encoder, topk):
    """Pick one representative slide per subtype among TCGA cases that the primary
    final model (seed 0) never used for gradient updates: correctly predicted cases of
    its conformal-calibration split (fallback: its early-stopping split), then the one
    with the most tissue (largest patch bag) among the top-k most confident."""
    import h5py
    d = np.load(RES / f"final_{encoder}_abmil_seed0.npz", allow_pickle=True)
    feat_dir = ROOT / f"data/features/{encoder}"
    stem_for = {}                                   # case prefix -> full slide stem
    for f in feat_dir.glob("*.h5"):
        stem_for.setdefault("-".join(f.stem.split("-")[:3]), f.stem)
    chosen = {}
    for i, sub in enumerate(CLASSES):
        best = None
        for part in ("cal", "val"):
            P, Y = d[f"{part}_P_subtype"], d[f"{part}_Y_subtype"]
            cases = [str(c) for c in d[f"{part}_cases"]]
            pred = P.argmax(1); conf = P.max(1)
            cand = [(conf[k], cases[k]) for k in range(len(Y))
                    if Y[k] == i and pred[k] == i and cases[k] in stem_for]
            cand.sort(reverse=True)                 # most confident first
            for _, case in cand[:topk]:
                stem = stem_for[case]
                try:
                    with h5py.File(feat_dir / f"{stem}.h5", "r") as h:
                        n = h["coords"].shape[0]
                except Exception:
                    continue
                if best is None or n > best[0]:
                    best = (n, stem, part)
            if best:
                break
        if best:
            chosen[sub] = best[1]
            print(f"[select] {sub}: {best[1][:30]} patches={best[0]} split={best[2]}", flush=True)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="uni")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--tmp", default=str(ROOT / "data/external/f6_slides"))
    args = ap.parse_args()
    import h5py
    import openslide
    import torch
    from src.models.mil import build_mil

    slides = select_examples(args.encoder, args.topk)
    ck = torch.load(RES / f"model_{args.encoder}_abmil.pt", map_location="cpu", weights_only=False)
    model = build_mil(ck["mil"], ck["in_dim"]); model.load_state_dict(ck["state_dict"]); model.eval()
    tmp = Path(args.tmp); tmp.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 4, figsize=(13, 9.8))
    for a in axes.ravel():
        a._nat_panel = True
    for j, sub in enumerate(CLASSES):
        a_he, a_ov, a_roi = axes[0, j], axes[1, j], axes[2, j]
        if sub not in slides:
            a_he.axis("off"); a_ov.axis("off"); a_roi.axis("off"); continue
        stem = slides[sub]; fn = stem + ".svs"
        svs = tmp / fn
        try:
            uuid = gdc_uuid(fn)
            if uuid is None:
                raise RuntimeError("no GDC UUID")
            if not svs.exists():
                gdc_download(uuid, svs)
            sl = openslide.OpenSlide(str(svs))
            W, H = sl.dimensions
            thumb = sl.get_thumbnail((2000, int(2000 * H / W)))
            tw, th = thumb.size
            sc = tw / W
            with h5py.File(ROOT / f"data/features/{args.encoder}/{stem}.h5", "r") as h:
                feats = torch.from_numpy(h["features"][:]).float()
                coords = h["coords"][:]
            with torch.no_grad():
                at = model(feats)["attn"].numpy()
            rank = np.argsort(np.argsort(at)) / max(1, len(at) - 1)
            # top row: plain H&E thumbnail (subtype label only — no cluttered slide ID)
            a_he.imshow(thumb); a_he.set_title(sub); a_he.axis("off")
            # bottom row: H&E + attention overlay (high-attention patches drawn on top)
            a_ov.imshow(thumb)
            order = np.argsort(at)
            sca = a_ov.scatter(coords[order, 0] * sc, coords[order, 1] * sc, c=rank[order],
                               s=14, cmap="jet", alpha=0.55, vmin=0, vmax=1)
            a_ov.set_title(f"{sub} — attention"); a_ov.axis("off")
            # mark the top-attention region on the overlay, then crop it at high power
            top = int(np.argmax(at)); tx, ty = int(coords[top, 0]), int(coords[top, 1])
            CROP = 1400                                   # level-0 px ≈ high-power field
            ox, oy = max(0, tx - CROP // 2), max(0, ty - CROP // 2)
            ox, oy = min(ox, W - CROP), min(oy, H - CROP)
            roi = sl.read_region((ox, oy), 0, (CROP, CROP)).convert("RGB")
            mpp = float(sl.properties.get("openslide.mpp-x", 0.25) or 0.25)
            a_ov.add_patch(plt.Rectangle((ox * sc, oy * sc), CROP * sc, CROP * sc,
                                         ec="lime", fc="none", lw=1.0))
            a_roi.imshow(roi)
            a_roi.set_title(f"{sub} — high-attention H&E"); a_roi.axis("off")
            # scale bar (200 µm)
            bar_px = 200.0 / mpp
            a_roi.plot([CROP * 0.06, CROP * 0.06 + bar_px], [CROP * 0.93, CROP * 0.93],
                       "-", color="black", lw=2.0)
            a_roi.text(CROP * 0.06, CROP * 0.90, "200 µm", fontsize=6, va="bottom")
            sl.close()
            print(f"[ok] {sub}: {stem[:30]} thumb={thumb.size} patches={len(at)} roi@({ox},{oy}) mpp={mpp}", flush=True)
        except Exception as e:
            a_he.axis("off"); a_ov.axis("off"); a_roi.axis("off")
            print(f"[fail] {sub}: {repr(e)[:140]}", flush=True)
        finally:
            if svs.exists():
                svs.unlink()                              # free disk immediately

    # shared colour bar for the attention rank (low → high), aligned with the overlay row
    cax = fig.add_axes([0.92, 0.40, 0.012, 0.20])
    cb = fig.colorbar(sca, cax=cax); cb.set_label("attention (rank)", fontsize=6)
    cb.set_ticks([0, 1]); cb.set_ticklabels(["low", "high"]); cax.tick_params(labelsize=6)
    ns.finalize(fig)
    fig.subplots_adjust(left=0.02, right=0.9, top=0.96, bottom=0.03, wspace=0.06, hspace=0.16)
    out = RES / "figures/figure6_attention.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(str(out).replace(".png", ".pdf"), bbox_inches="tight"); plt.close(fig)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
