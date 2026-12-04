"""T1 of the search digest (P5): how far do DINO tokens of a rotated / scaled canvas drift from the reported canvas' tokens, warped?

For ~20 real d1 photos, REAL DINOv2-B + the map LoRA (loaded through coarse.rankers.dino_tokens.Dino, facet v9, CPU, batch 1), the LoRA checkpoint's fixed
PCA (768 -> 128). For each heading offset (+-5, 10, 20, 30 deg, both signs pooled) and scale (0.87 .. 1.15):
    cos( warp(tokens of the reported canvas), tokens of canvas_of(dyaw, dscale) )   per cell, over the cells the search scores (valid-token mask of the target)
  "centred" = as the search uses them: minus a mean token, then unit length (the map's mean token is not available here: the mean of the 20 reported
  canvases' tokens stands in for it); "raw" = the PCA tokens unit length only.
  baseline = the mismatch the correlation already tolerates: the same canvas translated by 7 px (half a token), real DINO both times.
  strict = additionally only cells whose warped source cells were all valid (no blank border mixed in).
Photo metadata: the d1 images carry none; the only per-photo field is the altitude, read from the frame log CSV (report/frame_logs_csv/d1raw_frames.csv, column
alt). Camera: fx = fy = 154.5, centre (160, 128), no distortion, pitch = roll = 0, north up, yaw 0 (the heading does not matter for a canvas-to-canvas
comparison: both canvases use the same yaw). One process, CPU, batch 1: RSS about 1.5 GB.

  TORCH_HOME=.../d1_local/models/torch python tools/v2/warp_drift.py --lora .../maplora_ckpt.pt --n 20 [--json out.json]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# TORCH_HOME must hold hub/facebookresearch_dinov2_main and hub/checkpoints/dinov2_vitb14_pretrain.pth (set it before running)
from coarse.common import level_of, mpp_of, u01  # noqa: E402
from coarse.photo import canvas_of, load_frame  # noqa: E402
from coarse.rankers import dino_tokens as PL  # noqa: E402
from nadirx.search_v2 import warp_tokens  # noqa: E402

IMAGES = os.environ.get("D1_IMAGES", "d1/images")                        # folder of d1 PNG photos
ALTS = os.environ.get("D1_FRAMES_CSV", "d1raw_frames.csv")              # per-frame log with filename and altitude
LORA = os.environ.get("MAPLORA_CKPT", "models/maplora_ckpt.pt")
CAM = dict(cam_fx=154.5, cam_fy=154.5, cam_cx=160.0, cam_cy=128.0, cam_k1=0.0, cam_k2=0.0, cam_p1=0.0, cam_p2=0.0, cam_k3=0.0, yaw=0.0, pitch=0.0, roll=0.0)
HEADINGS, SCALES = (5.0, 10.0, 20.0, 30.0), (0.87, 0.93, 1.07, 1.15)


def _tokens(ext, pca, canv, mask):
    """canvas (N, N) uint8, mask -> (pre-normalisation PCA tokens (C, n, n), valid-token mask (n, n) bool)."""
    x = torch.from_numpy(canv)[None, None]
    with torch.no_grad():
        feat = ext(x)["v9"]
    mu, V, _ = pca
    X = ((feat.permute(0, 2, 3, 1) - mu) @ V if V is not None else feat.permute(0, 2, 3, 1) - mu)[0].permute(2, 0, 1)
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    return X, (F.avg_pool2d(m, ext.cell) >= PL.CELL_VALID)[0, 0]


def _unit(X):
    return F.normalize(X, dim=0)


def _cos(A, B, mu):
    """per-cell cosine of two (C, n, n) unit maps after centring by mu (None = raw)."""
    if mu is not None:
        A, B = F.normalize(A - mu[:, None, None], dim=0), F.normalize(B - mu[:, None, None], dim=0)
    return (A * B).sum(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=LORA)
    ap.add_argument("--images", default=IMAGES)
    ap.add_argument("--alts", default=ALTS)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    alts = {}
    for r in csv.DictReader(open(a.alts)):
        alts.setdefault(r["filename"], float(r["alt"]))
    files = sorted((p for p in Path(a.images).glob("*.png") if p.name in alts), key=lambda p: u01(p.name, "drift"))[:a.n]
    ext = PL.Dino(PL.DEFAULTS["hub"], ["v9"], "cpu", lora=a.lora, half=False)
    pca = ext.fixed_pca
    print(f"{len(files)} photos, altitudes {sorted({round(alts[p.name]) for p in files})}", flush=True)
    t0 = time.time()
    # phase 1: reported canvases, and the mean token that stands in for the map's
    rep, ctx = [], []
    for p in files:
        f = dict(cam=CAM, h=alts[p.name], key=p.name)
        img = load_frame(p, CAM)
        mpp = mpp_of(level_of(alts[p.name] / CAM["cam_fx"]))
        c0, m0 = canvas_of(f, img, 0.0, mpp, ext.cell, {}, 0.0, 1.0)
        X0, k0 = _tokens(ext, pca, c0, m0)
        rep.append((f, img, mpp, c0, m0, X0, k0))
    allv = torch.cat([_unit(X)[:, k] for _, _, _, _, _, X, k in rep], 1)
    mu = allv.mean(1)
    print(f"phase 1 {time.time() - t0:.0f} s, canvas sides {sorted({r[3].shape[0] for r in rep})}", flush=True)
    conds = [("heading", h) for h in HEADINGS] + [("scale", s) for s in SCALES] + [("both", (10.0, 1.07)), ("baseline", 7.0)]
    acc = {c: dict(plain=[], strict=[], raw=[], per_photo=[]) for c in conds}
    for i, (f, img, mpp, c0, m0, X0, k0) in enumerate(rep):
        for cond in conds:
            kind, v = cond
            if kind == "heading":
                versions = [(v, 1.0), (-v, 1.0)]
            elif kind == "scale":
                versions = [(0.0, v)]
            elif kind == "both":
                versions = [(v[0], v[1]), (-v[0], v[1])]
            else:
                versions = [None]
            cells = dict(plain=[], strict=[], raw=[])
            for ver in versions:
                if ver is None:
                    M = np.float32([[1, 0, v], [0, 1, 0]])
                    c1 = cv2.warpAffine(c0, M, c0.shape[::-1], flags=cv2.INTER_LINEAR)
                    m1 = cv2.warpAffine(m0.astype(np.uint8), M, c0.shape[::-1], flags=cv2.INTER_NEAREST)
                    X1, k1 = _tokens(ext, pca, c1, m1)
                    Xw, ok = X0, torch.ones_like(k1)
                    valid = k1 & k0
                else:
                    dy, ds = ver
                    c1, m1 = canvas_of(f, img, 0.0, mpp, ext.cell, {}, dy, ds)
                    X1, k1 = _tokens(ext, pca, c1, m1)
                    n1 = X1.shape[-1]
                    Xw = warp_tokens(X0, dy, ds, n1)
                    ok = warp_tokens(k0.float()[None], dy, ds, n1)[0] >= 0.999        # every source cell valid: no blank border mixed in
                    valid = k1
                P1, Pw = _unit(X1), _unit(Xw)
                cc, cr = _cos(Pw, P1, mu), _cos(Pw, P1, None)
                cells["plain"].append(cc[valid])
                cells["strict"].append(cc[valid & ok])
                cells["raw"].append(cr[valid])
            for k in cells:
                acc[cond][k].append(torch.cat(cells[k]))
            acc[cond]["per_photo"].append(float(torch.cat(cells["plain"]).mean()))
        print(f"photo {i + 1}/{len(rep)} done, {time.time() - t0:.0f} s, RSS {_rss():.2f} GB", flush=True)
    rows = []
    for cond in conds:
        d = acc[cond]
        pooled = {k: torch.cat(d[k]) for k in ("plain", "strict", "raw")}
        pp = np.array(d["per_photo"])
        rows.append(dict(kind=cond[0], value=cond[1] if cond[0] != "both" else list(cond[1]),
                         mean=float(pooled["plain"].mean()), p10=float(pooled["plain"].quantile(0.1)),
                         photo_mean_min=float(pp.min()), photo_mean_p10=float(np.quantile(pp, 0.1)),
                         mean_strict=float(pooled["strict"].mean()) if len(pooled["strict"]) else None,
                         p10_strict=float(pooled["strict"].quantile(0.1)) if len(pooled["strict"]) else None,
                         mean_raw=float(pooled["raw"].mean()), cells=int(len(pooled["plain"]))))
    print("\ncosine(warped reported tokens, real tokens of the rotated / scaled canvas), per cell over valid cells, pooled over photos")
    print(f"{'condition':<18}{'mean':>7}{'p10':>7}{'min photo':>10}{'strict mean':>12}{'strict p10':>11}{'raw mean':>9}{'cells':>8}")
    for r in rows:
        v = r["value"]
        name = {"heading": lambda: f"+-{v:g} deg", "scale": lambda: f"x{v:g}", "both": lambda: "10 deg + x1.07", "baseline": lambda: "7 px shift (real)"}[r["kind"]]()
        print(f"{name:<18}{r['mean']:>7.3f}{r['p10']:>7.3f}{r['photo_mean_min']:>10.3f}{r['mean_strict']:>12.3f}{r['p10_strict']:>11.3f}{r['mean_raw']:>9.3f}{r['cells']:>8}")
    if a.json:
        json.dump(dict(photos=[p.name for p in files], rows=rows), open(a.json, "w"), indent=1)


def _rss():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 30 if sys.platform == "darwin" else r / 2 ** 20


if __name__ == "__main__":
    main()
