"""Calibrate the UAV-VisLoc scale model -> nadir/visloc_calibration.json (read by build_queries_visloc.py).

Model: ground width of a drone image = 2 * (height - ground_elev) * tan(fov/2); native gsd = that / image width.
  * one horizontal FOV per camera type (image size), one ground_elev per region (README 'height' is not always
    height above ground: e.g. region 06 is hilly and 05/11 are plateaus).
Measurement: for a few textured images per region, rotate the drone image north-up (CCW by -Phi1), try several native
scales, match against a satellite crop with SuperPoint+LightGlue and fit a similarity transform with RANSAC; the best
inlier count wins and the fitted transform refines the scale. Needs torch + lightglue (see requirements note).
Each calibrated region also stores verified_height_m (heights of its good matches +-20 m): build_queries only
uses images in that range, since a constant ground_elev per region is not valid over the whole flight.
Fit: FOV of each camera (or --fov-copy: assumed equal to another camera's) from its reference region (ground_elev assumed --ref ... elev, default 0), then ground_elev of
every other region of that camera from its measured footprints. A region is calibrated only with >= 3 good matches
(>= --good-inliers). All images measured here are listed in the json so queries can exclude them.

  python scripts/calibrate_visloc.py                         # measure + fit (3976x2652 camera from region 03)
  python scripts/calibrate_visloc.py --fit-only --ref 3000x2000=10@0   # refit from the saved measurements
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from nadir import visloc

WORK = 0.75  # m/px working resolution of the matching
SCALES = [0.04, 0.06, 0.08, 0.11, 0.15, 0.20, 0.28]  # tried native m/px (refined afterwards from the fitted transform)


def measure(args):
    import torch
    from lightglue import LightGlue, SuperPoint
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ext = SuperPoint(max_num_keypoints=4096).eval().to(dev)
    lg = LightGlue(features="superpoint").eval().to(dev)

    def feats(bgr, mask=None):
        x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(dev)
        with torch.no_grad():
            f = ext.extract(x, resize=None)
        if mask is not None:  # drop keypoints on the black rotation borders
            xy = f["keypoints"][0].cpu().numpy().astype(int)
            ok = mask[np.clip(xy[:, 1], 0, mask.shape[0] - 1), np.clip(xy[:, 0], 0, mask.shape[1] - 1)] > 0
            idx = torch.from_numpy(np.where(ok)[0]).to(dev)
            for k in ("keypoints", "keypoint_scores", "descriptors"):
                f[k] = f[k][:, idx]
        return f

    def rot_expand(img, ccw):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ccw, 1.0)
        nw, nh = int(h * abs(M[0, 1]) + w * abs(M[0, 0])), int(h * abs(M[0, 0]) + w * abs(M[0, 1]))
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        return cv2.warpAffine(img, M, (nw, nh)), cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (nw, nh))

    def texture(img):
        g = cv2.cvtColor(cv2.resize(img, None, fx=.15, fy=.15, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(g, cv2.CV_32F).var()

    rng = np.random.default_rng(args.seed)
    rows = []
    for r in args.regions or visloc.regions(args.root):
        try:
            sm = visloc.SatMap(args.root, r)
        except FileNotFoundError as e:
            print(f"region {r}: skipped ({e})")
            continue
        df = visloc.load_region(args.root, r)
        if "Phi1" not in df.columns:
            print(f"region {r}: skipped (no heading)")
            continue
        cand = df.iloc[rng.permutation(len(df))[:60]].copy()
        cand["tex"] = [texture(cv2.imread(f"{args.root}/{r}/drone/{f}")) for f in cand.filename]
        # heights spread over terciles when they vary, so one ground_elev per region is actually tested
        groups = pd.qcut(cand.height, 3, labels=False, duplicates="drop") if np.ptp(cand.height) > 30 else pd.Series(0, index=cand.index)
        per = max(1, args.per_region // max(groups.nunique(), 1))
        pick = pd.concat([cand[groups == g].nlargest(per, "tex") for g in sorted(groups.unique())])
        for row in pick.itertuples():
            drone = cv2.imread(f"{args.root}/{r}/drone/{row.filename}")
            W0 = drone.shape[1]
            side = 3 * W0 * 0.15
            sat = cv2.cvtColor(sm.crop(row.lat, row.lon, side, side, WORK), cv2.COLOR_RGB2BGR)
            fs = feats(sat)
            best = dict(inl=-1)
            for s in SCALES:
                f = s / WORK
                im, mk = rot_expand(cv2.resize(drone, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), -row.Phi1)
                fd = feats(im, cv2.erode(mk, np.ones((25, 25), np.uint8)))
                if fd["keypoints"].shape[1] < 10:
                    continue
                with torch.no_grad():
                    m = lg({"image0": fd, "image1": fs})["matches"][0]
                if len(m) < 4:
                    continue
                p0, p1 = fd["keypoints"][0][m[:, 0]].cpu().numpy(), fs["keypoints"][0][m[:, 1]].cpu().numpy()
                A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=5)
                if A is not None and int(inl.sum()) > best["inl"]:
                    best = dict(inl=int(inl.sum()), s=s * float(np.hypot(A[0, 0], A[1, 0])))
            rec = dict(region=r, file=row.filename, width=W0, height_img=drone.shape[0], h=row.height,
                       inliers=max(best["inl"], 0), native_gsd=best.get("s", np.nan))
            rows.append(rec)
            print(rec, flush=True)
            del fs
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(args.meas) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.meas, index=False)


def fit(args):
    d = pd.read_csv(args.meas, dtype={"region": str})
    d["camera"] = d.width.astype(str) + "x" + d.height_img.astype(str)
    d["footprint"] = d.native_gsd * d.width  # ground width in metres
    good = d[d.inliers >= args.good_inliers]
    refs = dict(x.split("=") for x in args.ref)  # camera -> region[@elev]
    fov, regions = {}, {}
    for cam, spec in refs.items():
        reg, _, elev = spec.partition("@")
        g = good[(good.region == reg) & (good.camera == cam)]
        if len(g) < 3:
            print(f"camera {cam}: reference region {reg} has only {len(g)} good matches - FOV not fitted")
            continue
        fov[cam] = float(np.median(np.degrees(2 * np.arctan(g.footprint / (2 * (g.h - float(elev or 0)))))))
    assumed = {}
    for cam, src in (x.split("=") for x in args.fov_copy):  # camera without a usable reference: reuse another camera's FOV
        if cam not in fov and src in fov:
            fov[cam], assumed[cam] = fov[src], src
    for r, g_all in d.groupby("region"):
        cam = g_all.camera.iloc[0]
        g = good[good.region == r]
        info = dict(camera=cam, n_measured=len(g_all), n_good=len(g), calibrated=False, ground_elev_m=None)
        if cam in fov and len(g) >= 3:
            ref_reg, _, ref_elev = refs.get(cam, "").partition("@")
            if r == ref_reg and cam not in assumed:
                info["ground_elev_m"] = float(ref_elev or 0)
            else:
                agl = g.footprint / (2 * np.tan(np.radians(fov[cam]) / 2))
                e = g.h - agl
                info["ground_elev_m"] = float(np.median(e))
                info["elev_spread_m"] = float(e.max() - e.min())
            info["calibrated"] = True
            # ground_elev is only verified at the heights actually measured: queries are restricted to this range
            info["verified_height_m"] = [float(g.h.min() - 20), float(g.h.max() + 20)]
        regions[r] = info
    out = dict(fov_deg=fov, fov_assumed_same_as=assumed, regions=regions,
               calibration_images={r: sorted(g.file) for r, g in d.groupby("region")})
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("fov_deg", "regions")}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/UAV-VisLoc")
    ap.add_argument("--regions", nargs="+", default=None)
    ap.add_argument("--per-region", type=int, default=6)
    ap.add_argument("--good-inliers", type=int, default=50)
    ap.add_argument("--ref", nargs="+", default=["3976x2652=03"], help="camera=region[@ground_elev_m] used to fit that camera's FOV")
    ap.add_argument("--fov-copy", nargs="*", default=[], help="camera=other_camera: ASSUME the same FOV (use only if the camera cannot be fitted)")
    ap.add_argument("--meas", default="results/calibration_measurements.csv")
    ap.add_argument("--out", default="nadir/visloc_calibration.json")
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if not a.fit_only:
        measure(a)
    fit(a)
