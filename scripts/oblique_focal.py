"""Focal-length check on the CALIBRATION frames only (runs/oblique/calib_frames.txt): match each rectified window against its oracle crop (assumed f, accepted frames only), then refit f from the
inlier correspondences (original pixel <-> ground point of the crop pixel, exact whatever f the window was built with): (1) planar PnP at each f in a grid, median reprojection error; (2) with the
true drone position and height, RMS reprojection of the ground points. Reports the best-fit f and HFOV against the assumed 2001.06 px / 35.4 deg.

  python scripts/oblique_focal.py [--out runs/oblique/focal.json]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

import oblique_oracle as OO
from nadir import oblique as OB
from nadir import position as P
from nadir import thermal
from nadir.geo import homography_ok

GRID = np.arange(1700.0, 2400.0, 10.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_oblique")
    ap.add_argument("--frames", default="runs/oblique/calib_frames.txt")
    ap.add_argument("--map-root", default="data/raw/thermal_uav")
    ap.add_argument("--out", default="runs/oblique/focal.json")
    a = ap.parse_args()
    base = Path(a.root) / "data/Thermal-Oblique/test/changsha"
    mm, match = OO.load_matcher()
    tmap = thermal.ThermalMap(a.map_root, "changsha")
    conv = OB.Convention()
    per = {}
    for nm in [l.strip() for l in open(a.frames) if l.strip()]:
        seq, fn = nm.split("/")
        row = next(r for r in csv.DictReader(open(base / seq / "Thermal_info.csv")) if r["filename"].endswith(fn))
        native = OO.read_gray(base / seq / "Thermal" / fn)
        lat, lon = float(row["lat"]), float(row["lon"])
        gray, tile = OO.oracle_crop(tmap, lat, lon)
        rec = OB.record(row, nm)
        rq = OB.Rectified(native, rec, conv, OO.GSD, OO.WINDOW)
        res, _ = mm.match_candidate(match, "loftr", rq.image, gray, OO.D.EARLY_EXIT, "grid")
        ok = res["H"] is not None and homography_ok(res["H"], rq.image.shape[1], rq.image.shape[0], gray.shape[1], gray.shape[0]) and res["inliers"] >= OO.THR
        print(nm, res["inliers"], ok, flush=True)
        if not ok:
            continue
        pts = np.asarray(res["inlier_pts"], float)
        th, tw = gray.shape
        # ground points in metres (north, east) from the crop centre = the true drone position (the crop is GPS-centred)
        n_g, e_g = (th / 2 - pts[:, 3]) * OO.GSD, (pts[:, 2] - tw / 2) * OO.GSD
        uv = rq.to_original(pts[:, :2])
        R, h = rq.R, rec["height_agl_m"]
        pnp, known = [], []
        for f in GRID:
            K = OB.camera_matrix(dict(OB.camera(), f_px=f))
            sol = [v for v in P.planar_position(np.c_[n_g, e_g, np.zeros(len(pts))], uv, K, None, R) if v["camera_position"][2] < 0]
            pnp.append(sol[0]["reprojection_px"] if sol else np.nan)
            cam = np.c_[n_g, e_g, np.full(len(pts), h)] @ R  # ground point relative to the true camera position (NED, down = h) into the camera frame
            pr, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, None)
            known.append(float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - uv) ** 2, 1)))))
        per[nm] = dict(inliers=int(res["inliers"]), pnp_reprojection_px=pnp, known_pose_rms_px=known)
    pn = np.array([v["pnp_reprojection_px"] for v in per.values()])
    kn = np.array([v["known_pose_rms_px"] for v in per.values()])
    out = dict(grid=GRID.tolist(), frames=per, assumed_f=OB.F_PX)
    for key, M in (("pnp", pn), ("known_pose", kn)):
        m = np.nanmedian(M, 0)
        f = float(GRID[int(np.nanargmin(m))])
        out[key] = dict(best_f=f, hfov_deg=float(2 * np.degrees(np.arctan(OB.W_PX / 2 / f))), at_assumed=float(m[np.argmin(np.abs(GRID - OB.F_PX))]), at_best=float(np.nanmin(m)),
                        per_frame_best_f=[float(GRID[int(np.nanargmin(r))]) for r in M])
        print(key, f"best f {f:.0f} px  HFOV {out[key]['hfov_deg']:.2f} deg (assumed {OB.F_PX:.1f} px, {2 * np.degrees(np.arctan(OB.W_PX / 2 / OB.F_PX)):.2f} deg); median error {out[key]['at_assumed']:.2f} -> {out[key]['at_best']:.2f} px; per frame {out[key]['per_frame_best_f']}")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
