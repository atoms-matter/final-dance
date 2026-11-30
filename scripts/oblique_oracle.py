"""Single-frame oracle matching of Thermal-Oblique frames: the map crop is GPS-centred (the drone's true position, a 1200 m square at 0.5 m/px: it holds the whole footprint, which reaches
height / tan(depression) = 250 - 600 m ahead), so this is NOT retrieval. No sequence information is used. The matcher and thresholds are the pipeline's (MINIMA-LoFTR fp16, 640 x 480 windows,
early exit 60, homography_ok, accept at >= 35 inliers). Conditions:
  a  nadir assumption: the frame scaled by height / f and rotated north-up by the heading, output = the ground point under the image centre (the unchanged pipeline)
  b  rectified to a north-up nadir view with the gimbal attitude and height (nadir/rectification.py), output = the optical-axis ground point through H minus the ray offset
  c  as b, the position from planar PnP on the inliers mapped back to the original pixels
oracle_frame() is also what scripts/oblique_calibrate.py uses.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
from PIL import Image

from nadir import ir_default as D
from nadir import oblique as OB
from nadir import thermal, uav_position
from nadir.geo import geodesic_m, homography_ok, offset_latlon

CROP_M, GSD = 1200.0, 0.5
WINDOW = (480, 640)  # the rectified query: a 320 x 240 m ground window, one matcher canvas
THR = D.ACCEPT_THR
CLAHE = False  # --clahe: CLAHE (clip 2, 8 x 8 tiles) on the rectified window before matching, invalid pixels kept black (idea of camera_rectify's enhance="clahe")


def enhance(rq):
    c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    rq.image = np.where(rq.valid, c.apply(rq.image), 0).astype(np.uint8)


def load_matcher():
    import match_edm as me
    import match_minima as mm
    cwd = os.getcwd()
    match = mm.load_matcher(os.environ.get("MINIMA_REPO") or str(Path.home() / "MINIMA"), "loftr", 0.2)
    os.chdir(cwd)
    mm.autocast_fp16(match)
    mm.minima_pairs(match, np.zeros((me.EDM_H, me.EDM_W), np.uint8), np.zeros((me.EDM_H, me.EDM_W), np.uint8), "loftr")
    return mm, match


def oracle_crop(tmap, lat, lon):
    """(gray crop, tile bounds dict) of the GPS-centred square, as nadir.ir_engine.Engine.crop cuts a tile crop."""
    rgb = tmap.crop(lat, lon, CROP_M, CROP_M, GSD)
    la0, lo0 = offset_latlon(lat, lon, -CROP_M / 2, -CROP_M / 2)
    la1, lo1 = offset_latlon(lat, lon, CROP_M / 2, CROP_M / 2)
    return np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.uint8), dict(lat_min=float(la0), lat_max=float(la1), lon_min=float(lo0), lon_max=float(lo1))


def nadir_query(native, rec, conv):
    """Condition a: what the unchanged pipeline builds from the frame (scale from height and the horizontal FOV, rotation by the heading = the CSV yaw + the calibrated offset)."""
    from build_queries_visloc import preprocess
    cam = rec["camera"]
    fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
    return preprocess(native, rec["height_agl_m"], (rec["attitude_deg"]["yaw"] + conv.yaw_offset_deg) % 360.0, GSD, fov)


def oracle_frame(mm, match, tmap, native, rec, true_lat, true_lon, conv, conditions=("a", "b", "c"), crop=None):
    """dict per condition: inliers, ok (homography_ok and >= THR inliers), lat / lon of the output, error to the drone (m), plus the ground-point error (to the true optical-axis point)."""
    gray, tile = crop or oracle_crop(tmap, true_lat, true_lon)
    n, e = OB.optical_ne(rec, conv)
    axis_lat, axis_lon = offset_latlon(true_lat, true_lon, e, n)  # the true ground point under the optical axis
    out = dict(axis_distance_m=float(np.hypot(n, e)))
    if "a" in conditions:
        q = nadir_query(native, rec, conv)
        t0 = time.perf_counter()
        res, _ = mm.match_candidate(match, "loftr", q, gray, D.EARLY_EXIT, "grid")
        ok = res["H"] is not None and homography_ok(res["H"], q.shape[1], q.shape[0], gray.shape[1], gray.shape[0]) and res["inliers"] >= THR
        r = dict(inliers=int(res["inliers"]), ok=bool(ok), seconds=time.perf_counter() - t0)
        if ok:
            p = uav_position.uav_position(res["H"], q.shape, tile, gray.shape, dict(attitude_deg=dict(yaw=0, pitch=0, roll=0)), "centre")
            r.update(lat=p["lat"], lon=p["lon"], err_m=float(geodesic_m(p["lat"], p["lon"], true_lat, true_lon)), ground_err_m=float(geodesic_m(p["lat"], p["lon"], axis_lat, axis_lon)))
        out["a"] = r
    if "b" in conditions or "c" in conditions:
        rq = OB.Rectified(native, rec, conv, GSD, WINDOW)
        if CLAHE:
            enhance(rq)
        t0 = time.perf_counter()
        res, _ = mm.match_candidate(match, "loftr", rq.image, gray, D.EARLY_EXIT, "grid")
        ok = res["H"] is not None and homography_ok(res["H"], rq.image.shape[1], rq.image.shape[0], gray.shape[1], gray.shape[0]) and res["inliers"] >= THR
        r = dict(inliers=int(res["inliers"]), ok=bool(ok), seconds=time.perf_counter() - t0, valid_fraction=rq.valid_fraction)
        if ok:
            p = OB.position_ray(res["H"], rq, tile, gray.shape)
            r.update(lat=p["lat"], lon=p["lon"], err_m=float(geodesic_m(p["lat"], p["lon"], true_lat, true_lon)), ground_err_m=float(geodesic_m(p["ground_lat"], p["ground_lon"], axis_lat, axis_lon)))
            pnp = OB.position_pnp(res.get("inlier_pts", []), rq, tile, gray.shape, GSD)
            out["c"] = dict(r, **({} if pnp is None else dict(lat=pnp["lat"], lon=pnp["lon"], err_m=float(geodesic_m(pnp["lat"], pnp["lon"], true_lat, true_lon)),
                                                           pnp_height_m=pnp["height_m"], pnp_reprojection_px=pnp["reprojection_px"])), pnp_ok=pnp is not None)
        else:
            out["c"] = dict(r, pnp_ok=False)
        out["b"] = r
    return out


def read_gray(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="the frozen test set json (scripts/oblique_testset.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conv", default="0,abs_pitch", help="yaw offset deg, depression mode (the calibrated convention)")
    ap.add_argument("--map-root", default="data/raw/thermal_uav")
    ap.add_argument("--f", type=float, help="focal length in px replacing the assumed 2001.06 (the calibration-set fit)")
    ap.add_argument("--conditions", default="abc")
    ap.add_argument("--clahe", action="store_true")
    a = ap.parse_args()
    if a.f:
        OB.F_PX = a.f
    global CLAHE
    CLAHE = a.clahe
    yaw, dep = a.conv.split(",")
    conv = OB.Convention(float(yaw), dep)
    frames = json.loads(Path(a.frames).read_text())
    mm, match = load_matcher()
    tmap = thermal.ThermalMap(a.map_root, "changsha")
    out = Path(a.out)
    done = json.loads(out.read_text()) if out.exists() else {}
    for i, f in enumerate(frames):
        if f["name"] in done:
            continue
        native = read_gray(f["path"])
        rec = OB.record(f["row"], f["name"])
        done[f["name"]] = oracle_frame(mm, match, tmap, native, rec, float(f["row"]["lat"]), float(f["row"]["lon"]), conv, conditions=tuple(a.conditions))
        out.write_text(json.dumps(done))
        print(i + 1, len(frames), f["name"], {k: (v["inliers"], v.get("err_m")) for k, v in done[f["name"]].items() if k in "abc" and isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
