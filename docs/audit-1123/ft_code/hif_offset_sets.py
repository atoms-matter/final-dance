"""Stage 0, open item 1: truth-to-map shift of the HyTES PIPELINE sets (full_v/eval/sets/<set>), measured on the map the pipeline itself matches against
(eval/maps/<set>/config.json -> map = .../reference_map/d1/ref.tif, 1 m/px grey, UTM). Same method as hif_offset.py: every frame rendered north-up from its truth pose at the
matching gsd, CFOG registration against a window of that map around the truth, + the four quarters (rotation / scale). Output per frame: shift east / north (m).
  hif_offset_sets.py OUT.jsonl SET ..."""
import json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from hif_classic import cfog, peak
from hif_offset import stretch

B = "/scratch/yashm.iitp/full_v/eval/"
RAD_M = float(os.environ.get("OFF_RAD_M", 150.0))
_DS = {}


def native(path, r):
    from nadir import d1 as D1
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    K, dist = D1.camera_of({k: float(r[k]) for k in HL.NUM})
    und, Kn = D1.undistort(raw, K, dist)
    f = und.astype(np.float32); lo, hi = np.percentile(f, (1, 99))
    n8 = np.clip((f - lo) / max(float(hi - lo), 1.0) * 255.0, 0, 255).astype(np.uint8)
    return n8, dict(width=int(und.shape[1]), height=int(und.shape[0]), f_px=float(Kn[0, 0]), cx=float(Kn[0, 2]), cy=float(Kn[1, 2]), dist=None)


def window(mp, lat0, lon0, e_c, n_c, g, w, h):
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    if mp not in _DS:
        _DS[mp] = rasterio.open(mp)
    ds = _DS[mp]; dst = np.zeros((h, w), np.float32)
    reproject(rasterio.band(ds, 1), dst, dst_transform=from_origin(e_c - w / 2 * g, n_c + h / 2 * g, g, g), dst_crs=HL.tmerc(lat0, lon0),
              resampling=Resampling.average if g > 1.5 * ds.res[0] else Resampling.bilinear, dst_nodata=0)
    return dst, dst > 0


def one(a):
    s, mp, r = a
    r = dict(r, agl_m=float(r["alt"]))   # the pipeline sets' alt = height above ground (alt_takeoff_pt_dem 0)
    try:
        nat, cam = native(B + "sets/%s/images/%s" % (s, r["filename"]), r)
        yaw, pitch, roll, h = float(r["yaw"]), float(r["pitch"]), float(r["roll"]), float(r["alt"])
        g = HL.matching_gsd(h, cam["f_px"]); rq = HL.rectify(nat, cam, yaw, pitch, roll, h, g)
        q = rq.image; val = np.asarray(rq.valid, bool); qh, qw = q.shape
        val = cv2.erode(val.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        c_orig = rq.to_original(np.array([[qw / 2.0, qh / 2.0]]))
        ep, npo = HL.apply_h(HL.ho_pose(cam, yaw, pitch, roll, h), c_orig)[0]
        rad = int(np.ceil(RAD_M / g))
        pan, mv = window(mp, float(r["lat_gtruth"]), float(r["lon_gtruth"]), ep, npo, g, qw + 2 * rad, qh + 2 * rad)
        win = stretch(pan, mv)
        if win is None or mv.mean() < 0.8:
            return dict(set=s, name=r["filename"], skip="map valid < 0.8")
        Fq, Fw = cfog(q), cfog(win); res = 0
        for k in range(Fq.shape[2]):
            res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=val.astype(np.float32))
        u, v, top, second, z = peak(res / Fq.shape[2], False)
        du, dv = u - rad, v - rad
        return dict(set=s, name=r["filename"], h=h, g=g, de_m=float(du * g), dn_m=float(-dv * g), top=float(top), second=float(second), z=float(z))
    except Exception as e:  # noqa: BLE001
        return dict(set=s, name=r.get("filename"), skip="error: %s" % str(e)[:120])


if __name__ == "__main__":
    import pandas as pd
    from multiprocessing import Pool
    out = sys.argv[1]; jobs = []
    for s in sys.argv[2:]:
        mp = json.load(open(B + "maps/%s/config.json" % json.load(open(B + "sets/%s/set.json" % s))["map"]))["map"]   # the set names its map (mt_ sets drop the split)
        for r in pd.read_csv(B + "sets/%s/metadata.csv" % s).to_dict("records"):
            jobs.append((s, mp, r))
    print("frames", len(jobs), flush=True)
    with Pool(int(os.environ.get("OFF_PROCS", 40))) as pool, open(out, "w") as f:
        for rec in pool.imap_unordered(one, jobs, chunksize=2):
            f.write(json.dumps(rec) + "\n")
    print("done", flush=True)
