"""adapter_new step 1a (22 Nov): model-free CFOG check of boson_real TRAIN frames against the Merged-Split boson fake-pan map (maps/boson/ref.tif, 1 m, UTM 40N).
Same geometry as stage-0's hif_offset.py: undistorted frame (k = 0 here) -> 1-99 % stretch -> rectified north-up from yaw / pitch / roll / agl at the matching gsd
(hiflib.rectify, PS convention: image up = yaw + 180) -> map window around where the truth pose puts the rendering's centre -> masked CFOG correlation.
Search (rules in STAGE1_REPORT 22 Nov 14:30): translation +-RAD_M, rotation grid -6..+6 deg (coarse 3 deg, fine 1.5 deg), scale 0.95 / 1.00 / 1.05.
Output per frame: shift east / north (m), du / dv (px), rot, scale, best and second peak, z; FLIP=1 renders with yaw + 180 (heading-convention check).
  boson_cfog.py OUT.jsonl N|all [K/N]       N = evenly spaced frames of the sorted train strip; all = every boson train frame (shard K of N)"""
import csv, json, os, sys
import numpy as np, cv2
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code")
import hiflib as HL
from hif_classic import cfog, peak

MS = "/scratch/yashm.iitp/Merged-Split/"
MAP = MS + "maps/boson/ref.tif"
RAD_M = float(os.environ.get("BOS_RAD_M", 40.0))
FLIP = os.environ.get("FLIP", "0") == "1"
ROTS = (-6.0, -3.0, 0.0, 3.0, 6.0); SCS = (0.95, 1.0, 1.05)
_DS = None


def window(lat0, lon0, e_c, n_c, g, w, h):
    """float pan window (h, w) north-up at g m/px centred (e_c, n_c) m from (lat0, lon0), and its valid mask."""
    global _DS
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    if _DS is None:
        _DS = rasterio.open(MAP)
    dst = np.zeros((h, w), np.float32)
    reproject(rasterio.band(_DS, 1), dst, dst_transform=from_origin(e_c - w / 2 * g, n_c + h / 2 * g, g, g), dst_crs=HL.tmerc(lat0, lon0),
              resampling=Resampling.average if g > 1.5 else Resampling.bilinear, dst_nodata=0)
    return dst, dst > 0


def stretch(pan, valid):
    v = pan[valid]
    if v.size < 100:
        return None
    lo, hi = np.percentile(v, (0.5, 99.5))
    return np.where(valid, np.clip((pan - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255), 0).astype(np.uint8)


def load_native(r):
    raw = cv2.imread(MS + r["image"], cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(r["image"])
    K, dist = HL.D1.camera_of({k: float(r[k]) for k in ("cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")})
    und, Kn = HL.D1.undistort(raw, K, dist)
    f = und.astype(np.float32); lo, hi = np.percentile(f, (1, 99))
    n8 = np.clip((f - lo) / max(float(hi - lo), 1.0) * 255.0, 0, 255).astype(np.uint8)
    return n8, dict(width=int(und.shape[1]), height=int(und.shape[0]), f_px=float(Kn[0, 0]), cx=float(Kn[0, 2]), cy=float(Kn[1, 2]), dist=None)


def corr(Fw, q, val):
    Fq = cfog(q); res = 0
    for k in range(Fq.shape[2]):
        res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=val.astype(np.float32))
    return peak(res / Fq.shape[2], False)


def one(r):
    try:
        native, cam = load_native(r)
        yaw = float(r["yaw"]) + (180.0 if FLIP else 0.0); pitch, roll, h = float(r["pitch"]), float(r["roll"]), float(r["alt"])
        g = HL.matching_gsd(h, cam["f_px"]); rq = HL.rectify(native, cam, yaw, pitch, roll, h, g)
        q0 = rq.image; v0 = np.asarray(rq.valid, bool); qh, qw = q0.shape
        if v0.mean() < 0.3:
            return dict(name=r["filename"], site=r["site"], skip="query valid < 0.3")
        c_orig = rq.to_original(np.array([[qw / 2.0, qh / 2.0]]))
        ep, npo = HL.apply_h(HL.ho_pose(cam, yaw, pitch, roll, h), c_orig)[0]
        rad = int(np.ceil(RAD_M / g))
        pan, mv = window(float(r["lat_gtruth"]), float(r["lon_gtruth"]), ep, npo, g, qw + 2 * rad, qh + 2 * rad)
        win = stretch(pan, mv)
        if win is None or mv.mean() < 0.8:
            return dict(name=r["filename"], site=r["site"], skip="map valid < 0.8")
        Fw = cfog(win)

        def at(rot, sc):
            A = cv2.getRotationMatrix2D((qw / 2.0, qh / 2.0), float(rot), float(sc))
            q = cv2.warpAffine(q0, A, (qw, qh), flags=cv2.INTER_LINEAR, borderValue=0)
            m = cv2.warpAffine(v0.astype(np.uint8), A, (qw, qh), flags=cv2.INTER_NEAREST, borderValue=0)
            m = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0
            if m.mean() < 0.2:
                return None
            return corr(Fw, q, m)
        best = None
        for rot in ROTS:
            for sc in SCS:
                o = at(rot, sc)
                if o and (best is None or o[2] > best[0][2]):
                    best = (o, rot, sc)
        if best is None:
            return dict(name=r["filename"], site=r["site"], skip="no valid search cell")
        _, r0, s0 = best
        for rot in (r0 - 1.5, r0 + 1.5):
            o = at(rot, s0)
            if o and o[2] > best[0][2]:
                best = (o, rot, s0)
        (u, v, top, second, z), rot, sc = best
        du, dv = u - rad, v - rad
        return dict(name=r["filename"], site=r["site"], h=h, g=g, de_m=float(du * g), dn_m=float(-dv * g), du=float(du), dv=float(dv), rot=rot, scale=sc,
                    top=float(top), second=float(second), ratio=float(top / max(second, 1e-6)), z=float(z), qvalid=float(v0.mean()), flip=FLIP)
    except Exception as e:  # noqa: BLE001
        return dict(name=r.get("filename"), site=r.get("site"), skip="error: %s" % str(e)[:160])


if __name__ == "__main__":
    from multiprocessing import Pool
    out, n = sys.argv[1], sys.argv[2]
    k, nn = (int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
    rows = [r for r in csv.DictReader(open(MS + "metadata_train.csv")) if r["source"] == "boson_real"]
    rows.sort(key=lambda r: (r["site"], int(r["filename"].rsplit("_", 1)[1].split(".")[0]) if r["filename"].rsplit("_", 1)[1].split(".")[0].isdigit() else 0, r["filename"]))
    if os.environ.get("KEEP"):   # only the frames listed (one filename per line, header 'filename'), e.g. the thinned set
        keep = {l.strip() for l in open(os.environ["KEEP"]) if l.strip() and l.strip() != "filename"}
        rows = [r for r in rows if r["filename"] in keep]
    if n != "all":
        rows = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, int(n)).round().astype(int))]
    rows = rows[k::nn]
    print("frames", len(rows), "flip", FLIP, flush=True)
    with Pool(int(os.environ.get("PROCS", 32))) as pool, open(out, "w") as f:
        for i, rec in enumerate(pool.imap_unordered(one, rows, chunksize=2)):
            f.write(json.dumps(rec) + "\n")
            if (i + 1) % 200 == 0:
                f.flush(); print(i + 1, "done", flush=True)
    print("BOSON_CFOG_DONE", len(rows), flush=True)
