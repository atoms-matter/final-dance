"""hif_fine_v1 pair library for fine-matcher (MINIMA-LoFTR) training: HyTES-derived thermal frames against their satellite maps, with the RUN-TIME geometry of the fine stage
(repo_v4 fine_bs: undistort -> rectify north-up with yaw / pitch / roll at the matching gsd -> 640 x 480 canvas; map window north-up at the same gsd).

Label of a frame = Ho, a 3x3 homography from pixels of the UNDISTORTED frame to (east, north) metres from the frame's raw truth position (lat_gtruth, lon_gtruth), in the MAP's registration:
  kind good : from a stock MINIMA-LoFTR match that agrees with the flight line's audited offset (hif_refine.py)
  kind hard : from the pose and height, moved by the line's audited offset (no usable match)
Pair format = ftcore.data dicts (as thermal_uav/ftlow/code/lowdata.py): img0 query canvas, img1 map window, H canvas -> window (None = impostor), valid0, valid1, gsd, alt, neg, meta.
Training pairs may render the query with PERTURBED metadata (heading, height, tilt): H stays exact because the label is attached to the frame's own pixels."""
import json, os, sys
os.environ.setdefault("GTIFF_MAX_CUMULATED_MEM_USAGE", "8000000000")
import numpy as np, cv2

R = "/scratch/yashm.iitp/"; D = R + "ideaforge_hytes_finetune/"; O = R + "hif_fine_v1/"; REPO = R + "full_v/repo_v4"
FT = os.environ.get("HIF_FT", O + "ft_run1/")
for p in (REPO, REPO + "/fine_bs", REPO + "/fine_bs/scripts"):
    if p not in sys.path:
        sys.path.insert(0, p)
from nadir import d1 as D1, oblique as OB, uav_position as UP, rectification as RT   # noqa: E402

CW, CH = map(int, os.environ.get("HIF_CANVAS", "640x480").split("x"))   # stage 5: HIF_CANVAS=640x704 trains at the canvas-fit inference size (dev: width 640, height 480-704)
CONV = OB.Convention(0.0, "abs_pitch", "ps")
BOSON_MAP = "/scratch/yashm.iitp/Merged-Split/maps/boson/ref.tif"
PANW = np.array([0.2889, 0.1828, 0.1556, 0.3727], np.float32)   # Cartosat-3 PAN bandwidth shares of R, G, B, NIR (to_pan.py; lowlib uses the first three)
NUM = ("lat_gtruth", "lon_gtruth", "agl_m", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")


def load_native(r):
    """(the undistorted frame as uint8 exactly as the engine reads it: 1st-99th percentile stretch of the raw16, pinhole camera dict)"""
    raw = cv2.imread(r["ms_image"] if r.get("ms_image") else D + r["frame"], cv2.IMREAD_UNCHANGED)   # 22 Nov: boson rows carry their Merged-Split path
    if raw is None:
        raise FileNotFoundError(r.get("ms_image") or r["frame"])
    K, dist = D1.camera_of({k: float(r[k]) for k in NUM})
    und, Kn = D1.undistort(raw, K, dist)
    f = und.astype(np.float32); lo, hi = np.percentile(f, (1, 99))
    n8 = np.clip((f - lo) / max(float(hi - lo), 1.0) * 255.0, 0, 255).astype(np.uint8)
    return n8, dict(width=int(und.shape[1]), height=int(und.shape[0]), f_px=float(Kn[0, 0]), cx=float(Kn[0, 2]), cy=float(Kn[1, 2]), dist=None)


def rec_of(cam, yaw, pitch, roll, h):
    return dict(camera=cam, attitude_deg=dict(yaw=float(yaw), pitch=float(pitch), roll=float(roll)), height_agl_m=float(h))


def matching_gsd(h, f):
    return float(np.clip(h / f / 1.5, 0.5, 8.0))


def rectify(native, cam, yaw, pitch, roll, h, g):
    rec = rec_of(cam, yaw, pitch, roll, h)
    fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
    shape = UP.Preprocess((cam["width"], cam["height"]), float(h), (float(yaw) + 180.0) % 360.0, g, fov).shape
    return OB.Rectified(native, rec, CONV, g, shape)


def apply_h(H, pts):
    p = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(pts))] @ np.asarray(H, float).T
    return p[:, :2] / p[:, 2:]


def orig_corners(cam):
    w, h = cam["width"], cam["height"]
    return np.array([[0.2 * w, 0.2 * h], [0.8 * w, 0.2 * h], [0.8 * w, 0.8 * h], [0.2 * w, 0.8 * h]], float)


def ho_pose(cam, yaw, pitch, roll, h):
    """Ho from the pose alone: undistorted pixel -> (east, north) m from the camera foot on flat ground."""
    Rm = OB.camera_to_ned(rec_of(cam, yaw, pitch, roll, h), CONV)
    pts = orig_corners(cam)
    rays = np.c_[(pts[:, 0] - cam["cx"]) / cam["f_px"], (pts[:, 1] - cam["cy"]) / cam["f_px"], np.ones(4)] @ Rm.T
    en = np.c_[h * rays[:, 1] / rays[:, 2], h * rays[:, 0] / rays[:, 2]]
    return cv2.getPerspectiveTransform(pts.astype(np.float32), en.astype(np.float32)).astype(np.float64)


def ho_match(rq, H, crop_px, g):
    """Ho from a matched homography H (rectified window px -> crop px); the crop is crop_px square at g m/px, north-up, centred on the optical-axis ground point (rq.axis_ne from the foot)."""
    cam = rq.rec["camera"]; pts = orig_corners(cam)
    rp = np.array([RT.original_pixel_to_rectified(p, rq.K, None, rq.R, rq.h, rq.meta)[0] for p in pts])
    cp = apply_h(H, rp)
    n, e = rq.axis_ne
    en = np.c_[(cp[:, 0] - crop_px / 2) * g + e, (crop_px / 2 - cp[:, 1]) * g + n]
    return cv2.getPerspectiveTransform(pts.astype(np.float32), en.astype(np.float32)).astype(np.float64)


def tmerc(lat, lon):
    return f"+proj=tmerc +lat_0={lat} +lon_0={lon} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"


class Maps:
    """Pan-like windows of the 4-band maps (one instance per worker process)."""

    def __init__(self, limits=True):
        self.ds = {}
        self.lim = json.load(open(FT + "pan_limits.json")) if limits and os.path.exists(FT + "pan_limits.json") else {}

    def open(self, sat_map):
        import rasterio
        if sat_map not in self.ds:
            self.ds[sat_map] = rasterio.open(D + sat_map)
        return self.ds[sat_map]

    def window(self, sat_map, lat0, lon0, e_c, n_c, g, w=CW, h=CH, raw=False):
        """uint8 (h, w) north-up at g m/px, centred (e_c, n_c) metres from (lat0, lon0); 0 = no map. raw: the float pan and its valid mask instead."""
        import rasterio
        from rasterio.warp import reproject, Resampling
        from rasterio.transform import from_origin
        if sat_map == "BOSON":   # 22 Nov adapter_new: Merged-Split boson fake-pan (3 identical uint8 bands, 1 m, already 1-99 % stretched; same file as eval)
            if "BOSON" not in self.ds:
                self.ds["BOSON"] = rasterio.open(BOSON_MAP)
            dst = np.zeros((h, w), np.float32)
            reproject(rasterio.band(self.ds["BOSON"], 1), dst, dst_transform=from_origin(e_c - w / 2 * g, n_c + h / 2 * g, g, g), dst_crs=tmerc(lat0, lon0),
                      resampling=Resampling.average if g > 1.5 else Resampling.bilinear, dst_nodata=0)
            if raw:
                return dst, dst > 0
            return np.where(dst > 0, np.clip(dst, 1, 255), 0).astype(np.uint8)
        ds = self.open(sat_map)
        dst = np.zeros((4, h, w), np.float32)
        reproject(rasterio.band(ds, [1, 2, 3, 4]), dst, dst_transform=from_origin(e_c - w / 2 * g, n_c + h / 2 * g, g, g), dst_crs=tmerc(lat0, lon0),
                  resampling=Resampling.average if g > 1.5 * ds.res[0] else Resampling.bilinear, dst_nodata=0)
        pan = (dst * PANW[:, None, None]).sum(0); valid = dst[:3].sum(0) > 0
        if raw:
            return pan, valid
        lo, hi = self.lim[sat_map]
        return np.where(valid, np.clip((pan - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255), 0).astype(np.uint8)


def pan_limits(sat_map):
    import rasterio
    with rasterio.open(D + sat_map) as ds:
        k = max(1, int(max(ds.height, ds.width) / 1500))
        a = ds.read(out_shape=(4, max(ds.height // k, 1), max(ds.width // k, 1))).astype(np.float32)
    pan = (a * PANW[:, None, None]).sum(0); v = pan[a[:3].sum(0) > 0]
    return sat_map, [float(x) for x in np.percentile(v, (0.5, 99.5))] if v.size else [0.0, 1.0]


def photo(n8, rng, src="hytes"):
    """sensor-side appearance jitter of the stretched frame (as lowlib.render_d1): gamma, contrast / offset, blur, noise."""
    f = n8.astype(np.float32) / 255.0
    f = f ** rng.uniform(0.75, 1.3)
    f = f * rng.uniform(0.7, 1.0) + rng.uniform(0.0, 0.25)
    if rng.random() < 0.5:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.3, 0.8))
    f = f + rng.normal(0, rng.uniform(0.0, 0.025), f.shape)
    sa = __import__("sensor_aug").params(src)   # 21 Nov (default off): dev2-fitted vignette + blur on the native frame (sensor_aug.py)
    if sa:
        f = __import__("sensor_aug").apply(np.clip(f, 0, 1).astype(np.float32), rng, *sa)
    return np.clip(f * 254 + 1, 1, 255).astype(np.uint8)


def degrade_map(win, rng):
    """map-side appearance jitter (lowlib.degrade_map without its 0.5 m specific parts): softness, contrast, a smooth brightness field, gamma, grey-level quantisation, JPEG."""
    f = win.astype(np.float32); valid = win > 0
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.3, 0.9))
    m = f[valid].mean() if valid.any() else 128
    f = (f - m) * rng.uniform(0.7, 1.0) + m
    h, w = f.shape
    fld = cv2.resize(rng.normal(0, 1, (4, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    f = np.clip(f * (1 + 0.12 * fld), 1, 255)
    f = 255 * (f / 255) ** rng.uniform(0.8, 1.25)
    L = int(rng.uniform(150, 230)); f = np.round(f / 255 * L) / L * 255
    out = np.where(valid, np.clip(f, 1, 255), 0).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(75, 95))])
    out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return np.where(valid, np.maximum(out, 1), 0).astype(np.uint8)


def load_labels_v2(splits=("train",), status=("verified",), usable=True, path=None):
    """Stage-0 labels (stage0_labels.py + stage0_split.py): manifest rows with shift_e_m / shift_n_m; kind = label status. usable: map usable at the matching gsd,
    water <= 0.2, not low contrast."""
    import pandas as pd
    L = pd.read_csv(path or (O + "stage0/frames_split_labels.csv.gz"), low_memory=False)
    L = L[L.split.isin(splits) & L.label_status.isin(status)]
    if usable:
        L = L[L.map_ok & (L.water <= 0.2) & ~L.low_contrast]
    m = pd.read_csv(D + "manifest.csv", low_memory=False).drop(columns=["split"]).set_index("filename")
    rows = []
    for l in L.itertuples(index=False):
        r = dict(m.loc[l.filename]); r.update(filename=l.filename, split=l.split, kind=l.label_status, shift_e_m=float(l.shift_e_m), shift_n_m=float(l.shift_n_m),
                                              unc_px=float(l.unc_px), cluster=l.cluster, line_id=r.get("line_id", l.source)); rows.append(r)
    return rows


def load_labels(splits=("train",), kinds=("good", "hard", "roma")):
    import pandas as pd
    d = pd.read_csv(FT + "labels.csv", low_memory=False)
    mv = [x for x in os.environ.get("HIF_VAL_SITES", "").split(",") if x]
    if mv:
        d.loc[d.site.isin(mv) & (d.split == "train"), "split"] = "val"
    d = d[d.split.isin(splits) & d.kind.isin(kinds)]
    rows = d.to_dict("records")
    for r in rows:
        r["Ho"] = np.array([r["ho%d" % i] for i in range(9)], float).reshape(3, 3)
    return rows


_M = None


def maps():
    global _M
    if _M is None:
        _M = Maps()
    return _M


def make_pair(r, seed, kind="pos", rows=None, perturb=True, jitter=True):
    """kind: pos | negA (same map, the frame's footprint outside the window) | negB (a window of another site at the same gsd)."""
    rng = np.random.default_rng(seed); M = maps()
    native, cam = load_native(r)
    if jitter:
        native = photo(native, rng, r.get("aug_src", "hytes"))
    yaw, pitch, roll, h = float(r["yaw"]), float(r["pitch"]), float(r["roll"]), float(r["agl_m"])
    if r.get("Ho") is None and r.get("shift_e_m") is not None:   # stage-0 labels (labels_v2): truth pose moved by the measured map shift (metres east / north)
        r = dict(r, Ho=np.array([[1, 0, float(r["shift_e_m"])], [0, 1, float(r["shift_n_m"])], [0, 0, 1.0]]) @ ho_pose(cam, yaw, pitch, roll, h))
    yp, pp, rp, hp = yaw, pitch, roll, h
    if perturb and rng.random() < 0.7:   # what the run-time sees: metadata with errors
        yp, hp, pp, rp = yaw + rng.uniform(-5, 5), h * rng.uniform(0.9, 1.1), pitch + rng.normal(0, 1.0), roll + rng.normal(0, 1.0)
    g = matching_gsd(hp, cam["f_px"])
    if perturb and rng.random() < 0.15:  # the gsd-retry stage matches at 1.5 x
        g *= 1.5
    rq = rectify(native, cam, yp, pp, rp, hp, g)
    q = rq.image; qh, qw = q.shape
    qx, qy = (CW - qw) // 2, (CH - qh) // 2
    can = np.full((CH, CW), int(np.median(q)), np.uint8); val = np.zeros((CH, CW), bool)
    x0, y0, x1, y1 = max(qx, 0), max(qy, 0), min(qx + qw, CW), min(qy + qh, CH)
    can[y0:y1, x0:x1] = q[y0 - qy:y1 - qy, x0 - qx:x1 - qx]
    val[y0:y1, x0:x1] = np.asarray(rq.valid, bool)[y0 - qy:y1 - qy, x0 - qx:x1 - qx]
    rect_pts = np.array([[0.2 * qw, 0.2 * qh], [0.8 * qw, 0.2 * qh], [0.8 * qw, 0.8 * qh], [0.2 * qw, 0.8 * qh]], float)
    en = apply_h(r["Ho"], rq.to_original(rect_pts))             # the true ground (map registration) of four pixels of this rendering
    e0, n0 = apply_h(r["Ho"], [[cam["cx"], cam["cy"]]])[0]       # footprint centre
    can_pts = (rect_pts + [qx, qy]).astype(np.float32)
    lat0, lon0, smap = float(r["lat_gtruth"]), float(r["lon_gtruth"]), r["sat_map"]
    H, win = None, None
    if kind == "pos":
        ys, xs = np.nonzero(val); ys, xs = ys[::53], xs[::53]
        for _ in range(8):
            c = 0.06 if rng.random() < 0.3 else 0.45             # 30 %: the window centred on the footprint (what a correct coarse spot gives)
            ec, nc = e0 + rng.uniform(-c, c) * CW * g, n0 + rng.uniform(-c, c) * CH * g
            wp = np.c_[(en[:, 0] - ec) / g + CW / 2, (nc - en[:, 1]) / g + CH / 2].astype(np.float32)
            Hc = cv2.getPerspectiveTransform(can_pts, wp).astype(np.float64)
            p = apply_h(Hc, np.c_[xs, ys])
            if ((p[:, 0] >= 0) & (p[:, 0] < CW) & (p[:, 1] >= 0) & (p[:, 1] < CH)).mean() < 0.35:
                continue
            w_ = M.window(smap, lat0, lon0, ec, nc, g)
            if (w_ > 0).mean() >= 0.6:
                H, win = Hc, w_
                break
        if H is None:
            raise ValueError("no positive window")
    elif kind in ("negA", "negN"):
        for _ in range(8):
            dx, dy = rng.uniform(-2.5, 2.5) * CW * g, rng.uniform(-2.5, 2.5) * CH * g
            if kind == "negN":   # near-shift impostor: the SAME map just beside the footprint (no overlap), as the neighbouring windows of a pipeline crop
                if rng.random() < 0.5:
                    dx, dy = rng.choice([-1, 1]) * rng.uniform(1.0, 1.3) * (CW / 2 + qw / 2 + 5) * g, rng.uniform(-0.5, 0.5) * CH * g
                else:
                    dx, dy = rng.uniform(-0.5, 0.5) * CW * g, rng.choice([-1, 1]) * rng.uniform(1.0, 1.3) * (CH / 2 + qh / 2 + 5) * g
            if abs(dx) < (CW / 2 + qw / 2 + 5) * g and abs(dy) < (CH / 2 + qh / 2 + 5) * g:
                continue
            w_ = M.window(smap, lat0, lon0, e0 + dx, n0 + dy, g)
            if (w_ > 0).mean() >= 0.6:
                win = w_
                break
        if win is None and kind == "negN":
            raise ValueError("no near-shift window")
        if win is None:
            kind = "negB"
    if kind == "negB":
        for _ in range(12):
            o = rows[int(rng.integers(len(rows)))]
            if o["site"] == r["site"]:
                continue
            w_ = M.window(o["sat_map"], float(o["lat_gtruth"]), float(o["lon_gtruth"]), rng.uniform(-200, 200), rng.uniform(-200, 200), g)
            if (w_ > 0).mean() >= 0.6:
                win = w_
                break
        if win is None:
            raise ValueError("no impostor window")
    if jitter:
        win = degrade_map(win, rng)
    return dict(img0=can, img1=win, H=H, valid0=val, valid1=win > 0, gsd=np.float32(g), alt=np.float32(h), day=True, neg=H is None,
                meta=dict(name=r["filename"], kind=kind, h_t=h, lab=r["kind"], site=r["site"], src=r["sat_source"]))


def thermal_look(S, rng):
    """map patch (uint8, 0 = no map) -> a thermal-like rendering (stage 5 synthetic pairs, PLAN_STAGES data engine): polarity (p 0.5), gamma, low
    resolution (down / up by 1-2.5), blur, sensor noise, fixed-pattern column stripes (p 0.3), CLAHE (p 0.3). 0 stays 0, valid pixels >= 1."""
    valid = S > 0
    f = S.astype(np.float32) / 255.0
    if rng.random() < 0.5:
        f = 1.0 - f
    f = np.clip(f, 1e-3, 1) ** rng.uniform(0.6, 1.6)
    h, w = f.shape
    k = rng.uniform(1.0, 2.5)
    if k > 1.05:
        f = cv2.resize(cv2.resize(f, (max(8, int(w / k)), max(8, int(h / k))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.5))
    f = f * rng.uniform(0.6, 1.0) + rng.uniform(0.0, 0.3)
    f = f + rng.normal(0, rng.uniform(0.005, 0.03), f.shape)
    if rng.random() < 0.3:
        f = f + rng.normal(0, rng.uniform(0.005, 0.02), (1, w))
    out = np.clip(f * 254 + 1, 1, 255).astype(np.uint8)
    if rng.random() < 0.3:
        out = np.maximum(cv2.createCLAHE(clipLimit=rng.uniform(1.5, 3.0), tileGridSize=(8, 8)).apply(out), 1)
    out[~valid] = 0
    return out


def make_syn(r, seed, look=True):
    """Synthetic positive pair (stage 5): the query is a map patch rendered thermal-like, as a rectified frame looks (a rotated footprint drawn north-up,
    0 outside), with a small random warp standing in for metadata error; the window is the same map at the same gsd. H (canvas -> window) is exact by
    construction. Same dict format as make_pair (meta.kind = 'syn'). look=False: no thermal rendering (test of H only)."""
    rng = np.random.default_rng(seed); M = maps()
    h_, fx = float(r["agl_m"]), float(r["cam_fx"])
    g = matching_gsd(h_ * rng.uniform(0.9, 1.1), fx)                                  # the run-time gsd (height known to +-10 %)
    lat0, lon0, smap = float(r["lat_gtruth"]), float(r["lon_gtruth"]), r["sat_map"]
    fw = int(np.clip(float(r["width"]) * (h_ / fx) / g * rng.uniform(0.9, 1.1), 300, 720))   # the frame footprint in matching-gsd pixels (as the real frame)
    fh = int(fw * rng.uniform(0.75, 0.82))
    th = rng.uniform(0, 2 * np.pi)                                                    # its heading (the rectified frame is drawn north-up)
    c, s = abs(np.cos(th)), abs(np.sin(th))
    qw, qh = int(fw * c + fh * s) + 2, int(fw * s + fh * c) + 2                        # bounding box = the query shape, as Preprocess
    SW, SH = qw + 64, qh + 64                                                         # source patch with a margin for the warp
    for _ in range(8):
        eq, nq = rng.uniform(-400, 400), rng.uniform(-400, 400)
        S = M.window(smap, lat0, lon0, eq, nq, g, w=SW, h=SH)
        if (S > 0).mean() < 0.9:
            continue
        a = rng.uniform(-3, 3) * np.pi / 180; sc = rng.uniform(0.95, 1.05)            # metadata error: heading +-3 deg, height +-5 %
        A = np.array([[sc * np.cos(a), -sc * np.sin(a), 0], [sc * np.sin(a), sc * np.cos(a), 0], [rng.normal(0, 2e-5), rng.normal(0, 2e-5), 1]])
        Cq = np.array([[1, 0, qw / 2], [0, 1, qh / 2], [0, 0, 1.0]]); Cs = np.array([[1, 0, -SW / 2], [0, 1, -SH / 2], [0, 0, 1.0]])
        P = Cq @ A @ Cs                                                               # source pixel -> query pixel (centres aligned)
        src = thermal_look(S, rng) if look else S
        q = cv2.warpPerspective(src, P, (qw, qh), flags=cv2.INTER_LINEAR, borderValue=0)
        box = cv2.boxPoints(((qw / 2, qh / 2), (fw, fh), np.degrees(th))).astype(np.int32)
        fm = np.zeros((qh, qw), np.uint8); cv2.fillConvexPoly(fm, box, 1)
        q[fm == 0] = 0
        qx, qy = (CW - qw) // 2, (CH - qh) // 2
        can = np.full((CH, CW), int(np.median(q[q > 0])) if (q > 0).any() else 128, np.uint8); val = np.zeros((CH, CW), bool)
        x0, y0, x1, y1 = max(qx, 0), max(qy, 0), min(qx + qw, CW), min(qy + qh, CH)
        can[y0:y1, x0:x1] = q[y0 - qy:y1 - qy, x0 - qx:x1 - qx]
        val[y0:y1, x0:x1] = (q > 0)[y0 - qy:y1 - qy, x0 - qx:x1 - qx]
        cc = np.c_[np.nonzero(val)[1][::53], np.nonzero(val)[0][::53]].astype(np.float64)
        for _w in range(8):
            ec, nc = eq + rng.uniform(-0.45, 0.45) * CW * g, nq + rng.uniform(-0.45, 0.45) * CH * g
            off = np.array([[1, 0, (eq - ec) / g + CW / 2 - SW / 2], [0, 1, (nc - nq) / g + CH / 2 - SH / 2], [0, 0, 1.0]])
            H = off @ np.linalg.inv(P) @ np.array([[1, 0, -qx], [0, 1, -qy], [0, 0, 1.0]])
            p = apply_h(H, cc)
            if ((p[:, 0] >= 0) & (p[:, 0] < CW) & (p[:, 1] >= 0) & (p[:, 1] < CH)).mean() < 0.35:
                continue
            w_ = M.window(smap, lat0, lon0, ec, nc, g)
            if (w_ > 0).mean() >= 0.6:
                win = degrade_map(w_, rng) if look else w_
                return dict(img0=can, img1=win, H=H, valid0=val, valid1=win > 0, gsd=np.float32(g), alt=np.float32(float(r["agl_m"])), day=True, neg=False,
                            meta=dict(name=r["filename"], kind="syn", h_t=float(r["agl_m"]), lab=r["kind"], site=r["site"], src=r["sat_source"]))
    raise ValueError("no synthetic pair")


def load_boson(path=None):
    """22 Nov adapter_new: checked boson_real train rows (boson_rows.csv from boson_labels.py) as make_pair rows: label = truth pose moved by the frame's own CFOG shift."""
    import csv as _csv
    path = path or os.environ["HIF_BOSON_ROWS"]
    out = []
    for r in _csv.DictReader(open(path)):
        r = dict(r); r.update(sat_map="BOSON", sat_source="boson", kind="good", aug_src="boson", line_id=r["site"], agl_m=r["alt"],
                             ms_image="/scratch/yashm.iitp/Merged-Split/" + r["image"], frame=r["filename"])
        out.append(r)
    return out


class HifPairs:
    """Map-style dataset. A frame is drawn by height band, then flight line, then frame (so no line or band dominates); frac_neg of the items are impostors (half negA, half negB).
    p_tuav of the items come from the Thermal-UAV low-altitude set (lowdata.LowPairs, 100-119 m), so one checkpoint sees 100 m to 3000 m."""

    def __init__(self, rows, n, seed=0, frac_neg=0.5, perturb=True, p_tuav=0.0, hard_weight=1.0, p_boson=0.0):
        self.rows, self.n, self.seed, self.frac_neg, self.perturb, self.p_tuav = rows, n, seed, frac_neg, perturb, p_tuav
        self.p_boson, self.boson = p_boson, None   # 22 Nov adapter_new: boson_real as its own source, p_boson of all draws; p_tuav applies inside the rest
        band = np.array([min(int(float(r["agl_m"]) // 500), 5) for r in rows]); line = np.array([str(r["line_id"]) for r in rows])
        w = np.zeros(len(rows))
        for b in np.unique(band):
            ib = np.flatnonzero(band == b); ls = np.unique(line[ib])
            for l in ls:
                il = ib[line[ib] == l]
                w[il] = 1.0 / (len(ls) * len(il))
        kw = dict(good=1.0, hard=hard_weight, roma=float(os.environ.get("HIF_ROMA_W", "1.0")))
        w *= np.array([kw.get(r["kind"], 1.0) for r in rows])
        self.p = w / w.sum()
        self.low = None
        self.hardneg, self.p_hard = [], float(os.environ.get("HIF_HARDNEG_P", "0.6"))   # round 4: impostors mined with a checkpoint (hif_mine.py), replayed
        if os.environ.get("HIF_HARDNEG"):
            import json
            by = {r["filename"]: r for r in rows}
            self.hardneg = [(by[o["name"]], o["seed"], o["kind"]) for o in json.load(open(os.environ["HIF_HARDNEG"])) if o["name"] in by]

    def __len__(self):
        return self.n

    def _low(self):
        if self.low is None:
            sys.path.insert(0, R + "thermal_uav/ftlow/code")
            import lowdata as LD
            self.low = LD.LowPairs(LD.load_labels(("train",), ("good",)), n=self.n, seed=self.seed + 7, frac_neg=self.frac_neg, roles=("train",), kinds=("good",))
        return self.low

    def __getitem__(self, i):
        g = np.random.default_rng(self.seed * 1_000_003 + i)
        if self.p_boson and g.random() < self.p_boson:
            if self.boson is None:
                self.boson = HifPairs(load_boson(), self.n, seed=self.seed + 11, frac_neg=self.frac_neg, perturb=self.perturb)
            it = self.boson[i]
            it["meta"]["src"] = "boson"
            return it
        if self.p_tuav and g.random() < self.p_tuav:
            it = self._low()[i]
            it["meta"]["src"] = "tuav"
            return it
        for _ in range(6):
            r = self.rows[int(g.choice(len(self.rows), p=self.p))]
            u = g.random()
            kind = "pos" if u >= self.frac_neg else ("negA" if u < self.frac_neg / 2 else "negB")
            if kind != "pos" and g.random() < float(os.environ.get("HIF_NEGN", "0")):   # round 11: near-shift impostors (same map, just beside the footprint)
                kind = "negN"
            try:
                syn_p = float(os.environ.get("HIF_SYN_P", "0"))   # stage 5: a synthetic positive instead of a real one (default 0 = off; no extra draw then, so old recipes are unchanged)
                if kind == "pos" and syn_p > 0 and g.random() < syn_p:
                    return make_syn(r, int(g.integers(1 << 30)))
                if kind != "pos" and self.hardneg and g.random() < self.p_hard:
                    hr, hs, hk = self.hardneg[int(g.integers(len(self.hardneg)))]
                    return make_pair(hr, hs, hk, self.rows, self.perturb)
                return make_pair(r, int(g.integers(1 << 30)), kind, self.rows, self.perturb)
            except Exception:  # noqa: BLE001  (a frame at a map edge, an unreadable tile): draw another
                continue
        raise RuntimeError("no pair after 6 draws")


# ---------------------------------------------------------------- validation (fixed pairs, the pipeline's own matching and RANSAC)
def _val_one(a):
    r, seed, kind, rows = a
    try:
        return make_pair(r, seed, kind, rows, perturb=False, jitter=True)
    except Exception:  # noqa: BLE001
        return None


def build_val(split="val", n_pos=400, n_neg=600, seed=123, procs=32):
    """Fixed validation pairs of one split: positives from GOOD-label frames only (their position is known to a few metres), impostors from every frame. No metadata perturbation."""
    import pickle
    from multiprocessing import Pool
    rows = load_labels((split,)); good = [r for r in rows if r["kind"] == "good"]
    rng = np.random.default_rng(seed)
    hp = HifPairs(good, 1); hn = HifPairs(rows, 1)
    jobs = [(good[int(rng.choice(len(good), p=hp.p))], int(rng.integers(1 << 30)), "pos", rows) for _ in range(n_pos)]
    jobs += [(rows[int(rng.choice(len(rows), p=hn.p))], int(rng.integers(1 << 30)), "negA" if i % 2 == 0 else "negB", rows) for i in range(n_neg)]
    with Pool(procs) as pool:
        P = [p for p in pool.map(_val_one, jobs, chunksize=4) if p is not None]
    pickle.dump(P, open(FT + f"val_{split}.pkl", "wb"))
    print("val", split, "pairs", len(P), "pos", sum(not p["neg"] for p in P), "neg", sum(p["neg"] for p in P), flush=True)
    return P


def run_matcher(match, mm, pairs):
    res = []
    for p in pairs:
        mk0, mk1, conf = mm.minima_pairs(match, p["img0"], p["img1"], "loftr")
        n, err = 0, float("inf")
        if len(mk0) >= 4:
            H, m = cv2.findHomography(mk0.astype(np.float32).reshape(-1, 1, 2), mk1.astype(np.float32).reshape(-1, 1, 2), cv2.RANSAC, 3.0)
            if H is not None:
                n = int(m.sum())
                if not p["neg"] and n >= 4:
                    c = apply_h(H, [[CW / 2, CH / 2]])[0]; t = apply_h(p["H"], [[CW / 2, CH / 2]])[0]
                    err = float(np.hypot(*(c - t)) * float(p["gsd"]))
        h = float(p["meta"]["h_t"])
        res.append(dict(neg=bool(p["neg"]), n=n, err=err, sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), h=h, kind=p["meta"]["kind"], lab=p["meta"].get("lab")))
    return res


def summarise(res):
    imp = np.array([r["n"] for r in res if r["neg"]]); pos = [r for r in res if not r["neg"]]
    T = next(t for t in range(1, 3000) if (imp >= t).mean() <= 0.01)

    def rate(sel):
        if not sel:
            return None
        n = np.array([r["n"] for r in sel]); e = np.array([r["err"] for r in sel]); s = np.array([r["sig"] for r in sel])
        return dict(n=len(sel), passT=float((n >= T).mean()), correct=float(((n >= T) & (e <= 2 * s)).mean()), correct1=float(((n >= T) & (e <= s)).mean()), median_inl=float(np.median(n)))
    return dict(T=T, imp_median=float(np.median(imp)), imp_p99=float(np.percentile(imp, 99)), imp_max=int(imp.max()), imp_ge35=float((imp >= 35).mean()), n_neg=len(imp),
                pos=rate(pos), pos_lt1000=rate([r for r in pos if r["h"] < 1000]), pos_ge1000=rate([r for r in pos if r["h"] >= 1000]),
                pos_good=rate([r for r in pos if r.get("lab") == "good"]), pos_roma=rate([r for r in pos if r.get("lab") == "roma"]))
