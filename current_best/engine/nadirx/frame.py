"""One metadata row (the organisers' columns, interface/metadata.schema.json) -> the two frame forms the stages use.

coarse: MVP_Orin's dev-frame dict (coarse/frames.py): key, cam (the row), path, scene, lat/lon (only used for the map's north direction),
        gsd = max(alt, 1) / mean(fx, fy), h = alt.
fine:   best-ship's record (nadir/ir_engine.py docstring): an undistorted image written to a scratch folder, its camera, the attitude
        (PS convention), heights. The same height feeds both, so a wrong `alt` is wrong in both.
Simulated errors (tests only) are signed by a hash of the KEY, which callers set to the file name (build plan M0: never the manifest path).
"""
import hashlib
import os

import cv2

NUM = ("lat_sc", "lon_sc", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
       "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2", "lat_gtruth", "lon_gtruth")
OPTIONAL0 = ("alt_takeoff_pt_dem", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")


def u01(key, salt=""):
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def parse(row):
    """CSV row (strings) -> floats where numeric; missing optional distortion terms -> 0."""
    m = dict(row)
    for k in NUM:
        v = m.get(k)
        if v is None or str(v).strip() == "":
            if k in OPTIONAL0:
                m[k] = 0.0
                if k == "alt_takeoff_pt_dem":
                    m["_takeoff_missing"] = True
            continue
        m[k] = float(v)
    return m


def coarse_frame(m, image_path, scene, key=None):
    cam = {k: m[k] for k in m}
    return dict(key=key or m["filename"], kind="dev", cam=cam, path=str(image_path), scene=str(scene), lat=m["lat_sc"], lon=m["lon_sc"],
                gsd=max(float(m["alt"]), 1.0) / ((m["cam_fx"] + m["cam_fy"]) / 2), h=float(m["alt"]), night=False)


def fine_record(m, image_path, scratch, key=None, err=None):
    """best-ship record from a row: undistort (nadir.d1.undistort, as T10 / best-ship's d1 queries), write it under `scratch`.
    err = dict(yaw_err_deg, scale_err) applies the test errors with the same sign rule as coarse/photo.py canvas_of (salts 'ys', 'ss')."""
    from nadir import d1 as D1
    key = key or m["filename"]
    K, dist = D1.camera_of(m)
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"unreadable image {image_path}")
    if os.environ.get('NADIR_INVERT_QUERY'):  # audit 19 Nov (default off): night proxy, thermal polarity inverted (0 stays 0)
        import numpy as _np
        nz = raw > 0
        if nz.any():
            raw = _np.where(nz, int(raw[nz].max()) + int(raw[nz].min()) - raw.astype(_np.int64), 0).astype(raw.dtype)
    und, Kn = D1.undistort(raw, K, dist)
    os.makedirs(scratch, exist_ok=True)
    p = os.path.join(scratch, "undistorted.png")
    if not cv2.imwrite(p, und):
        raise OSError(f"could not write undistorted frame to {p}")
    y, h = float(m["yaw"]), float(m["alt"])
    if err:
        y += float(err.get("yaw_err_deg", 0)) * (1 if u01(key, "ys") < 0.5 else -1)
        h *= 1 + float(err.get("scale_err", 0)) * (1 if u01(key, "ss") < 0.5 else -1)
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]
    return dict(name=stem, image=p, prior_lat=m["lat_sc"], prior_lon=m["lon_sc"], camera=dict(width=int(und.shape[1]), height=int(und.shape[0]), f_px=float(Kn[0, 0]), cx=float(Kn[0, 2]),
                                                cy=float(Kn[1, 2]), dist=None),
                attitude_deg=dict(yaw=y, pitch=float(m["pitch"]), roll=float(m["roll"])), height_takeoff_m=h, height_agl_m=h,
                takeoff_elev_m=(None if m.get("_takeoff_missing") else float(m.get("alt_takeoff_pt_dem") or 0.0)))  # audit 19 Nov: None = column missing / empty (0 is a real value only with the engine's plausibility check)
