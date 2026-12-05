import os

import cv2

NUM = ("lat_sc", "lon_sc", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
       "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2", "lat_gtruth", "lon_gtruth")
OPTIONAL0 = ("alt_takeoff_pt_dem", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")


def parse(row):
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


def fine_record(m, image_path, scratch):
    from nadir import d1 as D1
    K, dist = D1.camera_of(m)
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"unreadable image {image_path}")
    und, Kn = D1.undistort(raw, K, dist)
    os.makedirs(scratch, exist_ok=True)
    p = os.path.join(scratch, "undistorted.png")
    if not cv2.imwrite(p, und):
        raise OSError(f"could not write undistorted frame to {p}")
    y, h = float(m["yaw"]), float(m["alt"])
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]
    return dict(name=stem, image=p, prior_lat=m["lat_sc"], prior_lon=m["lon_sc"], camera=dict(width=int(und.shape[1]), height=int(und.shape[0]), f_px=float(Kn[0, 0]), cx=float(Kn[0, 2]),
                                                cy=float(Kn[1, 2]), dist=None),
                attitude_deg=dict(yaw=y, pitch=float(m["pitch"]), roll=float(m["roll"])), height_takeoff_m=h, height_agl_m=h,
                takeoff_elev_m=(None if m.get("_takeoff_missing") else float(m.get("alt_takeoff_pt_dem") or 0.0)))
