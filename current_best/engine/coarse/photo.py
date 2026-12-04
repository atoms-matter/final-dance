"""Photo preparation: 16-bit file to a nadir, north-up 8-bit canvas. Shared by every ranker."""
import math

import cv2
import numpy as np

from coarse.common import u01


def load_frame(path, cam):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16:
        raise ValueError(f"{path}: expected a 16-bit PNG")
    raw = raw.astype(np.float32)
    if __import__('os').environ.get('NADIR_INVERT_QUERY'):  # audit 19 Nov (default off): night proxy, thermal polarity inverted (0 stays 0)
        nz = raw > 0
        raw = np.where(nz, raw[nz].max() + raw[nz].min() - raw, 0).astype(np.float32) if nz.any() else raw
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    K0 = np.array([[cam["cam_fx"], 0, cam["cam_cx"]], [0, cam["cam_fy"], cam["cam_cy"]], [0, 0, 1.0]])
    Kn = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
    und = cv2.undistort(raw, K0, np.array([cam[k] for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")]), None, Kn)
    v = und[und > 0]
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0.0, 1.0)
    return np.clip((und - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


_LAP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def texture_share(path, cell=16, blur=2.0, k=1.0, min_valid=0.7):
    """Share of the frame with real detail, on the raw 16-bit counts (5 Dec). -> (share 0..1, sensor noise in counts).
    A cell (cell x cell px, at least min_valid of it non-zero) has detail when the std of the blurred counts is at least k x the frame's
    own sensor noise (robust Laplacian estimate, Immerkaer 1996). Unlike info_frac it does not depend on the 1-99 % stretch of load_frame,
    which turns pure noise into full contrast and a field with a few hot spots into a flat picture."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
    valid = raw > 0
    lap = cv2.filter2D(raw, -1, _LAP)[1:-1, 1:-1][valid[1:-1, 1:-1]]
    noise = max(1.4826 * float(np.median(np.abs(lap))) / 6.0, 1e-6) if lap.size else 1e-6
    sm = cv2.GaussianBlur(raw, (0, 0), blur)
    h, w = (raw.shape[0] // cell) * cell, (raw.shape[1] // cell) * cell
    blocks = lambda a: a[:h, :w].reshape(h // cell, cell, w // cell, cell).swapaxes(1, 2).reshape(-1, cell * cell)
    ok = blocks(valid).mean(1) >= min_valid
    if not ok.any():
        return 0.0, noise
    return float((blocks(sm)[ok].std(1) >= k * noise).mean()), noise


def rectify(img, cam, h, mpp, north_az, cell, margin=1.1, antialias=False):
    """Undistorted frame -> nadir, grid north up, canvas centre = the UAV's nadir point; canvas side a multiple of cell. -> (canvas uint8, mask).
    antialias: Gaussian blur before shrinking, sigma (r - 1) / 2 at a shrink factor r > 1.25 (scikit-image's default rule, fixed a priori, 30 Nov).
    warpPerspective has no area filter (INTER_AREA falls back to bilinear), so without it a shrunk canvas is aliased while the map copies are
    box-averaged (Resampling.average)."""
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    K = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
    y, p, r = (math.radians(cam[k]) for k in ("yaw", "pitch", "roll"))
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1.0, 0], [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    B = np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])     # camera (right, down, optical) -> body FRD: image down = front, image right = left
    na = math.radians(north_az)
    A = np.array([[math.sin(na), math.cos(na), 0], [-math.cos(na), math.sin(na), 0], [0, 0, 1.0]])   # NED -> (grid east, grid south, down)
    side = img.shape[1] ** 2 + img.shape[0] ** 2
    ft = h / mpp
    N = int(math.ceil(math.sqrt(side) * (ft / fx) * margin / cell)) * cell
    Kt = np.array([[ft, 0, N / 2], [0, ft, N / 2], [0, 0, 1.0]])
    H = Kt @ A @ Rz @ Ry @ Rx @ B @ np.linalg.inv(K)
    r = fx / ft
    if antialias and r > 1.25:
        img = cv2.GaussianBlur(img, (0, 0), (r - 1) / 2)
    canvas = cv2.warpPerspective(img, H, (N, N), flags=cv2.INTER_AREA if ft < fx else cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones(img.shape, np.uint8), H, (N, N), flags=cv2.INTER_NEAREST)
    return canvas, mask



def reach(f, mpp, cell, scale):
    """Metres from a photo's centre to its canvas edge at the largest scale searched: the map the search can touch beyond the 5 km circle.
    shortcut: takes the photo size from the camera's centre point, assumed to be mid-image."""
    cam = f["cam"]
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    diag = 2 * math.hypot(cam["cam_cx"], cam["cam_cy"])
    return (math.ceil(diag * (f["h"] * scale / mpp / fx) * 1.1 / cell) + 1) * cell * mpp / 2


def canvas_of(f, img, north_az, mpp, cell, cfg, dyaw=0.0, dscale=1.0, antialias=False):
    """Undistorted frame -> (canvas uint8, mask): nadir, north up, UAV at the centre, side a multiple of cell."""
    yaw_e = float(cfg.get("yaw_err_deg", 0)) * (1 if u01(f["key"], "ys") < 0.5 else -1)
    sc_e = 1 + float(cfg.get("scale_err", 0)) * (1 if u01(f["key"], "ss") < 0.5 else -1)
    yaw_e, sc_e = yaw_e + dyaw, sc_e * dscale
    cam = dict(f["cam"])
    cam["yaw"] = cam["yaw"] + yaw_e
    return rectify(img, cam, f["h"] * sc_e, mpp, north_az, cell, antialias=antialias)
