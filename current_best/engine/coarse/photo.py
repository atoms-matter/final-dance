import math

import cv2
import numpy as np

# audit 5 Dec flags, set once at start-up by configure(cfg) (nadirx.coarse.Coarse); defaults = the code before the fixes
SETTINGS = dict(canvas_exact=False, canvas_antialias=False, valid_from_mask=False)
EXACT_CAP = 3.0     # canvas_exact: never more than this many times the old diagonal x 1.1 size (near-horizon corners)


def configure(cfg):
    for k in SETTINGS:
        SETTINGS[k] = bool(cfg.get(k, SETTINGS[k]))


class Frame(np.ndarray):
    """The stretched photo (uint8) carrying `valid`: the pixels the undistorted photo really covers (valid_from_mask)."""
    valid = None


def load_frame(path, cam):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16:
        raise ValueError(f"{path}: expected a 16-bit PNG")
    raw = raw.astype(np.float32)
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    K0 = np.array([[cam["cam_fx"], 0, cam["cam_cx"]], [0, cam["cam_fy"], cam["cam_cy"]], [0, 0, 1.0]])
    Kn = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
    dist = np.array([cam[k] for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
    und = cv2.undistort(raw, K0, dist, None, Kn)
    if SETTINGS["valid_from_mask"]:
        # audit 5 Dec: where the undistorted photo has data comes from undistorting a ones image, so a true zero count is still photo
        cover = cv2.undistort(np.ones_like(raw), K0, dist, None, Kn) > 0.5
        v = und[cover]
    else:
        cover = None
        v = und[und > 0]
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0.0, 1.0)
    img = np.clip((und - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    if cover is None:
        return img
    out = img.view(Frame)
    out.valid = cover.astype(np.uint8)
    return out


def _parts(cam, north_az):
    """A, Rz, Ry, Rx, B of the original H = Kt @ A @ Rz @ Ry @ Rx @ B @ inv(K) (kept in that order so float results match the old code)."""
    y, p, r = (math.radians(cam[k]) for k in ("yaw", "pitch", "roll"))
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1.0, 0], [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    B = np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    na = math.radians(north_az)
    A = np.array([[math.sin(na), math.cos(na), 0], [-math.cos(na), math.sin(na), 0], [0, 0, 1.0]])
    return A, Rz, Ry, Rx, B


def _chain(left, parts, right):
    """left @ parts[0] @ ... @ right, multiplied left to right exactly as the old one-line expression."""
    M = left
    for P in parts:
        M = M @ P
    return M @ right


def _rotation(cam, north_az):
    A, Rz, Ry, Rx, B = _parts(cam, north_az)
    return A @ Rz @ Ry @ Rx @ B


def exact_half(K, R, ft, w, h):
    """canvas_exact: the largest |x| or |y| (canvas px, nadir at 0) of the photo's 4 corners projected to the ground; None if a corner is at or
    above the horizon (then the old size is used)."""
    G = np.array([[ft, 0, 0], [0, ft, 0], [0, 0, 1.0]]) @ R @ np.linalg.inv(K)
    c = G @ np.array([[0, w, w, 0], [0, 0, h, h], [1.0, 1.0, 1.0, 1.0]])
    if (c[2] <= 1e-9).any():
        return None
    return float(np.abs(c[:2] / c[2]).max())


def canvas_n(K, R, ft, fx, w, h, cell, margin=1.1):
    """Canvas side in px (a multiple of cell). Old: photo diagonal x ground scale x margin. canvas_exact: twice the farthest projected corner,
    capped at EXACT_CAP x the old size."""
    old = int(math.ceil(math.sqrt(w ** 2 + h ** 2) * (ft / fx) * margin / cell)) * cell
    if not SETTINGS["canvas_exact"]:
        return old
    e = exact_half(K, R, ft, w, h)
    if e is None:
        return old
    return min(int(math.ceil(2 * e / cell)) * cell + cell, int(math.ceil(EXACT_CAP * old / cell)) * cell)


def rectify(img, cam, h, mpp, north_az, cell, margin=1.1):
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    K = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
    parts = _parts(cam, north_az)
    R = _rotation(cam, north_az)
    ft = h / mpp
    valid = getattr(img, "valid", None)
    src = np.asarray(img)
    N = canvas_n(K, R, ft, fx, src.shape[1], src.shape[0], cell, margin)
    Kt = np.array([[ft, 0, N / 2], [0, ft, N / 2], [0, 0, 1.0]])
    shrink = ft < fx
    if shrink and SETTINGS["canvas_antialias"]:
        # audit 5 Dec: warpPerspective has no area filter (INTER_AREA falls back to bilinear), so shrink with cv2.resize INTER_AREA to the
        # nadir ground scale first, then warp the smaller photo with bilinear
        k = ft / fx
        w2, h2 = max(1, int(round(src.shape[1] * k))), max(1, int(round(src.shape[0] * k)))
        sx, sy = w2 / src.shape[1], h2 / src.shape[0]
        S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1.0]])
        src = cv2.resize(src, (w2, h2), interpolation=cv2.INTER_AREA)
        if valid is not None:
            valid = cv2.resize(valid, (w2, h2), interpolation=cv2.INTER_NEAREST)
        H = _chain(Kt, parts, np.linalg.inv(S @ K))
        flags = cv2.INTER_LINEAR
    else:
        H = _chain(Kt, parts, np.linalg.inv(K))
        flags = cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
    canvas = cv2.warpPerspective(src, H, (N, N), flags=flags)
    cover = valid if valid is not None else np.ones(src.shape, np.uint8)
    mask = cv2.warpPerspective(cover, H, (N, N), flags=cv2.INTER_NEAREST)
    return canvas, mask


def reach(f, mpp, cell, scale):
    cam = f["cam"]
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    if SETTINGS["canvas_exact"] and all(k in cam for k in ("yaw", "pitch", "roll")):
        # half the canvas side in metres, from the same corner projection as rectify (north_az does not change the farthest-corner distance)
        K = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
        ft = f["h"] * scale / mpp
        N = canvas_n(K, _rotation(cam, 0.0), ft, fx, 2 * cam["cam_cx"], 2 * cam["cam_cy"], cell)
        return (N + cell) * mpp / 2
    diag = 2 * math.hypot(cam["cam_cx"], cam["cam_cy"])
    return (math.ceil(diag * (f["h"] * scale / mpp / fx) * 1.1 / cell) + 1) * cell * mpp / 2


def canvas_of(f, img, north_az, mpp, cell, dyaw=0.0, dscale=1.0):
    cam = dict(f["cam"])
    cam["yaw"] = cam["yaw"] + dyaw
    return rectify(img, cam, f["h"] * dscale, mpp, north_az, cell)
