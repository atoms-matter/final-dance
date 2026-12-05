import math

import cv2
import numpy as np


def load_frame(path, cam):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16:
        raise ValueError(f"{path}: expected a 16-bit PNG")
    raw = raw.astype(np.float32)
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    K0 = np.array([[cam["cam_fx"], 0, cam["cam_cx"]], [0, cam["cam_fy"], cam["cam_cy"]], [0, 0, 1.0]])
    Kn = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
    und = cv2.undistort(raw, K0, np.array([cam[k] for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")]), None, Kn)
    v = und[und > 0]
    lo, hi = np.percentile(v, (1, 99)) if v.size else (0.0, 1.0)
    return np.clip((und - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def rectify(img, cam, h, mpp, north_az, cell, margin=1.1):
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    K = np.array([[fx, 0, cam["cam_cx"]], [0, fx, cam["cam_cy"]], [0, 0, 1.0]])
    y, p, r = (math.radians(cam[k]) for k in ("yaw", "pitch", "roll"))
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1.0, 0], [-math.sin(p), 0, math.cos(p)]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    B = np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    na = math.radians(north_az)
    A = np.array([[math.sin(na), math.cos(na), 0], [-math.cos(na), math.sin(na), 0], [0, 0, 1.0]])
    side = img.shape[1] ** 2 + img.shape[0] ** 2
    ft = h / mpp
    N = int(math.ceil(math.sqrt(side) * (ft / fx) * margin / cell)) * cell
    Kt = np.array([[ft, 0, N / 2], [0, ft, N / 2], [0, 0, 1.0]])
    H = Kt @ A @ Rz @ Ry @ Rx @ B @ np.linalg.inv(K)
    canvas = cv2.warpPerspective(img, H, (N, N), flags=cv2.INTER_AREA if ft < fx else cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones(img.shape, np.uint8), H, (N, N), flags=cv2.INTER_NEAREST)
    return canvas, mask


def reach(f, mpp, cell, scale):
    cam = f["cam"]
    fx = (cam["cam_fx"] + cam["cam_fy"]) / 2
    diag = 2 * math.hypot(cam["cam_cx"], cam["cam_cy"])
    return (math.ceil(diag * (f["h"] * scale / mpp / fx) * 1.1 / cell) + 1) * cell * mpp / 2


def canvas_of(f, img, north_az, mpp, cell, dyaw=0.0, dscale=1.0):
    cam = dict(f["cam"])
    cam["yaw"] = cam["yaw"] + dyaw
    return rectify(img, cam, f["h"] * dscale, mpp, north_az, cell)
