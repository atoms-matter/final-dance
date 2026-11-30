"""Bounded plane rectification: `rectify`, `pixel_to_relative_ne`, `rectified_pixels_to_original` ported unchanged from Ideaforge overnight-2026-10-27/work/runtime/rectification.py
(only the import changed); `rectify_window` is new: the same warp for a fixed north-up ground window instead of the whole footprint's bounding box.

A plane at height `height_agl` below the camera, north-up output grid, pixel centres on the grid (OpenCV integer-centre convention). `camera_to_world` is the camera -> NED rotation
(OpenCV camera: x right, y down, z forward). Metadata keys: gsd_m, north_at_top_edge_m, east_at_left_edge_m (of the pixel-edge grid), shape, valid_fraction.
"""
import cv2
import numpy as np

from nadir.position import camera_to_ned



def _d(dist):
    """OpenCV 5 wants a float64 ndarray (or None) for distCoeffs, not the manifest list."""
    return None if dist is None else np.asarray(dist, np.float64)

def rectify(image, K, dist, yaw, pitch, roll, height_agl, gsd, max_side=1536, min_down=.05, camera_to_world=None):
    if image.ndim not in (2, 3):
        raise ValueError('Unsupported image shape')
    if not np.isfinite(height_agl) or height_agl <= 0 or not np.isfinite(gsd) or gsd <= 0:
        raise ValueError('Positive finite height/GSD needed')
    K = np.asarray(K, float)
    h, w = image.shape[:2]
    R = camera_to_ned(yaw, pitch, roll) if camera_to_world is None else np.asarray(camera_to_world, float)
    if R.shape != (3, 3) or not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
        raise ValueError('Invalid camera-to-world rotation')
    # Densely sample the boundary because lens distortion curves straight edges.
    x = np.linspace(0, w - 1, 33)
    y = np.linspace(0, h - 1, 33)
    boundary = np.r_[np.c_[x, np.zeros(33)], np.c_[x, np.full(33, h - 1)], np.c_[np.zeros(33), y], np.c_[np.full(33, w - 1), y]]
    und = cv2.undistortPoints(boundary.reshape(-1, 1, 2), K, _d(dist)).reshape(-1, 2)
    rays = np.c_[und, np.ones(len(und))] @ R.T
    if np.any(rays[:, 2] < min_down):
        raise ValueError('Footprint crosses horizon or is too oblique for plane warp')
    ground = height_agl * rays[:, :2] / rays[:, 2, None]
    nmin, emin = ground.min(0)
    nmax, emax = ground.max(0)
    actual_gsd = max(gsd, (emax - emin) / max(1, max_side - 1), (nmax - nmin) / max(1, max_side - 1))
    W = max(1, int(np.ceil((emax - emin) / actual_gsd)))
    H = max(1, int(np.ceil((nmax - nmin) / actual_gsd)))
    east = emin + (np.arange(W) + .5) * actual_gsd
    north = nmax - (np.arange(H) + .5) * actual_gsd
    ne = np.stack(np.broadcast_arrays(north[:, None], east[None, :], np.asarray(height_agl)), axis=-1)
    cam = ne @ R
    depth = cam[..., 2]
    normalized = cam / np.where(depth[..., None] > 0, depth[..., None], 1.)
    # projectPoints applies the exact supplied OpenCV distortion model.
    pts, _ = cv2.projectPoints(normalized.reshape(-1, 3), np.zeros(3), np.zeros(3), K, _d(dist))
    uv = pts.reshape(H, W, 2).astype(np.float32)
    valid = (depth > 0) & (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)
    warped = cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    metadata = {'gsd_m': float(actual_gsd), 'requested_gsd_m': float(gsd), 'north_at_top_edge_m': float(nmax), 'east_at_left_edge_m': float(emin),
                'camera_ground_vertical_pixel': [-emin / actual_gsd - .5, nmax / actual_gsd - .5],
                'shape': [H, W], 'valid_fraction': float(valid.mean()), 'height_assumption': 'local horizontal plane with supplied AGL; not automatically takeoff altitude'}
    return warped, valid, metadata


def rectify_window(image, K, dist, camera_to_world, height_agl, gsd, centre_ne, shape):
    """The north-up ground window of `shape` = (rows, cols) pixels at `gsd` m/px centred on `centre_ne` (north, east metres from the camera's vertical foot): (warped, valid, metadata).
    Same sampling as rectify (plane at height_agl, exact distortion model), so a pixel of the window is the same ground point either way. Rays at or above the horizon are invalid."""
    K = np.asarray(K, float)
    R = np.asarray(camera_to_world, float)
    h, w = image.shape[:2]
    H, W = shape
    cn, ce = centre_ne
    nmax, emin = cn + H * gsd / 2, ce - W * gsd / 2
    east = emin + (np.arange(W) + .5) * gsd
    north = nmax - (np.arange(H) + .5) * gsd
    ne = np.stack(np.broadcast_arrays(north[:, None], east[None, :], np.asarray(float(height_agl))), axis=-1)
    cam = ne @ R
    depth = cam[..., 2]
    normalized = cam / np.where(depth[..., None] > 0, depth[..., None], 1.)
    pts, _ = cv2.projectPoints(normalized.reshape(-1, 3), np.zeros(3), np.zeros(3), K, _d(dist))
    uv = pts.reshape(H, W, 2).astype(np.float32)
    valid = (depth > 0) & (uv[..., 0] >= 0) & (uv[..., 0] <= w - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= h - 1)
    warped = cv2.remap(image, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    meta = {'gsd_m': float(gsd), 'north_at_top_edge_m': float(nmax), 'east_at_left_edge_m': float(emin), 'shape': [H, W], 'valid_fraction': float(valid.mean())}
    return warped, valid, meta


def pixel_to_relative_ne(pixel, meta):
    x, y = pixel
    s = meta['gsd_m']
    return np.array([meta['north_at_top_edge_m'] - (y + .5) * s, meta['east_at_left_edge_m'] + (x + .5) * s])


def rectified_pixels_to_original(pixels, meta, K, dist, camera_to_world, height_agl):
    pixels = np.asarray(pixels, float)
    s = meta['gsd_m']
    north = meta['north_at_top_edge_m'] - (pixels[:, 1] + .5) * s
    east = meta['east_at_left_edge_m'] + (pixels[:, 0] + .5) * s
    ground = np.c_[north, east, np.full(len(pixels), height_agl)]
    cam = ground @ np.asarray(camera_to_world)
    out, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), np.asarray(K, float), _d(dist))
    return out.reshape(-1, 2)


def original_pixel_to_rectified(pixel, K, dist, camera_to_world, height_agl, meta):
    """The rectified-grid pixel (x, y) of the ground point seen at original `pixel`, and that point's (north, east) metres from the camera foot."""
    p = cv2.undistortPoints(np.array(pixel, float).reshape(1, 1, 2), np.asarray(K, float), _d(dist)).reshape(2)
    ray = np.asarray(camera_to_world, float) @ np.r_[p, 1.]
    n, e = height_agl * ray[:2] / ray[2]
    s = meta['gsd_m']
    return np.array([(e - meta['east_at_left_edge_m']) / s - .5, (meta['north_at_top_edge_m'] - n) / s - .5]), np.array([n, e])
