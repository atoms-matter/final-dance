import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

EDM_W, EDM_H = 640, 480
NO_MATCH = dict(H=None, inliers=0, inlier_ratio=0.0, mconf_mean=0.0, mconf_median=0.0)


def paste(img, h, w, x, y, fill):
    c = np.full((h, w), fill, np.uint8)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + img.shape[1], w), min(y + img.shape[0], h)
    if x1 > x0 and y1 > y0:
        c[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]
    return c


def starts(n, win):
    if n <= win:
        return [0]
    return np.linspace(0, n - win, int(np.ceil(n / win))).astype(int)


def views(q, t):
    (qh, qw), (th, tw) = q.shape, t.shape
    qmed, tmed = int(np.median(q)), int(np.median(t))
    qx, qy = (EDM_W - qw) // 2, (EDM_H - qh) // 2
    qc = paste(q, EDM_H, EDM_W, qx, qy, qmed)
    for y0 in starts(th, EDM_H):
        for x0 in starts(tw, EDM_W):
            yield qc, paste(t[y0:y0 + EDM_H, x0:x0 + EDM_W], EDM_H, EDM_W, 0, 0, tmed), 1, np.array([-qx, -qy]), 1, np.array([x0, y0])


def fit(mk0, mk1, conf, qshape, tshape):
    (qh, qw), (th, tw) = qshape, tshape
    inside = (
        (mk0[:, 0] >= 0) & (mk0[:, 0] < qw) & (mk0[:, 1] >= 0) & (mk0[:, 1] < qh)
        & (mk1[:, 0] >= 0) & (mk1[:, 0] < tw) & (mk1[:, 1] >= 0) & (mk1[:, 1] < th)
    )
    mk0, mk1, conf = mk0[inside] / 1.0, mk1[inside], conf[inside]
    if len(mk0) < 4:
        return dict(NO_MATCH)
    thr = float(os.environ.get("NADIR_RANSAC_PX", 3.0))
    cv2.setRNGSeed(int(abs(float(mk0.sum()) * 1000.0 + float(mk1.sum()) * 7.0 + len(mk0))) % 2147483647)
    H, mask = cv2.findHomography(mk0.reshape(-1, 1, 2), mk1.reshape(-1, 1, 2), method=cv2.RANSAC, ransacReprojThreshold=thr)
    if H is None or mask is None:
        return dict(NO_MATCH)
    p = np.c_[mk0, np.ones(len(mk0))] @ np.asarray(H, np.float64).T
    inl = (((p[:, :2] / p[:, 2:3]) - mk1) ** 2).sum(1) <= thr * thr
    if inl.sum() < 4:
        return dict(NO_MATCH, inliers=int(inl.sum()), inlier_ratio=float(inl.mean()))
    return dict(H=H.tolist(), inliers=int(inl.sum()), inlier_ratio=float(inl.mean()),
                mconf_mean=float(conf[inl].mean()), mconf_median=float(np.median(conf[inl])),
                inlier_pts=np.round(np.hstack([mk0[inl], mk1[inl]]), 1).tolist())
