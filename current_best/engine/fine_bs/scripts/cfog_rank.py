import cv2
import numpy as np


def cfog(gray, bins, sigma):
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    th = np.pi * np.arange(bins) / bins
    f = np.empty((bins,) + g.shape, np.float32)
    for c, t in enumerate(th):
        f[c] = cv2.GaussianBlur(np.abs(gx * np.cos(t) + gy * np.sin(t)), (0, 0), sigma)
    del gx, gy
    prev, first = f[-1].copy(), f[0].copy()
    for c in range(bins):
        cur = f[c].copy()
        f[c] = (prev + cur + (f[c + 1] if c + 1 < bins else first)) / 3
        prev = cur
    n = np.zeros(g.shape, np.float32)
    for c in range(bins):
        n += f[c] ** 2
    n = np.sqrt(n) + 1e-6
    for c in range(bins):
        f[c] /= n
    return f
