"""Sensor-character statistics of thermal frames: dtype/bit use, column / row fixed-pattern noise, vignetting, fine-noise share, dynamic range.
  imstats.py LABEL file1 file2 ... (prints medians over files)"""
import sys, numpy as np, cv2
lab, fs = sys.argv[1], sys.argv[2:]
R = []
dt = set()
for f in fs:
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if im is None: continue
    if im.ndim == 3: im = im[..., 0]
    dt.add(str(im.dtype)); x = im.astype(np.float64); s = x.std() + 1e-9
    col = x.mean(0); row = x.mean(1)
    hp = lambda v: v - cv2.GaussianBlur(v.reshape(1, -1), (31, 1), 0).ravel()   # high-pass along the profile
    fpn_c = hp(col).std() / s; fpn_r = hp(row).std() / s
    h, w = x.shape; c = x[h//4:3*h//4, w//4:3*w//4].mean(); k = np.concatenate([x[:h//8, :w//8].ravel(), x[:h//8, -w//8:].ravel(), x[-h//8:, :w//8].ravel(), x[-h//8:, -w//8:].ravel()]).mean()
    lap = cv2.Laplacian(x, cv2.CV_64F).std() / s
    lo, hi = np.percentile(x, [1, 99]); uniq = len(np.unique(im))
    R.append((fpn_c, fpn_r, (k - c) / s, lap, (hi - lo) / s, uniq))
A = np.array(R)
print(lab, "n", len(A), "dtype", dt, "| median: column FPN %.3f row FPN %.3f corner-centre %+.3f lap/std %.3f p1-p99/std %.2f unique levels %d" % tuple(list(np.median(A, 0)[:5]) + [int(np.median(A[:, 5]))]))
