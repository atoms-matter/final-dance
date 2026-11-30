"""Does the roll-dependent heading gain survive once the mount angle is modelled? (audit 19 Nov, pose P3b; advisor check). Real dumps (482 answers, no mount correction in them).
Answer = matched ground point - offset turned by d + mount shift; d = declination + g*roll; mount (bs_cv.py convention): da = -h tan(a), dc = -h tan(c), az = yaw + dec + 180,
dE = da sin az + dc cos az, dN = da cos az - dc sin az. Fitted on 4 spatial folds by points (grid search), scored on the 5th. Models: dec; dec+mount; dec+g*roll; dec+mount+g*roll (joint)."""
import math, sys, json, numpy as np
sys.argv = [sys.argv[0]]
exec(open("scripts/attitude_structure.py").read().split('rot = lambda x: x["rot"]')[0])
N = len(X)
gl = np.array([x["glat"] for x in X]); gn = np.array([x["glon"] for x in X]); tl = np.array([x["tl"] for x in X]); tn = np.array([x["tn"] for x in X])
AX = np.array([x["ax"] for x in X]); h = np.array([x["h"] for x in X]); s = np.array([x["s"] for x in X]); dec = np.array([x["dec"] for x in X]); rol = np.array([x["rol"] for x in X])
yaw = np.array([x["yaw"] for x in X]); kf = np.array([x["k"] for x in X])
cl = np.cos(np.radians(gl))
def errs(g, a, c):
    d = np.radians(dec + g * rol); cs, sn = np.cos(d), np.sin(d)
    n2 = AX[:, 0] * cs - AX[:, 1] * sn; e2 = AX[:, 0] * sn + AX[:, 1] * cs
    az = np.radians(yaw + dec + 180.0); da = -h * math.tan(math.radians(a)); dc = -h * math.tan(math.radians(c))
    dE = da * np.sin(az) + dc * np.cos(az); dN = da * np.cos(az) - dc * np.sin(az)
    lat = gl + (-n2 + dN) / 111320.0; lon = gn + (-e2 + dE) / (111320.0 * cl)
    return np.hypot((lat - tl) * 111320.0, (lon - tn) * 111320.0 * np.cos(np.radians(tl)))
def P(e):
    return np.where(e <= s, 10, np.where(e <= 2 * s, 6, np.where(e <= 4 * s, 3, np.where(e <= 8 * s, 0, -20))))
AC = [(a / 100, c / 100) for a in range(-120, 41, 5) for c in range(-120, 41, 5)]
GS = [round(0.03 * i, 2) for i in range(0, 15)]
cache = {}
def pts_of(g, a, c):
    k = (g, a, c)
    if k not in cache: cache[k] = P(errs(g, a, c))
    return cache[k]
def cv(model):
    tot = 0; fits = []
    for k in range(5):
        tr = kf != k; te = kf == k
        gg = GS if "g" in model else [0.0]; acs = AC if "m" in model else [(0.0, 0.0)]
        best = max(((g, a, c) for g in gg for a, c in acs), key=lambda p: (pts_of(*p)[tr].sum(), -abs(p[0]) - abs(p[1]) - abs(p[2])))
        fits.append(best); tot += pts_of(*best)[te].sum()
    return round(tot / (10.0 * N), 4), fits
print("dec only:", round(pts_of(0.0, 0.0, 0.0).sum() / (10.0 * N), 4))
for model in ("g", "m", "mg"):
    r, f = cv(model); print(f"CV dec+{ {'g':'roll gain','m':'mount','mg':'mount+roll gain (joint)'}[model] }: {r}  fits (g, a, c) per fold {f}")
# perpendicular estimator after removing the all-data mount fit, roll bins
a0, c0 = max(AC, key=lambda p: pts_of(0.0, *p).sum())
az = np.radians(yaw + dec + 180.0); da = -h * math.tan(math.radians(a0)); dc = -h * math.tan(math.radians(c0))
dE = da * np.sin(az) + dc * np.cos(az); dN = da * np.cos(az) - dc * np.sin(az)
lat = gl + (-AX[:, 0] + dN) / 111320.0; lon = gn + (-AX[:, 1] + dE) / (111320.0 * cl)   # no heading turn; mount removed
ev = np.c_[(lat - tl) * 111320.0, (lon - tn) * 111320.0 * np.cos(np.radians(tl))]
perp = np.c_[-AX[:, 1], AX[:, 0]]; off = np.hypot(AX[:, 0], AX[:, 1])
dtrue = np.degrees((ev * perp).sum(1) / np.maximum(off ** 2, 1e-6)) - dec
L = off >= 40
print(f"mount fit (all data) a={a0} c={c0}; after removing it, truth turn minus declination by roll (offset >= 40 m):")
for lo, hi in ((-40, -8), (-8, -3), (-3, 3), (3, 8), (8, 40)):
    k = L & (rol >= lo) & (rol < hi)
    if k.sum() > 3: print(f"   roll {lo:+d}..{hi:+d}: n={k.sum()} median {np.median(dtrue[k]):+.2f}")
k = L & (np.abs(dtrue - np.median(dtrue[L])) < 4 * 1.4826 * np.median(np.abs(dtrue[L] - np.median(dtrue[L]))))
print("   robust slope vs roll:", np.round(np.polyfit(rol[k], dtrue[k], 1), 3))
