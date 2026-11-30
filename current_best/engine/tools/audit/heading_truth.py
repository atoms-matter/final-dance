"""Truth-implied heading correction per frame (audit 19 Nov, pose P4b): the turn d of the camera-foot offset that brings the answer closest to the truth, for frames whose offset is
long enough to measure it (|offset| >= 40 m; noise ~ 5 m / |offset|). Compared with the image's H rotation and regressed on roll / tan(roll) on spatial folds; replayed scores."""
import json, math, sys, numpy as np
sys.argv = [sys.argv[0]]
exec(open("scripts/attitude_structure.py").read().split('rot = lambda x: x["rot"]')[0])
def err_turn(x, d):
    c, s_ = math.cos(math.radians(d)), math.sin(math.radians(d)); n, e = x["ax"]; n2, e2 = n * c - e * s_, n * s_ + e * c
    lat = x["glat"] - n2 / 111320.0; lon = x["glon"] - e2 / (111320.0 * math.cos(math.radians(x["glat"])))
    return math.hypot((lat - x["tl"]) * 111320.0, (lon - x["tn"]) * 111320.0 * math.cos(math.radians(x["tl"])))
for x in X:  # small-angle: the error component perpendicular to the offset over the offset length; sign calibrated numerically with err_turn
    x["off"] = float(np.hypot(*x["ax"]))
    e0 = err_turn(x, 0.0); ep = err_turn(x, 0.5); em = err_turn(x, -0.5)
    # error vector: answer - truth in (n, e) metres
    lat = x["glat"] - x["ax"][0] / 111320.0; lon = x["glon"] - x["ax"][1] / (111320.0 * math.cos(math.radians(x["glat"])))
    ev = np.array([(lat - x["tl"]) * 111320.0, (lon - x["tn"]) * 111320.0 * math.cos(math.radians(x["tl"]))])
    # turning the offset by +d (deg) moves the answer by -d_rad * perp(ax), perp(n, e) = (-e, n)
    perp = np.array([-x["ax"][1], x["ax"][0]])
    x["dtrue"] = float(np.degrees((ev @ perp) / max(x["off"] ** 2, 1e-6)))
L = [x for x in X if x["off"] >= 40]
print(f"frames with offset >= 40 m: {len(L)}")
a = np.array([x["dtrue"] for x in L]); r_ = np.array([x["rot"] for x in L]); ro = np.array([x["rol"] for x in L]); dec = np.array([x["dec"] for x in L])
print(f"truth-implied heading turn: median {np.median(a):+.2f} deg (declination {np.median(dec):+.2f}); corr with image rotation {np.corrcoef(a, r_)[0,1]:+.2f}; with roll {np.corrcoef(a, ro)[0,1]:+.2f}")
k = np.abs(a - np.median(a)) < 4 * 1.4826 * np.median(np.abs(a - np.median(a)))
c1 = np.polyfit(ro[k], a[k], 1); c2 = np.polyfit(r_[k], a[k], 1)
print(f"robust fits: truth turn = {c1[0]:+.3f} x roll {c1[1]:+.2f};  truth turn = {c2[0]:+.3f} x image rotation {c2[1]:+.2f}")
for lo, hi in ((-40, -8), (-8, -3), (-3, 3), (3, 8), (8, 40)):
    s = (ro >= lo) & (ro < hi)
    if s.sum() > 3: print(f"   roll {lo:+d}..{hi:+d}: n={s.sum()}, truth turn median {np.median(a[s]):+.2f}, image rotation median {np.median(r_[s]):+.2f}")
# CV replay of heading models (fit the TRUTH turn on 4 folds of long-offset frames; apply to every frame of the 5th)
def cvscore(names):
    tot = 0; coefs = []
    for kf in range(5):
        tr = [x for x in L if x["k"] != kf]; A = np.array([feats(x, names) for x in tr]); y = np.array([x["dtrue"] for x in tr]); m = np.ones(len(tr), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[m], y[m], rcond=None); res = y - A @ c; sd = 1.4826 * np.median(np.abs(res[m])); m = np.abs(res) < 3 * sd
        coefs.append(c)
        for x in [x for x in X if x["k"] == kf]:
            tot += pts(err_turn(x, float(feats(x, names) @ c)), x["s"])
    return tot / (10.0 * len(X)), np.round(np.mean(coefs, 0), 3).tolist(), np.round(np.std(coefs, 0), 3).tolist()
print(f"replay, no turn {sum(pts(err_turn(x, 0), x['s']) for x in X) / (10.0 * len(X)):.4f}; WMM declination only {sum(pts(err_turn(x, x['dec']), x['s']) for x in X) / (10.0 * len(X)):.4f}")
for names in (["const"], ["const", "roll"], ["const", "tanroll"], ["dec", "roll"], ["const", "roll", "pitch"], ["const", "roll", "sin1", "cos1"]):
    print(f"   CV turn ~ {'+'.join(names):22s}: {cvscore(names)}")
# image rotation as the per-frame heading measurement (needs only a constant / slope fitted on dev), alone and with roll
def feats2(x, names):
    f = dict(const=1.0, rot=x["rot"], roll=x["rol"], dec=x["dec"], tanroll=math.tan(math.radians(x["rol"])))
    return np.array([f[n] for n in names])
def cvscore2(names, fixed=None):
    tot = 0; coefs = []
    for kf in range(5):
        tr = [x for x in L if x["k"] != kf]; A = np.array([feats2(x, names) for x in tr]); y = np.array([x["dtrue"] for x in tr]); m = np.ones(len(tr), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[m], y[m], rcond=None); res = y - A @ c; sd = 1.4826 * np.median(np.abs(res[m])); m = np.abs(res) < 3 * sd
        coefs.append(c)
        for x in [x for x in X if x["k"] == kf]:
            tot += pts(err_turn(x, float(feats2(x, names) @ c)), x["s"])
    return round(tot / (10.0 * len(X)), 4), np.round(np.mean(coefs, 0), 3).tolist(), np.round(np.std(coefs, 0), 3).tolist()
for names in (["const", "rot"], ["dec", "rot"], ["const", "rot", "roll"]):
    print(f"   CV turn ~ {'+'.join(names):22s}: {cvscore2(names)}")
for c0 in (0.0, 1.44, 2.0, 3.0, 4.0):
    print(f"   fixed turn = {c0} - rot: {sum(pts(err_turn(x, c0 - x['rot']), x['s']) for x in X) / (10.0 * len(X)):.4f}")
# by altitude band, the roll model (dec + roll) vs declination only
for lo, hi in ((0, 350), (350, 1000), (1000, 2100)):
    S = [x for x in X if lo <= x["h"] < hi]
    a0 = sum(pts(err_turn(x, x["dec"]), x["s"]) for x in S) / (10.0 * len(S)); a1 = sum(pts(err_turn(x, 1.52 * x["dec"] + 0.296 * x["rol"]), x["s"]) for x in S) / (10.0 * len(S))
    print(f"   h {lo}-{hi} n={len(S)}: declination only {a0:.4f} -> dec + 0.296 roll {a1:.4f}")
# fold-specific gains for a live test: turn = declination + g * roll (no constant) and declination + c0 + g * roll
def cv_fixed_dec(with_const):
    tot = 0; out = []
    for kf in range(5):
        tr = [x for x in L if x["k"] != kf]; A = np.array([[1.0, x["rol"]] if with_const else [x["rol"]] for x in tr]); y = np.array([x["dtrue"] - x["dec"] for x in tr]); m = np.ones(len(tr), bool)
        for _ in range(4):
            c, *_ = np.linalg.lstsq(A[m], y[m], rcond=None); res = y - A @ c; sd = 1.4826 * np.median(np.abs(res[m])); m = np.abs(res) < 3 * sd
        out.append(c.tolist())
        for x in [x for x in X if x["k"] == kf]:
            tot += pts(err_turn(x, x["dec"] + (c[0] + c[1] * x["rol"] if with_const else c[0] * x["rol"])), x["s"])
    return round(tot / (10.0 * len(X)), 4), out
print("CV declination + g*roll:", cv_fixed_dec(False))
print("CV declination + c0 + g*roll:", cv_fixed_dec(True))
