"""Risk check of a higher fusion weight on an ALIGNED camera (dev2 dumps): the mount constant (mean dtruth of the other folds) is applied first, as if the camera
had no mount offset; then the image tilt (minus the same constant) is fused with weight w. Compares w = 0.25 / 0.5 per band."""
import json, math, sys, numpy as np, cv2
import collections
def rotc(dx, dy):
    return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err_m(r, dxy):
    Rr = np.array(r["R"]) @ rotc(*dxy); v = Rr[:, 2]; ne = r["h"] * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
R = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tilt_all.json"))
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
F = [r for r in R if "shipped" in r["est"]]; I = {r["name"]: np.array(r["est"]["shipped"]) for r in F}; N = len(F)
gate = lambda r: np.hypot(*I[r["name"]]) <= 3.0
for w in (0.0, 0.25, 0.5, 0.75):
    tot = collections.Counter(); nb = collections.Counter()
    for k in range(5):
        c = np.mean([x["T"] for x in F if x["k"] != k], 0)
        for r in F:
            if r["k"] != k: continue
            d = c + (w * (I[r["name"]] - c) if gate(r) else 0)
            p = pts(err_m(r, d), r["s"]); tot[band(r["h"])] += p; tot["ALL"] += p; nb[band(r["h"])] += 1; nb["ALL"] += 1
    print("aligned camera, w %.2f: %s" % (w, {b: round(tot[b] / (10.0 * nb[b]), 4) for b in nb}))
