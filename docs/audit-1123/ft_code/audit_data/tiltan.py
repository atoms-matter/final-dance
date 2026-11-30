"""Analysis of tilt_all.json (tiltdiag.py). Per height band: error of each tilt variant against dtruth (robust SD per axis, constant removed), the
reference's own noise (dtruth absorbs the height-independent position error sg = 4.8 m -> about atan(sg / sqrt(2) / h) per axis), the match noise that
would explain the shipped error (ideal-match curve), what count / spread explain, and the fusion replay (score vs weight, CV, aligned camera)."""
import json, math, sys, collections
import cv2, numpy as np
R = json.load(open(sys.argv[1]))
SG = 4.8
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]
band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
VAR = ["grid", "refined", "shipped", "shipped+dem20", "shipped_ransac", "shipped_pp+5", "sub0.50", "sub0.25", "central",
       "ideal_0", "ideal_0.25", "ideal_0.5", "ideal_1", "ideal_2", "ideal_4"]
print("frames", len(R))
tab = {}
for b in ["%d-%d" % x for x in BANDS] + [">=350"]:
    S = [r for r in R if (b == ">=350" and r["h"] >= 350) or (b != ">=350" and band(r["h"]) == b)]
    if not S: continue
    ref = np.median([math.degrees(math.atan(SG / math.sqrt(2) / r["h"])) for r in S])
    print("\n== band %s: n %d | median h %.0f | reference (dtruth) noise per axis ~%.2f deg | shipped matches median %d, spread %.3f" % (
        b, len(S), np.median([r["h"] for r in S]), ref, np.median([r["n_ship"] for r in S]), np.median([r["spread"] for r in S])))
    for v in VAR:
        X = [r for r in S if v in r["est"]]
        if len(X) < 10: continue
        E = np.array([r["est"][v] for r in X]) - np.array([r["T"] for r in X])
        sx, sy = rsd(E[:, 0]), rsd(E[:, 1])
        img = math.sqrt(max((sx ** 2 + sy ** 2) / 2 - ref ** 2, 0))
        tab[(b, v)] = (sx, sy, img)
        print("   %-15s n %3d | error SD x %.2f y %.2f deg | minus reference noise ~%.2f deg | constant (%+.2f, %+.2f)" % (v, len(X), sx, sy, img, np.median(E[:, 0]), np.median(E[:, 1])))
    # implied match noise: interpolate the ideal curve at the shipped (reference-corrected) error
    cur = [(float(v.split("_")[1]), tab[(b, v)][2]) for v in VAR if v.startswith("ideal_") and (b, v) in tab]
    if (b, "shipped") in tab and cur:
        xs, ys = zip(*sorted(cur)); tgt = tab[(b, "shipped")][2]
        imp = float(np.interp(tgt, ys, xs)) if tgt <= max(ys) else float("inf")
        print("   => the shipped error equals ideal matches with ~%.2f px noise (map px at %s); ideal curve %s" % (imp, b, [(x, round(y, 2)) for x, y in zip(xs, ys)]))
# what explains the per-frame error of the shipped estimate (frames >= 350 m)
S = [r for r in R if r["h"] >= 350 and "shipped" in r["est"]]
E = np.array([np.hypot(*(np.array(r["est"]["shipped"]) - np.array(r["T"]) - 0)) for r in S])
c0 = np.median(np.array([r["est"]["shipped"] for r in S]) - np.array([r["T"] for r in S]), 0)
E = np.array([np.hypot(*(np.array(r["est"]["shipped"]) - np.array(r["T"]) - c0)) for r in S])
for nm, f in (("1/sqrt(n matches)", lambda r: 1 / math.sqrt(r["n_ship"])), ("1/spread", lambda r: 1 / max(r["spread"], 1e-3)), ("height", lambda r: r["h"]),
              ("ideal_1 error (geometry conditioning)", lambda r: np.hypot(*(np.array(r["est"].get("ideal_1", r["T"])) - np.array(r["T"]))))):
    x = np.array([f(r) for r in S]); rho = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(E)))[0, 1]
    print("Spearman(|shipped error|, %-38s) = %+.2f" % (nm, rho))


# fusion replay (answers recomputed from the dumped ground point, as pose_fuse.py)
def rotc(dx, dy):
    return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]


def err_m(r, dxy):
    Rr = np.array(r["R"]) @ rotc(*dxy); v = Rr[:, 2]; ne = r["h"] * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))


pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
F = [r for r in R if "shipped" in r["est"]]
I = {r["name"]: np.array(r["est"]["shipped"]) for r in F}
gate = lambda r: np.hypot(*I[r["name"]]) <= 3.0


def total(S, w, base=lambda r: np.zeros(2)):
    return sum(pts(err_m(r, base(r) + (w * (I[r["name"]] - base(r)) if gate(r) else 0)), r["s"]) for r in S)


W = [round(0.05 * i, 2) for i in range(0, 21)]
N = len(F)
print("\nfusion replay on %d frames (answers recomputed; gate |image tilt| <= 3 deg passes %d)" % (N, sum(gate(r) for r in F)))
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    print("   w %.2f: acc %.4f | by band %s" % (w, total(F, w) / (10.0 * N), {b: round(total([r for r in F if band(r["h"]) == b], w) / (10.0 * max(1, sum(band(r["h"]) == b for r in F))), 3) for b in ["%d-%d" % x for x in BANDS]}))
cv, ch = 0, []
for k in range(5):
    tr = [r for r in F if r["k"] != k]; te = [r for r in F if r["k"] == k]
    w = max(W, key=lambda w: (total(tr, w), -w)); ch.append(w); cv += total(te, w)
print("   weight chosen on 4 spatial folds, scored on the 5th: %s -> CV acc %.4f (shipped 0.25: %.4f)" % (ch, cv / (10.0 * N), total(F, 0.25) / (10.0 * N)))
# per band optimal weight (squared-error sense) on the tilt itself
for b in ["%d-%d" % x for x in BANDS]:
    S = [r for r in F if band(r["h"]) == b and gate(r)]
    if len(S) < 10: continue
    Iv = np.array([I[r["name"]] for r in S]); Tv = np.array([r["T"] for r in S])
    wls = [(float((Iv[:, a] * Tv[:, a]).sum() / (Iv[:, a] ** 2).sum())) for a in (0, 1)]
    Ic, Tc = Iv - Iv.mean(0), Tv - Tv.mean(0)
    wpf = [(float((Ic[:, a] * Tc[:, a]).sum() / (Ic[:, a] ** 2).sum())) for a in (0, 1)]
    print("   band %-10s least-squares weight on the tilt: with constants x %.2f y %.2f | per-frame part only (constants removed) x %.2f y %.2f | IMU tilt error SD (dtruth) x %.2f y %.2f" % (
        b, wls[0], wls[1], wpf[0], wpf[1], Tv[:, 0].std(), Tv[:, 1].std()))
# aligned camera: the mount constant (mean dtruth, fitted on the other folds) removed first, then fusion of the remainder
cv0 = cvw = 0
for k in range(5):
    tr = [r for r in F if r["k"] != k]; te = [r for r in F if r["k"] == k]
    c = np.mean([r["T"] for r in tr], 0)
    base = lambda r, c=c: c
    cv0 += total(te, 0.0, base)
    w = max(W, key=lambda w: (total(tr, w, base), -w)); cvw += total(te, w, base)
print("   aligned camera (mount constant removed, CV): no fusion %.4f | fusion with CV weight %.4f (%+.4f) | fusion w 0.25 %.4f" % (
    cv0 / (10.0 * N), cvw / (10.0 * N), (cvw - cv0) / (10.0 * N), sum(total([r for r in F if r["k"] == k], 0.25, lambda r, c=np.mean([x["T"] for x in F if x["k"] != k], 0): c) for k in range(5)) / (10.0 * N)))
