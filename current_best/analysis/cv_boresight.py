"""Boresight test on the new dev set (18 Nov). Replays ir_engine.Engine.boresight EXACTLY on the logged ray answers:
answer moves by da = -h tan(along), dc = -h tan(cross) with az = yaw + 180 (ps convention): dE = da sin az + dc cos az, dN = da cos az - dc sin az.
Fit (along, cross) by least squares on the training folds, score held-out frames with the organisers' points. 5-fold CV, spatial blocks (1 km cells).
Decision rule (fixed before running): adopt if the held-out gain is > 0 in EVERY fold and no frame becomes wrong (-20)."""
import csv, hashlib, json, math, sys
import numpy as np
from scipy.optimize import least_squares
D = "/home/obliviontrek/Desktop/newdev_2026-11-18/"
M = {r["filename"]: r for r in csv.DictReader(open(D + "meta/metadata.csv"))}
R = [json.loads(l) for l in open(D + "results/best_newdev/newdev_exact.jsonl")]
BANDS = [(1, 10), (2, 6), (4, 3), (8, 0)]
pts = lambda e, s: next((p for k, p in BANDS if e <= k * s), -20)
def hav(a1, o1, a2, o2):
    p1, p2 = math.radians(a1), math.radians(a2); dp, do = p2 - p1, math.radians(o2 - o1)
    return 2 * 6371000.0 * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(do / 2) ** 2))
def off(lat, lon, de, dn):     # small offsets, metres -> degrees (as offset_latlon)
    return lat + dn / 111320.0, lon + de / (111320.0 * math.cos(math.radians(lat)))
F = []
for r in R:
    m = M[r["filename"]]; x = dict(f=r["filename"], alt=float(m["alt"]), yaw=float(m["yaw"]), tl=float(m["lat_gtruth"]), tn=float(m["lon_gtruth"]),
                                     sig=math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"])), p0=r["points"], fine=False)
    if r["status"] == "match" and "fine" in r["debug"]:
        ray = r["debug"]["fine"]["answer"]["ray"]; x.update(lat=ray["lat"], lon=ray["lon"], fine=True)
        x["e0"] = hav(x["lat"], x["lon"], x["tl"], x["tn"]); assert abs(x["e0"] - r["err_m"]) < 0.05, (x["f"], x["e0"], r["err_m"])
    x["cell"] = (int(x["tl"] * 111.32), int(x["tn"] * 111.32 * math.cos(math.radians(27.1))))
    x["fold"] = int(hashlib.sha256(repr(x["cell"]).encode()).hexdigest(), 16) % 5
    F.append(x)
def apply(x, b):
    az = math.radians((x["yaw"] + 180.0) % 360.0); h = x["alt"]
    da, dc = -h * math.tan(math.radians(b[0])), -h * math.tan(math.radians(b[1]))
    return off(x["lat"], x["lon"], da * math.sin(az) + dc * math.cos(az), da * math.cos(az) - dc * math.sin(az))
def resid(b, xs):
    out = []
    for x in xs:
        la, lo = apply(x, b); out += [(la - x["tl"]) * 111320.0, (lo - x["tn"]) * 111320.0 * math.cos(math.radians(x["tl"]))]
    return np.array(out)
def fit(xs):
    return least_squares(resid, [0.0, 0.0], args=(xs,), loss="soft_l1", f_scale=20.0).x      # robust: a few large errors must not drive it
fine = [x for x in F if x["fine"]]
print("frames %d, fine answers %d, spatial cells %d" % (len(F), len(fine), len({x["cell"] for x in F})))
print("fold sizes:", [sum(x["fold"] == k for x in F) for k in range(5)])
b_all = fit(fine); print("fit on all fine answers: along %.3f deg, cross %.3f deg" % tuple(b_all))
gain_tot, new_wrong, per_fold, P1 = 0, 0, [], {}
for k in range(5):
    b = fit([x for x in fine if x["fold"] != k]); te = [x for x in F if x["fold"] == k]
    g = 0
    for x in te:
        p1 = pts(hav(*apply(x, b), x["tl"], x["tn"]), x["sig"]) if x["fine"] else x["p0"]
        P1[x["f"]] = p1; g += p1 - x["p0"]; new_wrong += (p1 == -20 and x["p0"] != -20)
    per_fold.append((k, len(te), round(b[0], 3), round(b[1], 3), g)); gain_tot += g
for row in per_fold:
    print("fold %d: %3d frames, fit along %+.3f cross %+.3f deg, held-out points %+d" % row)
acc0 = sum(x["p0"] for x in F) / 10 / len(F); acc1 = sum(P1.values()) / 10 / len(F)
print("held-out accuracy %.4f -> %.4f (%+.4f), new wrong answers %d" % (acc0, acc1, acc1 - acc0, new_wrong))
ok = all(r[4] > 0 for r in per_fold) and new_wrong == 0
print("DECISION RULE:", "PASS (adopt, then confirm with a real run)" if ok else "FAIL")
for lo, hi in [(0, 200), (200, 400), (400, 700), (700, 1000), (1000, 1500), (1500, 2100)]:
    g = [x for x in F if lo <= x["alt"] < hi]
    print("  %4d-%-4d n %3d: %.4f -> %.4f" % (lo, hi, len(g), sum(x["p0"] for x in g) / 10 / len(g), sum(P1[x["f"]] for x in g) / 10 / len(g)))
json.dump(dict(boresight_deg=[round(float(b_all[0]), 3), round(float(b_all[1]), 3)], cv=per_fold, acc0=acc0, acc_cv=acc1), open(D + "boresight/cv_result.json", "w"), indent=1)
