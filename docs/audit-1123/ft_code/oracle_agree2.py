"""Offline: two matchers on the same crop (oracle logs). Answer = matcher A's best placement. Accept if A's inliers >= T_A (its own pooled T), OR if B's best placement
agrees with A's within D m and min-normalised support (A inl / T_A + B inl / T_B) >= t2, t2 set at 1 % of the beside-crop wrong placements (pooled), as T is.
  oracle_agree2.py A B [low factor A] [low factor B]"""
import math, sys
import numpy as np
import oracle_score as OS, oracle_band as OB
import csv, glob, json


def fr2(tag, st):
    if st not in OS.META:
        OS.META[st] = {r["filename"]: r for r in csv.DictReader(open(OS.B + "sets/%s/metadata.csv" % st))}
    out = {}
    for f in glob.glob(OS.B + "results/%s/%s_exact.jsonl" % (tag, st)):
        for x in map(json.loads, open(f)):
            r = OS.META[st][x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
            C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
            sg = math.hypot(8.0, 3.0 * alt / fx)
            if C:
                c = max(C, key=lambda c: c["inliers"]); out[x["filename"]] = (c["inliers"], c["lat"], c["lon"], la, lo, sg, alt)
            else:
                out[x["filename"]] = (0, None, None, la, lo, sg, alt)
    return out


def err(a):
    return float("inf") if a[1] is None else math.hypot((a[1] - a[3]) * 111320.0, (a[2] - a[4]) * 111320.0 * math.cos(math.radians(a[3])))


def dist(a, b):
    if a[1] is None or b[1] is None:
        return float("inf")
    return math.hypot((a[1] - b[1]) * 111320.0, (a[2] - b[2]) * 111320.0 * math.cos(math.radians(a[3])))


A, B = sys.argv[1], sys.argv[2]; fa = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; fb = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
rows = {}
for off in ("o0", "o700"):
    R = []
    for g, ss in OS.GROUPS.items():
        for st in ss:
            a = fr2("hif_or_%s_%s" % (A, off), st); b = fr2("hif_or_%s_%s" % (B, off), st)
            for k in a:
                if k in b:
                    R.append((g, a[k], b[k]))
    rows[off] = R


def T_of(vals):
    return np.sort(vals)[::-1][int(0.01 * len(vals))] + 1e-9


imp = rows["o700"]
TA = T_of(np.array([a[0] if err(a) > 2 * a[5] else 0 for g, a, b in imp], float)); TB = T_of(np.array([b[0] if err(b) > 2 * b[5] else 0 for g, a, b in imp], float))
def fA(a): return fa if a[6] < 200 else 1.0
def fB(b): return fb if b[6] < 200 else 1.0
for D in (None, 1.0, 2.0):   # agreement radius in sigma of the frame
    if D is None:
        acc = lambda g, a, b, t2: a[0] >= TA * fA(a)
        label = "A alone (pooled T %d)" % TA; t2 = 0
    else:
        s = np.array([(a[0] / (TA * fA(a)) + b[0] / (TB * fB(b))) if dist(a, b) <= D * a[5] and err(a) > 2 * a[5] else 0 for g, a, b in imp])
        t2 = T_of(s)
        acc = lambda g, a, b, t2, D=D: a[0] >= TA * fA(a) or (dist(a, b) <= D * a[5] and a[0] / (TA * fA(a)) + b[0] / (TB * fB(b)) >= t2)
        label = "A or agree<=%.0f sigma (t2 %.2f)" % (D, t2)
    line = "%-34s|" % label; tot = []
    for g in OS.GROUPS:
        S = [(a, b) for gg, a, b in rows["o0"] if gg == g]
        v = np.array([10 if (acc(g, a, b, t2) and err(a) <= a[5]) else 6 if (acc(g, a, b, t2) and err(a) <= 2 * a[5]) else 3 if (acc(g, a, b, t2) and err(a) <= 4 * a[5]) else
                      0 if (not acc(g, a, b, t2) or err(a) <= 8 * a[5]) else -20 for a, b in S])
        wr = sum(acc(g, a, b, t2) and err(a) > 2 * a[5] for a, b in S)
        I = [(a, b) for gg, a, b in imp if gg == g]; ip = np.mean([acc(g, a, b, t2) and err(a) > 2 * a[5] for a, b in I])
        line += " %s %.2f (%d wrong, imp %.3f) |" % (g, v.mean(), wr, ip); tot.append(v.mean())
    print(line + " mean %.2f" % np.mean(tot))
