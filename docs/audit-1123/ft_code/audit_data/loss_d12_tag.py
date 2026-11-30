"""Part 2a (23 Nov): loss breakdown of the current best (gate20) on d1 and dev2, per height band, and frame-by-frame comparison with the matcher arms
already run on the same engine (cstk, cstk_b100, soup, soup_b124, swres1, attn). Read-only on audit_1121/runs.
Loss per frame = 10 - points. Classes:
  pos   answered, points 6 or 3 (1-4 sigma): the place was found, the position is off  -> pose / height / map-shift / homography precision
  far   answered, points 0 (4-8 sigma)
  wrong answered, -20 (> 8 sigma): loss 30
  none  no answer (fallback guess, 0 points): the place was not accepted -> finding (coarse + fine + bars)
For 'none' frames: is the truth within 2 sigma of any coarse top-30 candidate (q1)? (coarse found it, the fine stage / bars did not accept).
For answered frames: err / sigma, the camera tilt the engine used, and the mean answer-minus-truth vector (a systematic map shift shows as a common vector)."""
import csv, json, math, os, glob, collections, sys
import numpy as np
from pyproj import Transformer

A = "/scratch/yashm.iitp/audit_1121/"
META = {"d1": "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv", "dev2": A + "dev2/sets/metadata.csv"}
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]


def band(h):
    for a, b in BANDS:
        if a <= h < b:
            return "%d-%d" % (a, b)
    return "?"


def load(run):
    p = A + "runs/%s/rows.jsonl" % run
    R = {}
    files = [p] if os.path.exists(p) else sorted(glob.glob(A + "runs/%s_r*/rows.jsonl" % run) + glob.glob(A + "runs/%s_h*/rows.jsonl" % run))
    for f in files:
        for l in open(f):
            try:
                x = json.loads(l)
            except Exception:
                continue
            R[x["filename"]] = x
    return R


def sig(m):
    return math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))


def pts(x, m):
    if x.get("status") != "match" or x.get("err_m") is None:
        return 0
    e, s = float(x["err_m"]), sig(m)
    return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20


def cls(x, m):
    p = pts(x, m)
    if x.get("status") != "match":
        return "none"
    return {10: "ok", 6: "pos", 3: "pos", 0: "far", -20: "wrong"}[p]


for setname in ("dev2", "d1"):
    M = {r["filename"]: r for r in csv.DictReader(open(META[setname]))}
    base = load(setname + "_" + __import__("os").environ.get("TAG", "gate20"))
    print("\n#################### %s: current best (gate20), %d rows" % (setname, len(base)))
    zone = 42 if setname == "dev2" else 43
    tr = Transformer.from_crs("EPSG:4326", "EPSG:326%02d" % zone, always_xy=True)
    print("%-10s %4s %7s | %5s %5s %5s %5s %5s | loss: %6s %6s %6s %6s | err/sig med | tilt med | none: truth in coarse top-30 (2 sig)" % ("band", "n", "acc", "ok", "pos", "far", "wrong", "none", "pos", "far", "wrong", "none"))
    for b in ["%d-%d" % x for x in BANDS] + ["ALL"]:
        F = [f for f in base if f in M and (b == "ALL" or band(float(M[f]["alt"])) == b)]
        if not F:
            continue
        c = collections.Counter(cls(base[f], M[f]) for f in F)
        loss = collections.Counter()
        for f in F:
            k = cls(base[f], M[f]); loss[k] += 10 - pts(base[f], M[f])
        n = len(F); acc = sum(pts(base[f], M[f]) for f in F) / (10.0 * n)
        es = [float(base[f]["err_m"]) / sig(M[f]) for f in F if base[f].get("status") == "match" and base[f].get("err_m") is not None]
        tl = [base[f]["debug"]["fine"]["answer"].get("tilt_deg") for f in F if base[f].get("status") == "match" and isinstance(base[f].get("debug", {}).get("fine", {}).get("answer"), dict)]
        tl = [t for t in tl if t is not None]
        inc = 0; nn = 0
        for f in F:
            if cls(base[f], M[f]) != "none":
                continue
            nn += 1
            q1 = (base[f].get("debug", {}).get("coarse") or {}).get("q1") or []
            tx, ty = tr.transform(float(M[f]["lon_gtruth"]), float(M[f]["lat_gtruth"]))
            if any(math.hypot(q[0] - tx, q[1] - ty) <= max(2 * sig(M[f]), 160) for q in q1):
                inc += 1
        print("%-10s %4d %7.4f | %5d %5d %5d %5d %5d | %6.4f %6.4f %6.4f %6.4f | %10.2f | %8.1f | %d of %d" % (
            b, n, acc, c["ok"], c["pos"], c["far"], c["wrong"], c["none"], loss["pos"] / (10.0 * n), loss["far"] / (10.0 * n), loss["wrong"] / (10.0 * n), loss["none"] / (10.0 * n),
            np.median(es) if es else float("nan"), np.median(tl) if tl else float("nan"), inc, nn))
    # systematic offset of answers (answer ray position minus truth), per band
    print("mean answer - truth vector (m), answered frames with an answer position:")
    for b in ["%d-%d" % x for x in BANDS]:
        V = []
        for f, x in base.items():
            if f not in M or band(float(M[f]["alt"])) != b or x.get("status") != "match":
                continue
            a = (x.get("debug", {}).get("fine") or {}).get("answer") or {}
            ray = a.get("ray") if isinstance(a, dict) else None
            if not ray:
                continue
            ax, ay = tr.transform(ray["lon"], ray["lat"]); tx, ty = tr.transform(float(M[f]["lon_gtruth"]), float(M[f]["lat_gtruth"]))
            V.append((ax - tx, ay - ty))
        if V:
            V = np.array(V); print("   %-10s n %3d  mean dE %+6.1f dN %+6.1f | median |err| %5.1f m | sd dE %5.1f dN %5.1f" % (b, len(V), V[:, 0].mean(), V[:, 1].mean(), np.median(np.hypot(V[:, 0], V[:, 1])), V[:, 0].std(), V[:, 1].std()))
    # arms vs base, frame by frame
    for arm in ("g20_cstk", "g20_cstk_b100", "g20_soup", "g20_soup_b124", "g20_swres1", "g20_attn"):
        R = load(setname + "_" + arm)
        com = [f for f in base if f in R and f in M]
        if len(com) < 400:
            print("arm %-16s only %d common frames, skipped" % (arm, len(com))); continue
        d = sum(pts(R[f], M[f]) - pts(base[f], M[f]) for f in com) / (10.0 * len(com))
        tr_ = collections.Counter((cls(base[f], M[f]), cls(R[f], M[f])) for f in com if cls(base[f], M[f]) != cls(R[f], M[f]) or pts(base[f], M[f]) != pts(R[f], M[f]))
        byb = {}
        for b in ["%d-%d" % x for x in BANDS]:
            cb = [f for f in com if band(float(M[f]["alt"])) == b]
            if cb:
                byb[b] = round(sum(pts(R[f], M[f]) - pts(base[f], M[f]) for f in cb) / (10.0 * len(cb)), 4)
        # where the arm loses: answered both, points down (position) vs answer lost (finding)
        posdown = sum(1 for f in com if base[f].get("status") == "match" and R[f].get("status") == "match" and pts(R[f], M[f]) < pts(base[f], M[f]))
        posup = sum(1 for f in com if base[f].get("status") == "match" and R[f].get("status") == "match" and pts(R[f], M[f]) > pts(base[f], M[f]))
        lost = sum(1 for f in com if base[f].get("status") == "match" and R[f].get("status") != "match")
        gained = sum(1 for f in com if base[f].get("status") != "match" and R[f].get("status") == "match")
        print("arm %-16s n %d delta %+.4f | by band %s | both answered: points up %d down %d | answer gained %d lost %d" % (arm, len(com), d, byb, posup, posdown, gained, lost))
