"""W1 smoke: whole-crop runs (TAG) vs the grid canvas-fit logs (REF tags) on the same frames.
Checks: (1) the whole-crop arm really ran ONE window per grid / gsd-retry run (centre runs stay one window), (2) per frame: exhaustive pass seconds,
best inliers of a correct window (within 2 sigma) and of the best wrong window (> 8 sigma), real points, (3) errors / OOM in the records.
  w1_smoke.py TAG REF_TAGS"""
import collections, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP


def load(tags):
    out = {}
    for t in tags.split(","):
        for f in os.listdir(RP.RES + "hif_p_" + t):
            if f.endswith("_exact.jsonl"):
                s = f[:-12]
                for x in RP.frames(t, s):
                    out[(s, x["filename"])] = x
    return out


def best(x, m):
    sg = math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
    tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    good, bad = 0, 0
    for r in x["debug"]["exh"]["runs"]:
        for w in r["wins"]:
            if w[2] and w[3] is not None:
                d = RP.haversine(w[3], w[4], tl, tn)
                if d <= 2 * sg:
                    good = max(good, w[1])
                elif d > 8 * sg:
                    bad = max(bad, w[1])
    return good, bad


W, B = load(sys.argv[1]), load(sys.argv[2])
nw = collections.Counter(); errs = 0; rows = []
for k, x in sorted(W.items()):
    e = (x.get("debug") or {}).get("exh")
    if not e or e.get("error"):
        errs += 1; print("ERROR / no exh:", k, (e or {}).get("error")); continue
    for r in e["runs"]:
        nw[(r["policy"], len(r["wins"]))] += 1
    b = B.get(k)
    if b is None:
        continue
    m = RP.load_meta(k[0])[k[1]]
    g1, b1 = best(x, m); g0, b0 = best(b, m)
    grp = "tuav" if k[0].startswith("tuav") else "P4" if k[0].startswith("P4") else "HyTES"
    rows.append((grp, e["s"], b["debug"]["exh"]["s"], g1, g0, b1, b0, x["points"] or 0, b["points"] or 0, x.get("seconds"), b.get("seconds")))
print("windows per run (policy, n windows): %s" % dict(nw))
print("frames %d, with errors %d" % (len(rows), errs))
for g in ("tuav", "P4", "HyTES"):
    r = [x for x in rows if x[0] == g]
    if not r:
        continue
    a = np.array([x[1:9] for x in r], float)
    print("%-5s n %2d | exh pass s: whole %.1f grid %.1f (median) | best correct inliers whole / grid median %.0f / %.0f, frames with a correct window %d / %d"
          " | best wrong inliers median %.0f / %.0f | points whole %.2f grid %.2f" % (
              g, len(r), np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 3]), (a[:, 2] > 0).sum(), (a[:, 3] > 0).sum(),
              np.median(a[:, 4]), np.median(a[:, 5]), a[:, 6].mean() / 10, a[:, 7].mean() / 10))
