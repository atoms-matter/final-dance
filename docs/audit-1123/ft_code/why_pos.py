"""Where does the position error of ANSWERED frames come from? (16 Nov, before building a position refinement.)
Per group and per flight (set + line prefix): error vector east / north in metres, answer minus truth. If the mean vector per flight is large
against the spread, the error is systematic (truth, camera model, height, attitude) and finer matching cannot fix it. Also the agreement between
the valid windows near the answer: spread of their positions (if windows agree with each other to << the error, the matching is precise and the
error comes from geometry / truth), and error vs altitude and vs inliers.
  why_pos.py TAGS"""
import math, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP, stage1_loss as SL
from why_train import load, grp


def en(lat, lon, lat0, lon0):
    return (lon - lon0) * 111320.0 * math.cos(math.radians(lat0)), (lat - lat0) * 110540.0


def _x():
    pass


if __name__ == "__main__":
    F = load(sys.argv[1]); rows = defaultdict(list)
    for k, (x, m) in F.items():
        e = x["debug"]["exh"]; d = RP.replay(RP.Frame(x), dict(e["cfg"], lowalt=e.get("lowalt"))); err, p = RP.score(d, m)
        if err is None or d["status"] != "match" or p == RP.FAR:
            continue
        tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"]); sg = SL.sigma(float(m["alt"]), float(m["cam_fx"]))
        ex, ny = en(d["lat"], d["lon"], tl, tn)
        near = [(w[3], w[4], w[1]) for r in e["runs"] for w in r["wins"] if w[2] and w[3] is not None and RP.haversine(w[3], w[4], d["lat"], d["lon"]) <= 2 * sg]
        sp = np.std([en(a, b, d["lat"], d["lon"]) for a, b, _ in near], axis=0).mean() if len(near) >= 2 else np.nan
        fl = k[0] + ":" + "_".join(k[1].split("_")[:2])
        rows[grp(*k)].append(dict(fl=fl, ex=ex, ny=ny, err=err, sg=sg, alt=float(m["alt"]), inl=d.get("inl") or 0, sp=sp, nw=len(near)))
    for g, R in sorted(rows.items()):
        E = np.array([[r["ex"], r["ny"]] for r in R]); err = np.array([r["err"] for r in R]); sg = np.array([r["sg"] for r in R])
        print("\n== %s answered %d | err m median %.1f p75 %.1f | sigma median %.1f | err/sigma > 1: %.3f | mean vector (E, N) %.1f %.1f m" % (
            g, len(R), np.median(err), np.percentile(err, 75), np.median(sg), (err > sg).mean(), *E.mean(0)))
        sp = np.array([r["sp"] for r in R]); print("   window agreement near the answer (std of window positions, m): median %.1f  (n frames with >= 2 windows %d, median windows %d)" % (
            np.nanmedian(sp), np.isfinite(sp).sum(), np.median([r["nw"] for r in R])))
        alt = np.array([r["alt"] for r in R]); inl = np.array([r["inl"] for r in R])
        print("   corr(err, alt) %.2f  corr(err, inliers) %.2f" % (np.corrcoef(err, alt)[0, 1], np.corrcoef(err, inl)[0, 1]))
        by = defaultdict(list)
        for r, v in zip(R, E):
            by[r["fl"]].append(v)
        tot_sys = []
        for fl, V in sorted(by.items(), key=lambda t: -len(t[1]))[:8]:
            V = np.array(V); mu = V.mean(0); res = np.linalg.norm(V - mu, axis=1)
            tot_sys.append((len(V), np.linalg.norm(mu), np.median(res)))
            print("   flight %-48s n %4d | mean offset %5.1f m (E %+.1f N %+.1f) | median residual after removing it %5.1f m | median err %5.1f" % (
                fl[:48], len(V), np.linalg.norm(mu), mu[0], mu[1], np.median(res), np.median(np.linalg.norm(V, axis=1))))
