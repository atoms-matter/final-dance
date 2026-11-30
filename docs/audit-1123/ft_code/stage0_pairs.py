"""Stage 0.5: (1) map pan limits for all 204 maps, (2) END-TO-END check of the pair generator on the new labels, (3) the fixed dev pair set.
(2) For rendered POSITIVE pairs (hiflib.make_pair with the stage-0 labels, run-time metadata errors, the photometric / map jitter of training), the pair's own homography H
    (canvas -> window) is checked independently: the canvas is warped into the window by H and the remaining shift between them is measured by CFOG. If labels, rendering and
    cropping are right, the remaining shift is ~0 (within the label uncertainty). Reported per label status and height band.
(3) dev pairs: positives from ALL usable labelled dev frames (verified and line, not only matchable ones), stratified by cluster x band; impostors: random other-site windows (negB),
    same map far (negA), same map just beside the footprint (negN). No metadata perturbation in dev positives except a 'perturbed' copy for the run-time condition.
  stage0_pairs.py limits | check N | dev NPOS NNEG"""
import json, os, sys, pickle
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from hif_classic import cfog, peak

W = HL.O + "stage0/"


def limits():
    import glob
    from multiprocessing import Pool
    maps = sorted("sat/" + os.path.basename(f) for f in glob.glob(HL.D + "sat/*.tif"))
    with Pool(32) as p:
        L = dict(p.map(HL.pan_limits, maps))
    json.dump(L, open(W + "pan_limits.json", "w")); print("pan limits", len(L))


def _check(a):
    r, seed, perturb = a
    try:
        p = HL.make_pair(r, seed, "pos", None, perturb=perturb, jitter=True)
    except Exception as e:  # noqa: BLE001
        return dict(skip=str(e)[:80])
    H = np.asarray(p["H"]); q = p["img0"]; w = p["img1"]
    warped = cv2.warpPerspective(q, H, (HL.CW, HL.CH)); wv = cv2.warpPerspective(p["valid0"].astype(np.uint8), H, (HL.CW, HL.CH)) > 0
    wv &= w > 0; wv = cv2.erode(wv.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.nonzero(wv)
    if len(ys) < 5000:
        return dict(skip="overlap small")
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); R_ = 12
    y0, x0 = max(y0, R_), max(x0, R_); y1, x1 = min(y1, HL.CH - R_), min(x1, HL.CW - R_)
    if y1 - y0 < 80 or x1 - x0 < 80:
        return dict(skip="overlap small")
    t, m = cfog(warped)[y0:y1, x0:x1], wv[y0:y1, x0:x1].astype(np.float32); F = cfog(w)[y0 - R_:y1 + R_, x0 - R_:x1 + R_]; res = 0
    for k in range(t.shape[2]):
        res = res + cv2.matchTemplate(np.ascontiguousarray(F[..., k]), np.ascontiguousarray(t[..., k]), cv2.TM_CCOEFF_NORMED, mask=m)
    u, v, top, second, z = peak(res / t.shape[2], False)
    return dict(kind=r["kind"], band=r["band"], sat=r["sat_source"], perturbed=perturb, terrain=r.get("terrain"), name=r["filename"], res_px=float(np.hypot(u - R_, v - R_)), ratio=float(top / max(second, 1e-6)))


def check(n):
    from multiprocessing import Pool
    rows = HL.load_labels_v2(("train", "dev", "test"), status=tuple(os.environ.get("CHECK_STATUS", "verified,line").split(",")))
    rng = np.random.default_rng(int(os.environ.get("CHECK_SEED", 5))); pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    jobs = [(rows[i], int(rng.integers(1 << 30)), bool(k % 2)) for k, i in enumerate(pick)]
    with Pool(int(os.environ.get("PROCS", 46))) as p:
        out = [o for o in p.map(_check, jobs, chunksize=4)]
    import pandas as pd
    D = pd.DataFrame([o for o in out if "skip" not in o]); print("pairs checked", len(D), "| skipped", sum("skip" in o for o in out))
    D.to_csv(W + os.environ.get("CHECK_OUT", "pair_check.csv"), index=False)
    q = D[D.ratio >= 1.2]
    print("remaining shift after the pair's own H, px (clear CFOG peaks, ratio >= 1.2: %d pairs): median %.2f p90 %.2f | share <= 2 px %.3f | share > 8 px %.3f" % (
        len(q), q.res_px.median(), q.res_px.quantile(.9), (q.res_px <= 2).mean(), (q.res_px > 8).mean()))
    for k, d in q.groupby(["kind", "perturbed"]):
        print("  status %-8s perturbed %-5s n %4d median %.2f p90 %.2f >8px %.3f" % (k[0], k[1], len(d), d.res_px.median(), d.res_px.quantile(.9), (d.res_px > 8).mean()))
    print("  by band:", q.groupby("band").res_px.median().round(2).to_dict())


ROWS = None   # set before the pool forks, so the row list is not pickled into every job


def _one(a):
    r, seed, kind, perturb = a
    try:
        p = HL.make_pair(r, seed, kind, ROWS, perturb=perturb, jitter=True)
        p["meta"].update(cluster=r.get("cluster"), status=r["kind"], perturbed=perturb, band=r["band"])
        return p
    except Exception:  # noqa: BLE001
        return None


def dev(npos, nneg):
    from multiprocessing import Pool
    import pandas as pd
    global ROWS
    rows = HL.load_labels_v2(("dev",)); ROWS = rows; rng = np.random.default_rng(11)
    df = pd.DataFrame({"i": range(len(rows)), "cl": [r["cluster"] for r in rows], "band": [r["band"] for r in rows]})
    w = 1.0 / df.groupby(["cl", "band"]).i.transform("size"); w /= w.sum()          # every cluster x band cell equally likely
    P = rng.choice(len(rows), size=npos, p=w.values); N_ = rng.choice(len(rows), size=nneg, p=w.values)
    jobs = [(rows[i], int(rng.integers(1 << 30)), "pos", bool(k % 2)) for k, i in enumerate(P)]
    jobs += [(rows[i], int(rng.integers(1 << 30)), ("negA", "negB", "negN")[k % 3], True) for k, i in enumerate(N_)]
    with Pool(int(os.environ.get("PROCS", 46))) as pool:
        out = [p for p in pool.map(_one, jobs, chunksize=4) if p is not None]
    pickle.dump(out, open(W + "dev_pairs.pkl", "wb"))
    print("dev pairs", len(out), "| positives", sum(not p["neg"] for p in out), "| impostors", {k: sum(p["meta"]["kind"] == k for p in out) for k in ("negA", "negB", "negN")})
    pos = [p for p in out if not p["neg"]]
    print("positives by band:", pd.Series([p["meta"]["band"] for p in pos]).value_counts().to_dict(), "| by status:", pd.Series([p["meta"]["status"] for p in pos]).value_counts().to_dict(),
          "| clusters:", len({p["meta"]["cluster"] for p in pos}))


if __name__ == "__main__":
    {"limits": lambda: limits(), "check": lambda: check(int(sys.argv[2])), "dev": lambda: dev(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
