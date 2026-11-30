"""Round 9: the confident wrong answers on repetitive ground (YoloCA: 84-339 inliers, 145 / 217 / 290 m off = multiples of one field period). No training.
True pairs of BENCH-site frames (YoloCA against the other bench sites), run-time-like metadata errors, matched by s250 and the fine-tuned checkpoint at LoFTR cut-offs 0.2 and 0.05.
Per pair: the pipeline's fit (RANSAC homography, 3 px) -> right (within 2 sigma), ALIASED (>= 27 inliers but beyond 2 sigma) or unanswered.
Ambiguity signals tested on right against aliased pairs:
  second  : inliers of a second RANSAC model fitted after removing the first model's inliers, as a share of the first (a periodic scene supports two placements)
  shift   : distance between the two models' placements of the canvas centre, px
  sim     : does a 4-DOF similarity fit land elsewhere than the homography (> 8 px)?
  cover   : share of the valid canvas (8 x 6 blocks) holding at least one inlier
  hif_alias.py NAME=CKPT ...   (bench sites are not training data; they have already been used to choose the cut-off, so this is diagnosis, not a clean test)"""
import json, os, pickle, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_exp3 as E3

C = np.array([[HL.CW / 2, HL.CH / 2]])


def _one(a):
    i, seed = a
    try:
        p = HL.make_pair(ROWS[i], seed, "pos", ROWS, perturb=True, jitter=False); p["meta"]["site"] = ROWS[i]["site"]
        return p
    except Exception:  # noqa: BLE001
        return None


def analyse(mk0, mk1, p):
    o = dict(n=0, err=float("inf"), second=0.0, shift=0.0, simd=0.0, cover=0.0)
    if len(mk0) < 8:
        return o
    a, b = mk0.astype(np.float32).reshape(-1, 1, 2), mk1.astype(np.float32).reshape(-1, 1, 2)
    H, m = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None:
        return o
    m = m.ravel().astype(bool); o["n"] = int(m.sum())
    if o["n"] < 4:
        return o
    c1 = HL.apply_h(H, C)[0]; t = HL.apply_h(p["H"], C)[0]; o["err"] = float(np.hypot(*(c1 - t)) * float(p["gsd"]))
    if (~m).sum() >= 8:
        H2, m2 = cv2.findHomography(a[~m], b[~m], cv2.RANSAC, 3.0)
        if H2 is not None and m2 is not None and m2.sum() >= 4:
            o["second"] = float(m2.sum() / o["n"]); o["shift"] = float(np.hypot(*(HL.apply_h(H2, C)[0] - c1)))
    A, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.999)
    if A is not None:
        o["simd"] = float(np.hypot(*(HL.apply_h(np.vstack([A, [0, 0, 1]]), C)[0] - c1)))
    v = cv2.resize(p["valid0"].astype(np.uint8), (8, 6), interpolation=cv2.INTER_AREA) > 0
    g = np.zeros((6, 8), bool); q = mk0[m]; g[np.clip((q[:, 1] // 80).astype(int), 0, 5), np.clip((q[:, 0] // 80).astype(int), 0, 7)] = True
    o["cover"] = float((g & v).sum() / max(v.sum(), 1))
    return o


if __name__ == "__main__":
    from multiprocessing import Pool
    f = HL.FT + "pairs_bench.pkl"
    if not os.path.exists(f):
        ROWS = HL.load_labels(("bench",), ("good",)); rng = np.random.default_rng(909); jobs = []
        for site in sorted({r["site"] for r in ROWS}):
            idx = [i for i, r in enumerate(ROWS) if r["site"] == site]; n = 400 if site == "YoloCA" else 120
            for i in rng.choice(idx, size=min(n, len(idx)), replace=False):
                jobs.append((int(i), int(rng.integers(1 << 30))))
        with Pool(20) as pool:
            P = [p for p in pool.map(_one, jobs, chunksize=4) if p is not None]
        pickle.dump(P, open(f, "wb"))
    P = pickle.load(open(f, "rb"))
    print("bench true pairs:", {s: sum(p["meta"]["site"] == s for p in P) for s in sorted({p["meta"]["site"] for p in P})}, flush=True)
    allr = {}
    for spec in sys.argv[1:]:
        name, ckpt = spec.split("=", 1); model, torch = E3.load(ckpt); cm = model.coarse_matching
        for thr in (0.2, 0.05):
            cm.thr = thr; R = []
            for p in P:
                mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"]); o = analyse(mk0, mk1, p)
                h = float(p["meta"]["h_t"]); o.update(site=p["meta"]["site"], sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), gsd=float(p["gsd"])); R.append(o)
            allr["%s thr%.2f" % (name, thr)] = R
            print("== %s, LoFTR cut-off %.2f" % (name, thr))
            for grp, sel in (("YoloCA", lambda r: r["site"] == "YoloCA"), ("other bench sites", lambda r: r["site"] != "YoloCA")):
                S = [r for r in R if sel(r)]; ans = [r for r in S if r["n"] >= 27]; right = [r for r in ans if r["err"] <= 2 * r["sig"]]; al = [r for r in ans if r["err"] > 2 * r["sig"]]
                print("  %-18s pairs %4d | answered (>= 27 inliers) %4d | right %4d | ALIASED %3d (%.1f %% of answered)" % (grp, len(S), len(ans), len(right), len(al), 100 * len(al) / max(len(ans), 1)))
                if al:
                    e = np.array([r["err"] for r in al]); print("     aliased: error m median %.0f (p10 %.0f, p90 %.0f); inliers median %.0f max %d" % (np.median(e), *np.percentile(e, [10, 90]), np.median([r["n"] for r in al]), max(r["n"] for r in al)))
                    for k in ("second", "shift", "simd", "cover"):
                        print("     %-6s right: median %.2f (p10 %.2f, p90 %.2f) | aliased: median %.2f (p10 %.2f, p90 %.2f)" % (k, np.median([r[k] for r in right]), *np.percentile([r[k] for r in right], [10, 90]), np.median([r[k] for r in al]), *np.percentile([r[k] for r in al], [10, 90])))
            ans = [r for r in R if r["n"] >= 27]; right = np.array([r["err"] <= 2 * r["sig"] for r in ans])
            for k, cuts, hi in (("second", (0.1, 0.2, 0.3, 0.5), True), ("simd", (4, 8, 16), True), ("cover", (0.3, 0.5, 0.7), False)):
                v = np.array([r[k] for r in ans])
                for c in cuts:
                    rej = v > c if hi else v < c
                    print("  veto if %s %s %.2f: removes %3d of %3d aliased, loses %4d of %4d right (%.1f %%)" % (k, ">" if hi else "<", c, (rej & ~right).sum(), (~right).sum(), (rej & right).sum(), right.sum(), 100 * (rej & right).sum() / max(right.sum(), 1)), flush=True)
            cm.thr = 0.2
        del model
    json.dump(allr, open(HL.FT + "alias.json", "w"))
