"""Round 2: learn from RoMa without running it on the drone. MINIMA-RoMa (too heavy for the Orin, no usable accept threshold) labels the frames stock LoFTR could NOT match ('hard'):
those are the frames a fine-tune has to win, and round 1 only had pose labels for them (2 to 4 px off).
  hif_roma.py frames SHARD K OUT.jsonl [all]   RoMa on the centred pair of every hard frame (+ a 1-in-6 sample of good frames, as an independent check of the LoFTR labels)
  hif_roma.py labels SRC_FT                    -> FT/labels.csv = SRC_FT/labels.csv with kind 'roma' (+ its Ho) where RoMa agrees with the flight line's audited registration
  hif_roma.py val                              -> FT/val_val.pkl, val_test.pkl: positives half good, half roma (so a gain on frames stock fails is visible)
A RoMa label is kept when its 4-DOF fit has >= 400 inliers at 3 px, an inlier ratio >= 0.25, and position / scale / rotation inside the same gate as the LoFTR labels (hif_refine.py)."""
import json, os, pickle, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from nadir import rectification as RT


def centred(r):
    """the un-perturbed, un-jittered centred pair of a frame: canvas, valid, window, and what turns a canvas -> window transform into Ho"""
    native, cam = HL.load_native(r)
    h = float(r["agl_m"]); g = HL.matching_gsd(h, cam["f_px"])
    rq = HL.rectify(native, cam, r["yaw"], r["pitch"], r["roll"], h, g)
    q = rq.image; qh, qw = q.shape; qx, qy = (HL.CW - qw) // 2, (HL.CH - qh) // 2
    can = np.full((HL.CH, HL.CW), int(np.median(q)), np.uint8); val = np.zeros((HL.CH, HL.CW), bool)
    x0, y0, x1, y1 = max(qx, 0), max(qy, 0), min(qx + qw, HL.CW), min(qy + qh, HL.CH)
    can[y0:y1, x0:x1] = q[y0 - qy:y1 - qy, x0 - qx:x1 - qx]; val[y0:y1, x0:x1] = np.asarray(rq.valid, bool)[y0 - qy:y1 - qy, x0 - qx:x1 - qx]
    ec, nc = HL.apply_h(r["Ho"], [[cam["cx"], cam["cy"]]])[0]       # the footprint centre the current label predicts (pose + line offset for a hard frame)
    win = HL.maps().window(r["sat_map"], float(r["lat_gtruth"]), float(r["lon_gtruth"]), ec, nc, g)
    return can, val, win, dict(rq=rq, cam=cam, qx=qx, qy=qy, ec=ec, nc=nc, g=g)


def ho_from_canvas(A, c):
    """Ho of a canvas -> window transform A (3x3)"""
    pts = HL.orig_corners(c["cam"]); rq = c["rq"]
    rp = np.array([RT.original_pixel_to_rectified(p, rq.K, None, rq.R, rq.h, rq.meta)[0] for p in pts]) + [c["qx"], c["qy"]]
    wp = HL.apply_h(A, rp)
    en = np.c_[(wp[:, 0] - HL.CW / 2) * c["g"] + c["ec"], c["nc"] - (wp[:, 1] - HL.CH / 2) * c["g"]]
    return cv2.getPerspectiveTransform(pts.astype(np.float32), en.astype(np.float32)).astype(np.float64)


def frames(shard, K, out, which="hard"):
    np.float = float
    try:
        import kornia.utils.grid  # noqa: F401
    except ImportError:
        import kornia.geometry.grid as _g
        sys.modules["kornia.utils.grid"] = _g
    from types import SimpleNamespace
    rows = HL.load_labels(("train", "val", "test"))
    todo = [r for i, r in enumerate(rows) if r["kind"] == "hard" or i % 6 == 0][shard::K]
    lim = int(os.environ.get("HIF_LIMIT", "0"))
    if lim:
        todo = todo[:lim]
    repo = os.environ["MINIMA_REPO"]; cwd = os.getcwd(); os.chdir(repo); sys.path.insert(0, repo)
    import load_model as LM
    w = LM.load_roma(SimpleNamespace(ckpt=repo + "/weights/minima_roma.pth", ckpt2="large")); os.chdir(cwd)
    done = {json.loads(l)["frame"] for l in open(out)} if os.path.exists(out) else set()
    rng = np.random.default_rng(shard); fo = open(out, "a")
    for i, r in enumerate(todo):
        if r["frame"] in done:
            continue
        o = dict(frame=r["frame"], kind0=r["kind"])
        try:
            can, val, win, c = centred(r)
            ve = cv2.erode(val.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=8) > 0
            d = w.from_cv_imgs(np.repeat(can[..., None], 3, -1), np.repeat(win[..., None], 3, -1))
            mk0, mk1 = np.asarray(d["mkpts0"], np.float32), np.asarray(d["mkpts1"], np.float32)
            i0 = np.clip(np.round(mk0).astype(int), 0, [HL.CW - 1, HL.CH - 1]); i1 = np.clip(np.round(mk1).astype(int), 0, [HL.CW - 1, HL.CH - 1])
            keep = ve[i0[:, 1], i0[:, 0]] & (win[i1[:, 1], i1[:, 0]] > 0); mk0, mk1 = mk0[keep], mk1[keep]
            n = len(mk0); o.update(n_pts=n, n_inl=0, ratio=0.0, gsd=c["g"])
            if n >= 50:
                sub = rng.choice(n, min(n, 6000), replace=False)
                A, _ = cv2.estimateAffinePartial2D(mk0[sub], mk1[sub], method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000, confidence=0.999)
                if A is not None:
                    inl = np.linalg.norm(mk0 @ A[:, :2].T + A[:, 2] - mk1, axis=1) <= 3.0; o.update(n_inl=int(inl.sum()), ratio=float(inl.mean()))
                    if inl.sum() >= 20:
                        A2, _ = cv2.estimateAffinePartial2D(mk0[inl], mk1[inl], method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=1000, confidence=0.999)
                        A = A2 if A2 is not None else A
                    A3 = np.vstack([A, [0, 0, 1.0]])
                    Ho = ho_from_canvas(A3, c)
                    cc = HL.apply_h(Ho, [[c["cam"]["cx"], c["cam"]["cy"]]])[0]
                    o.update(ho=Ho.ravel().tolist(), de=float(cc[0] - c["ec"]), dn=float(cc[1] - c["nc"]), scale=float(np.hypot(A[0, 0], A[1, 0])), rot=float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))))
        except Exception as exc:  # noqa: BLE001
            o["error"] = f"{type(exc).__name__}: {exc}"[:200]
        fo.write(json.dumps(o) + "\n"); fo.flush()
        if i % 100 == 0:
            print(shard, i, len(todo), o.get("n_inl"), o.get("error"), flush=True)
    print("shard done", shard, flush=True)


def labels(src):
    import glob, shutil
    import pandas as pd
    d = pd.read_csv(src + "/labels.csv", low_memory=False)
    x = pd.DataFrame([json.loads(l) for f in glob.glob(HL.FT + "roma/frames.*.jsonl") for l in open(f)]).drop_duplicates("frame")
    for c in ("ho", "de", "dn", "scale", "rot", "error", "n_inl", "ratio"):
        if c not in x:
            x[c] = np.nan
    d = d.merge(x[["frame", "kind0", "n_inl", "ratio", "ho", "de", "dn", "scale", "rot"]].rename(columns={"n_inl": "roma_inl", "ratio": "roma_ratio", "scale": "roma_scale", "rot": "roma_rot"}), on="frame", how="left")
    # de / dn are measured from the CURRENT label's centre: a hard frame's label already carries the line offset, a good frame's label is the LoFTR match
    gate = np.maximum(2.5 * d.audit_mad_m, 1.5 * d.gsd)
    fit = (d.roma_inl >= 400) & (d.roma_ratio >= 0.25) & d.ho.notna()
    ok = fit & (np.hypot(d.de, d.dn) <= gate) & ((d.roma_scale - d.audit_scale).abs() <= 0.03) & ((d.roma_rot - d.audit_rot_deg).abs() <= 1.0)
    g = d[(d.kind == "good") & fit]
    if len(g):
        e = np.hypot(g.de, g.dn)
        print("CHECK good frames, RoMa vs LoFTR label: n %d, disagreement m median %.2f p90 %.2f; px median %.2f p90 %.2f; RoMa passes the gate on %.3f" % (
            len(g), e.median(), e.quantile(.9), (e / g.gsd).median(), (e / g.gsd).quantile(.9), ok[g.index].mean()))
    hard = d.kind == "hard"
    print("hard frames %d: RoMa ran on %d, fit %d, accepted as roma labels %d" % (hard.sum(), (hard & d.roma_inl.notna()).sum(), (hard & fit).sum(), (hard & ok).sum()))
    new = hard & ok
    H = np.array([np.array(h, float) for h in d.loc[new, "ho"]]) if new.any() else np.zeros((0, 9))
    for i in range(9):
        d.loc[new, "ho%d" % i] = H[:, i]
    d.loc[new, "kind"] = "roma"
    d.drop(columns=["ho", "kind0"]).to_csv(HL.FT + "labels.csv", index=False)
    shutil.copy(src + "/pan_limits.json", HL.FT + "pan_limits.json")
    pd.set_option("display.width", 200); print(pd.crosstab([d.split, d.kind], d.hband))


def _one(a):
    r, seed, kind, rows = a
    try:
        p = HL.make_pair(r, seed, kind, rows, perturb=False, jitter=True)
        p["meta"]["lab"] = r["kind"]
        return p
    except Exception:  # noqa: BLE001
        return None


def val(n_pos=400, n_neg=600, seed=123, procs=40):
    from multiprocessing import Pool
    for split in ("val", "test"):
        rows = HL.load_labels((split,)); rng = np.random.default_rng(seed)
        pools = [[r for r in rows if r["kind"] == k] for k in ("good", "roma")]
        jobs = []
        for i in range(n_pos):
            P = pools[i % 2] or pools[0]
            hp = HL.HifPairs(P, 1)
            jobs.append((P[int(rng.choice(len(P), p=hp.p))], int(rng.integers(1 << 30)), "pos", rows))
        hn = HL.HifPairs(rows, 1)
        jobs += [(rows[int(rng.choice(len(rows), p=hn.p))], int(rng.integers(1 << 30)), "negA" if i % 2 == 0 else "negB", rows) for i in range(n_neg)]
        with Pool(procs) as pool:
            P = [p for p in pool.map(_one, jobs, chunksize=4) if p is not None]
        pickle.dump(P, open(HL.FT + f"val_{split}.pkl", "wb"))
        print("val", split, "pairs", len(P), "pos good", sum((not p["neg"]) and p["meta"]["lab"] == "good" for p in P), "pos roma", sum((not p["neg"]) and p["meta"]["lab"] == "roma" for p in P), "neg", sum(p["neg"] for p in P), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "frames":
        frames(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "labels":
        labels(sys.argv[2])
    elif sys.argv[1] == "val":
        val(n_pos=int(os.environ.get("HIF_NPOS", 400)), n_neg=int(os.environ.get("HIF_NNEG", 600)), procs=int(os.environ.get("HIF_PROCS", 40)))
