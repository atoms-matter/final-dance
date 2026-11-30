"""Round 5, no training: the geometry fitted to the matches. Both images of a pair are north-up at a known gsd, so the true transform is close to a translation
(metadata errors: yaw +-5 deg, height +-10 %, a degree of tilt). The pipeline fits a free 8-DOF homography; an impostor's chance matches fit one too easily.
Compared on the same matches of each checkpoint, for val pairs (no metadata error) and train-site pairs with run-time-like metadata error (pairs_train.pkl):
  homog      : RANSAC homography, 3 px (as shipped)
  homog+gate : the same, rejected (0 inliers) if its scale is outside [0.85, 1.18] or its rotation beyond 8 deg, or it is not near-affine
  sim        : RANSAC 4-DOF similarity, 3 px
  sim+gate   : the same with the scale / rotation gate
  sim5       : similarity at 5 px (a similarity cannot absorb tilt / relief, so a looser tolerance), with the gate
Per variant: T (1 % of impostors pass), true pairs passing T, correct (passing and within 2 sigma), and the same at 0.3 % impostors.
  hif_geo.py NAME=CKPT ..."""
import json, os, pickle, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_exp3 as E3

C = np.array([[HL.CW / 2, HL.CH / 2]])


def sr(A):
    return float(np.sqrt(abs(np.linalg.det(A)))), float(np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1])))


def gate_ok(A):
    s, r = sr(A)
    return 0.85 <= s <= 1.18 and abs(r) <= 8.0


def fits(mk0, mk1, p):
    out = {}
    a, b = mk0.astype(np.float32).reshape(-1, 1, 2), mk1.astype(np.float32).reshape(-1, 1, 2)
    t = HL.apply_h(p["H"], C)[0] if not p["neg"] else None

    def rec(name, n, M, ok=True):
        err = float("inf")
        if t is not None and M is not None and n >= 4 and ok:
            c = HL.apply_h(M, C)[0]; err = float(np.hypot(*(c - t)) * float(p["gsd"]))
        out[name] = (n if ok else 0, err)
    if len(mk0) < 4:
        for k in ("homog", "homog+gate", "sim", "sim+gate", "sim5"):
            out[k] = (0, float("inf"))
        return out
    H, m = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if H is None:
        rec("homog", 0, None); rec("homog+gate", 0, None)
    else:
        n = int(m.sum()); rec("homog", n, H)
        J = H[:2, :2] / H[2, 2]; persp = float(np.hypot(H[2, 0], H[2, 1]) / abs(H[2, 2])) * HL.CW   # change of the projective scale across the canvas
        rec("homog+gate", n, H, gate_ok(J) and persp < 0.25)
    for name, tol, g in (("sim", 3.0, False), ("sim+gate", 3.0, True), ("sim5", 5.0, True)):
        A, m = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=tol, maxIters=2000, confidence=0.999)
        if A is None:
            out[name] = (0, float("inf")); continue
        M = np.vstack([A, [0, 0, 1]]); rec(name, int(m.sum()), M, (not g) or gate_ok(A[:, :2]))
    return out


def table(name, tag, P, model, torch):
    R = {}
    for p in P:
        mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"])
        h = float(p["meta"]["h_t"]); sig = float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481))
        for k, (n, err) in fits(mk0, mk1, p).items():
            R.setdefault(k, []).append((bool(p["neg"]), n, err, sig, h))
    res = {}
    for k, v in R.items():
        neg = np.array([x[0] for x in v]); n = np.array([x[1] for x in v], float); e = np.array([x[2] for x in v]); s = np.array([x[3] for x in v]); h = np.array([x[4] for x in v])
        row = {}
        for fpr in (0.01, 0.003):
            sn = np.sort(n[neg])[::-1]; T = sn[int(np.floor(fpr * len(sn)))] + 1
            ok = (n >= T) & (e <= 2 * s)
            row[str(fpr)] = dict(T=float(T), passT=float((n[~neg] >= T).mean()), correct=float(ok[~neg].mean()), correct_ge1000=float(ok[~neg & (h >= 1000)].mean()) if (~neg & (h >= 1000)).any() else None)
        row["imp_max"] = float(n[neg].max()); row["pos_median_inl"] = float(np.median(n[~neg])); res[k] = row
        a_, b_ = row["0.01"], row["0.003"]
        print("%-8s %-5s %-11s | 1%%: T %3.0f pass %.3f correct %.3f (>=1000 m %s) | 0.3%%: T %3.0f pass %.3f correct %.3f | imp max %3.0f, true median inl %3.0f" % (
            name, tag, k, a_["T"], a_["passT"], a_["correct"], "%.3f" % a_["correct_ge1000"] if a_["correct_ge1000"] is not None else "-", b_["T"], b_["passT"], b_["correct"], row["imp_max"], row["pos_median_inl"]), flush=True)
    return res


if __name__ == "__main__":
    VAL = pickle.load(open(HL.FT + "val_val.pkl", "rb")); TR = pickle.load(open(HL.FT + "pairs_train.pkl", "rb"))
    allr = {}
    for spec in sys.argv[1:]:
        name, ckpt = spec.split("=", 1); model, torch = E3.load(ckpt)
        allr[name] = dict(val=table(name, "val", VAL, model, torch), pert=table(name, "pert", TR, model, torch))
        del model
    json.dump(allr, open(HL.FT + "geo.json", "w"), indent=1)
