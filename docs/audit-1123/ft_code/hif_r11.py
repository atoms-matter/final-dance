"""Round 11 (no training): what can be gained AFTER the layer-8 brute force, at pair level, on the round-10 pair sets (cmp_pairs.pkl: hif_val, bench, near-shift, tuav_val).
Variants of the mutual-nearest-neighbour matches on the layer-8 features (cosine similarity, query restricted to the valid canvas):
  bf          : cell centres (as in the pipeline's brute force today)
  sub         : the map-side position refined inside the cell by a 1-D parabola through the similarity of the best cell and its 4 neighbours (sub-cell precision, no extra network)
  ratio<r>    : keep a match only if (1 - s_best) < r * (1 - s_second), s_second = best similarity OUTSIDE the 3 x 3 cells around the best (Lowe-style test against repetitive ground)
  sub_ratio<r>: both
Fits per variant: homography and 4-DOF similarity, RANSAC at 8 px (cell size), and at 4 px for the sub variants; + MAGSAC homography 8 px for bf.
  hif_r11.py NAME=CKPT ...   -> FT/r11_<NAME>.json"""
import json, os, pickle, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL

C = np.array([[HL.CW / 2, HL.CH / 2]])
RATIOS = (0.97, 0.93, 0.88)


def fit(p0, p1, p, tol, kind):
    t = None if p["neg"] or p.get("H") is None else HL.apply_h(p["H"], C)[0]
    n, err = 0, float("inf")
    if len(p0) >= 4:
        a, b = p0.astype(np.float32).reshape(-1, 1, 2), p1.astype(np.float32).reshape(-1, 1, 2)
        if kind == "homog":
            M, m = cv2.findHomography(a, b, cv2.RANSAC, tol)
        elif kind == "magsac":
            M, m = cv2.findHomography(a, b, cv2.USAC_MAGSAC, tol)
        else:
            A, m = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=tol, maxIters=2000, confidence=0.999)
            M = None if A is None else np.vstack([A, [0, 0, 1]])
        if M is not None and m is not None:
            n = int(m.sum())
            if t is not None and n >= 4:
                err = float(np.hypot(*(HL.apply_h(M, C)[0] - t)) * float(p["gsd"]))
    return n, err


def matches(model, torch, p):
    import hif_layers as LY
    dev = next(model.parameters()).device
    F, (hc, wc) = LY.feats(model, torch, p["img0"], p["img1"])
    v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).to(dev)
    f0 = torch.nn.functional.normalize(F["t8"][0].float(), dim=-1); f1 = torch.nn.functional.normalize(F["t8"][1].float(), dim=-1)
    S = f0 @ f1.t(); S[~v0] = -2.0
    j = S.argmax(1); i = S.argmax(0); ii = torch.arange(S.shape[0], device=dev); keep = (i[j] == ii) & v0
    ii, jj = ii[keep], j[keep]
    s1 = S[ii, jj]
    # second best outside the 3 x 3 cells around the best
    R = S[ii].view(-1, hc, wc).clone(); jy, jx = jj // wc, jj % wc
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            R[torch.arange(len(ii), device=dev), (jy + dy).clamp(0, hc - 1), (jx + dx).clamp(0, wc - 1)] = -2.0
    s2 = R.view(len(ii), -1).max(1).values
    ratio = ((1 - s1) / (1 - s2).clamp_min(1e-6))
    # sub-cell: parabola per axis through the neighbours (clamped to +-0.5 cell)
    Q = S[ii].view(-1, hc, wc); n = torch.arange(len(ii), device=dev)

    def g(dy, dx):
        return Q[n, (jy + dy).clamp(0, hc - 1), (jx + dx).clamp(0, wc - 1)]
    c0 = g(0, 0); l, r_, u, d = g(0, -1), g(0, 1), g(-1, 0), g(1, 0)
    ox = ((l - r_) / (2 * (l - 2 * c0 + r_)).clamp(max=-1e-6)).nan_to_num(0).clamp(-0.5, 0.5)
    oy = ((u - d) / (2 * (u - 2 * c0 + d)).clamp(max=-1e-6)).nan_to_num(0).clamp(-0.5, 0.5)
    edge_x = (jx == 0) | (jx == wc - 1); edge_y = (jy == 0) | (jy == hc - 1)
    ox[edge_x] = 0; oy[edge_y] = 0
    ii, jj, jx, jy = ii.cpu().numpy(), jj.cpu().numpy(), jx.cpu().numpy(), jy.cpu().numpy()
    p0 = np.c_[ii % wc, ii // wc] * 8.0 + 4.0; p1 = np.c_[jx, jy] * 8.0 + 4.0
    p1s = p1 + np.c_[ox.cpu().numpy(), oy.cpu().numpy()] * 8.0
    return p0, p1, p1s, ratio.cpu().numpy()


def run(specs):
    import hif_exp3 as E3
    D = pickle.load(open(HL.FT + "cmp_pairs.pkl", "rb"))
    for spec in specs:
        name, ck = spec.split("=", 1); model, torch = E3.load(ck); out = {}; t0 = time.time()
        for k in ("hif_val", "bench", "near", "tuav_val"):
            Rs = []
            for p in D[k]:
                p0, p1, p1s, ratio = matches(model, torch, p)
                h = float(p["meta"].get("h_t", 110.0))
                rec = dict(neg=bool(p["neg"]), h=h, sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), site=p["meta"].get("site"), lab=p["meta"].get("lab"), nm=int(len(p0)))
                rec["bf/homog"] = fit(p0, p1, p, 8.0, "homog"); rec["bf/sim"] = fit(p0, p1, p, 8.0, "sim"); rec["bf/magsac"] = fit(p0, p1, p, 8.0, "magsac")
                for tol in (8.0, 4.0):
                    rec["sub/homog%d" % tol] = fit(p0, p1s, p, tol, "homog"); rec["sub/sim%d" % tol] = fit(p0, p1s, p, tol, "sim")
                for r in RATIOS:
                    m = ratio < r
                    rec["ratio%.2f/homog" % r] = fit(p0[m], p1[m], p, 8.0, "homog"); rec["ratio%.2f/sim" % r] = fit(p0[m], p1[m], p, 8.0, "sim")
                    rec["sub_ratio%.2f/sim4" % r] = fit(p0[m], p1s[m], p, 4.0, "sim")
                Rs.append(rec)
            out[k] = Rs; print(name, k, len(Rs), "done %.0f s" % (time.time() - t0), flush=True)
        json.dump(out, open(HL.FT + "r11_%s.json" % name, "w")); del model


if __name__ == "__main__":
    run(sys.argv[1:])
