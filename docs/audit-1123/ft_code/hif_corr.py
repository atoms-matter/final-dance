"""Round 11-6 (no training): geometry-aware dense correlation of the layer-8 features instead of mutual nearest neighbours + RANSAC.
The canvas is north-up at the matching gsd, so the true canvas -> window map is a similarity close to a pure translation (yaw error a few deg, height error ~10 %).
For every hypothesis (yaw in -6..6 deg step 3, scale 0.9..1.1 step 0.05) and every translation on the cell grid: score = sum over valid query cells of the z-scored cosine similarity
between the query cell and the window cell it lands on. Best placement = the peak; ambiguity = the best score at least 3 cells away from the peak (any yaw/scale).
Outputs per pair (same record format as hif_r11.py; first number = accept score as an integer, second = error m):
  corr/peak      : accept on 10 x peak score, position = peak (+ parabola sub-cell)
  corr/ratio     : accept on 1000 x peak / second peak, position = peak
  corr/margin    : accept on 10 x (peak - second), position = peak
  corrfit/sim    : mutual-NN matches within 1.5 cells of the peak hypothesis, 4-DOF similarity RANSAC 8 px: accept on its inliers, position from the fit
  hif_corr.py NAME=CKPT ...   -> FT/r11c_<NAME>.json"""
import json, math, os, pickle, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL

C = np.array([HL.CW / 2, HL.CH / 2])
YAWS = (-6, -3, 0, 3, 6); SCALES = (0.9, 0.95, 1.0, 1.05, 1.1)


def corr(model, torch, p):
    import hif_layers as LY
    dev = next(model.parameters()).device
    F, (hc, wc) = LY.feats(model, torch, p["img0"], p["img1"])
    v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).to(dev)
    v1 = torch.from_numpy((cv2.resize((p["img1"] > 0).astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).to(dev)
    f0 = torch.nn.functional.normalize(F["t8"][0].float(), dim=-1); f1 = torch.nn.functional.normalize(F["t8"][1].float(), dim=-1)
    S = f0 @ f1.t()                                  # (L0, L1)
    idx = torch.nonzero(v0).squeeze(1)
    Sv = S[idx]; Sz = (Sv - Sv.mean(1, keepdim=True)) / Sv.std(1, keepdim=True).clamp_min(1e-6); Sz[:, ~v1] = 0
    x = (idx % wc).float() * 8 + 4 - float(C[0]); y = (idx // wc).float() * 8 + 4 - float(C[1])
    Wz, Hz = 2 * wc + 9, 2 * hc + 9; ox, oy = wc + 4, hc + 4
    yy, xx = torch.meshgrid(torch.arange(hc, device=dev), torch.arange(wc, device=dev), indexing="ij"); yy, xx = yy.reshape(-1), xx.reshape(-1)
    best = None; maps = []
    for yaw in YAWS:
        c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        for sc in SCALES:
            # query cell centre lands (before translation) at canvas-cell coords q = (sc R (x, y) + C - 4) / 8 ; translation t (cells): window cell = q + t
            qx = ((sc * (c * x - s_ * y)) + float(C[0]) - 4) / 8; qy = ((sc * (s_ * x + c * y)) + float(C[1]) - 4) / 8
            tx = xx[None, :] - torch.round(qx)[:, None].long() + ox; ty = yy[None, :] - torch.round(qy)[:, None].long() + oy
            ok = (tx >= 0) & (tx < Wz) & (ty >= 0) & (ty < Hz)
            Z = torch.zeros(Hz * Wz, device=dev); Z.index_add_(0, (ty * Wz + tx)[ok], Sz[ok])
            Z = Z.view(Hz, Wz); maps.append(Z)
            m = float(Z.max())
            if best is None or m > best[0]:
                k = int(Z.argmax()); best = (m, yaw, sc, k // Wz, k % Wz, len(maps) - 1)
    pk, yaw, sc, ty0, tx0, mi = best
    sec = -1e9
    for Z in maps:
        Z2 = Z.clone(); Z2[max(ty0 - 3, 0):ty0 + 4, max(tx0 - 3, 0):tx0 + 4] = -1e9; sec = max(sec, float(Z2.max()))
    Z = maps[mi]

    def para(a, b, c_):
        d = a - 2 * b + c_
        return 0.0 if d >= -1e-6 else float(np.clip((a - c_) / (2 * d), -0.5, 0.5))
    dx = para(float(Z[ty0, tx0 - 1]), pk, float(Z[ty0, tx0 + 1])) if 0 < tx0 < Wz - 1 else 0.0
    dy = para(float(Z[ty0 - 1, tx0]), pk, float(Z[ty0 + 1, tx0])) if 0 < ty0 < Hz - 1 else 0.0
    t = np.array([tx0 - ox + dx, ty0 - oy + dy]) * 8.0          # pixels; the canvas centre lands at C + t (the hypothesis rotates / scales about C)
    # mutual NN consistent with the peak hypothesis
    j = S.argmax(1); i = S.argmax(0); ii = torch.arange(S.shape[0], device=dev); keep = (i[j] == ii) & v0
    ii, jj = ii[keep].cpu().numpy(), j[keep].cpu().numpy()
    p0 = np.c_[ii % wc, ii // wc] * 8.0 + 4.0; p1 = np.c_[jj % wc, jj // wc] * 8.0 + 4.0
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    pred = (sc * (p0 - C) @ np.array([[c, s_], [-s_, c]])) + C + t
    cons = np.hypot(*(pred - p1).T) <= 12.0
    return pk, sec, C + t, p0[cons], p1[cons]


def err_of(p, pos):
    if p["neg"] or p.get("H") is None:
        return float("inf")
    return float(np.hypot(*(pos - HL.apply_h(p["H"], [C])[0])) * float(p["gsd"]))


def run(specs):
    import hif_exp3 as E3
    D = pickle.load(open(HL.FT + "cmp_pairs.pkl", "rb"))
    for spec in specs:
        name, ck = spec.split("=", 1); model, torch = E3.load(ck); out = {}; t0 = time.time()
        for k in ("hif_val", "bench", "near", "tuav_val"):
            Rs = []
            for p in D[k][:int(os.environ.get("NLIM", 10 ** 9))]:
                pk, sec, pos, a, b = corr(model, torch, p)
                h = float(p["meta"].get("h_t", 110.0)); e = err_of(p, pos)
                rec = dict(neg=bool(p["neg"]), h=h, sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), site=p["meta"].get("site"), lab=p["meta"].get("lab"))
                rec["corr/peak"] = (int(round(10 * pk)), e); rec["corr/ratio"] = (int(round(1000 * pk / max(sec, 1e-3))) if sec > 0 else 100000, e)
                rec["corr/margin"] = (int(round(10 * (pk - sec))), e)
                n, ef = 0, float("inf")
                if len(a) >= 4:
                    A, m = cv2.estimateAffinePartial2D(a.astype(np.float32).reshape(-1, 1, 2), b.astype(np.float32).reshape(-1, 1, 2), method=cv2.RANSAC, ransacReprojThreshold=8.0, maxIters=2000, confidence=0.999)
                    if A is not None and m is not None:
                        n = int(m.sum()); ef = err_of(p, HL.apply_h(np.vstack([A, [0, 0, 1]]), [C])[0]) if n >= 4 else float("inf")
                rec["corrfit/sim"] = (n, ef)
                Rs.append(rec)
            out[k] = Rs; print(name, k, len(Rs), "done %.0f s" % (time.time() - t0), flush=True)
        json.dump(out, open(HL.FT + "r11c_%s.json" % name, "w")); del model


if __name__ == "__main__":
    run(sys.argv[1:])
