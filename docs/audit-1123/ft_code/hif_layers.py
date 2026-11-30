"""Round 6: brute-force matching from inside MINIMA-LoFTR, no confidence threshold, no fine stage.
Round 3 cut the coarse transformer after k layers but kept LoFTR's own coarse matcher (dual softmax, confidence >= 0.2): no matches at all below 8 layers. That only shows the
confidence head is calibrated for layer 8. Here the features themselves are tested: 1/8-resolution features of both images, L2-normalised, cosine similarity, MUTUAL nearest
neighbours (no threshold), query side restricted to the valid canvas, then RANSAC (homography and 4-DOF similarity, 8 px = one coarse cell) on the cell centres.
Feature taps: bb = backbone (no transformer), t2 / t4 / t6 / t8 = after that many transformer layers, v8 = value vectors (v_proj) of the last layer's input,
qk8 = its query / key projections (query features of image 0 against key features of image 1), and full = the model as shipped (coarse matcher + fine stage, for reference).
Same pairs and scoring as rounds 3-5 (val_val.pkl: T at 1 % impostors, correct = inliers >= T and within 2 sigma).
  hif_layers.py NAME=CKPT ..."""
import json, os, pickle, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_exp3 as E3

TAPS = ["bb", "t2", "t4", "t6", "t8", "v8", "qk8"]


def feats(model, torch, img0, img1):
    from einops import rearrange
    dev = next(model.parameters()).device
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None, None].to(dev).float() / 255.0
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        i0, i1 = t(img0), t(img1)
        fc, _ = model.backbone(torch.cat([i0, i1], 0)); c0, c1 = fc.split(1); hw = c0.shape[2:]
        out["bb"] = (rearrange(c0, "n c h w -> n (h w) c")[0], rearrange(c1, "n c h w -> n (h w) c")[0])
        a = rearrange(model.pos_encoding(c0), "n c h w -> n (h w) c"); b = rearrange(model.pos_encoding(c1), "n c h w -> n (h w) c")
        lc = model.loftr_coarse; n = len(lc.layers)
        for li, (layer, name) in enumerate(zip(lc.layers, lc.layer_names)):
            if li == n - 1:
                out["v8"] = (layer.v_proj(a)[0], layer.v_proj(b)[0])
                out["qk8"] = (layer.q_proj(a)[0], layer.k_proj(b)[0])
            if name == "self":
                a, b = layer(a, a, None, None), layer(b, b, None, None)
            else:
                a = layer(a, b, None, None); b = layer(b, a, None, None)
            if li + 1 in (2, 4, 6, 8):
                out["t%d" % (li + 1)] = (a[0], b[0])
    return out, hw


def mnn(f0, f1, torch, valid0):
    f0 = torch.nn.functional.normalize(f0.float(), dim=-1); f1 = torch.nn.functional.normalize(f1.float(), dim=-1)
    S = f0 @ f1.t()
    S[~valid0] = -2.0
    j = S.argmax(1); i = S.argmax(0)
    ii = torch.arange(S.shape[0], device=S.device); keep = (i[j] == ii) & valid0
    return ii[keep].cpu().numpy(), j[keep].cpu().numpy(), S[ii[keep], j[keep]].float().cpu().numpy()


def fit2(p0, p1, p, tol=8.0):
    o = {}
    a, b = p0.astype(np.float32).reshape(-1, 1, 2), p1.astype(np.float32).reshape(-1, 1, 2)
    t = HL.apply_h(p["H"], [[HL.CW / 2, HL.CH / 2]])[0] if not p["neg"] else None
    for nm in ("homog", "sim"):
        n, err = 0, float("inf")
        if len(p0) >= 4:
            if nm == "homog":
                M, m = cv2.findHomography(a, b, cv2.RANSAC, tol)
            else:
                A, m = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=tol, maxIters=2000, confidence=0.999)
                M = None if A is None else np.vstack([A, [0, 0, 1]])
            if M is not None and m is not None:
                n = int(m.sum())
                if t is not None and n >= 4:
                    c = HL.apply_h(M, [[HL.CW / 2, HL.CH / 2]])[0]; err = float(np.hypot(*(c - t)) * float(p["gsd"]))
        o[nm] = (n, err)
    return o


def score(rows):
    neg = np.array([r[0] for r in rows]); n = np.array([r[1] for r in rows], float); e = np.array([r[2] for r in rows]); s = np.array([r[3] for r in rows]); h = np.array([r[4] for r in rows])
    sn = np.sort(n[neg])[::-1]; T = sn[int(np.floor(0.01 * len(sn)))] + 1
    ok = (n >= T) & (e <= 2 * s)
    return dict(T=float(T), correct=float(ok[~neg].mean()), ge1000=float(ok[~neg & (h >= 1000)].mean()), passT=float((n[~neg] >= T).mean()), inl=float(np.median(n[~neg])), imp_p99=float(np.percentile(n[neg], 99)))


if __name__ == "__main__":
    P = pickle.load(open(HL.FT + "val_val.pkl", "rb")); allr = {}
    print("%-8s %-5s %-6s | %4s %6s | %7s %6s %6s %5s | %s" % ("ckpt", "tap", "fit", "T", "impp99", "correct", "passT", ">=1000", "inl", "ms/pair"), flush=True)
    for spec in sys.argv[1:]:
        name, ckpt = spec.split("=", 1); model, torch = E3.load(ckpt); R = {}; tt = {k: 0.0 for k in TAPS + ["full"]}
        for p in P:
            h = float(p["meta"]["h_t"]); sig = float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481))
            torch.cuda.synchronize(); t0 = time.perf_counter()
            mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"]); torch.cuda.synchronize(); tt["full"] += time.perf_counter() - t0
            for nm, (n, err) in fit2(mk0, mk1, p, 3.0).items():
                R.setdefault(("full", nm), []).append((bool(p["neg"]), n, err, sig, h))
            t0 = time.perf_counter(); F, (hc, wc) = feats(model, torch, p["img0"], p["img1"]); torch.cuda.synchronize(); tf = time.perf_counter() - t0
            v0 = cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0
            v0 = torch.from_numpy(v0.reshape(-1)).to(next(model.parameters()).device)
            for tap in TAPS:
                t0 = time.perf_counter(); i, j, s = mnn(F[tap][0], F[tap][1], torch, v0); tt[tap] += time.perf_counter() - t0 + tf / len(TAPS)
                p0 = np.c_[i % wc, i // wc] * 8.0 + 4.0; p1 = np.c_[j % wc, j // wc] * 8.0 + 4.0
                for nm, (n, err) in fit2(p0, p1, p).items():
                    R.setdefault((tap, nm), []).append((bool(p["neg"]), n, err, sig, h))
        res = {}
        for (tap, nm), rows in R.items():
            s = score(rows); res["%s/%s" % (tap, nm)] = s
            print("%-8s %-5s %-6s | %4.0f %6.1f | %7.3f %6.3f %6.3f %5.0f | %.0f" % (name, tap, nm, s["T"], s["imp_p99"], s["correct"], s["passT"], s["ge1000"], s["inl"], 1000 * tt[tap] / len(P)), flush=True)
        allr[name] = res; del model
    json.dump(allr, open(HL.FT + "layers.json", "w"), indent=1)
