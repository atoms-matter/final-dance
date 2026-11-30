"""Round 7: LoFTR's coarse confidence threshold. Round 6 found that brute-force mutual nearest neighbours on the layer-8 coarse features (no confidence threshold) beat the full
model (s250: 0.948 vs 0.860 correct; L: 0.955 vs 0.935). LoFTR's coarse matcher is already mutual-NN on a dual-softmax matrix, but drops every match under thr (0.2 as shipped).
Here the shipped model runs end to end (coarse matcher + fine refinement, as the pipeline) with thr lowered, so the pipeline could use it by changing one number.
Per checkpoint x thr x fit (homography / 4-DOF similarity): T (1 % impostors), correct (2 sigma), correct1 (1 sigma, the +10 band), median inliers, honest GPU time per pair.
Also the coarse-only brute force of round 6 for layer 8 and the backbone, with sub-cell positions from the fine stage NOT applied (as round 6), for reference.
  hif_thr.py NAME=CKPT ..."""
import json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_exp3 as E3, hif_layers as LY

THRS = [0.2, 0.1, 0.05, 0.02, 0.0]


def score(rows):
    neg = np.array([r[0] for r in rows]); n = np.array([r[1] for r in rows], float); e = np.array([r[2] for r in rows]); s = np.array([r[3] for r in rows]); h = np.array([r[4] for r in rows])
    sn = np.sort(n[neg])[::-1]; T = sn[int(np.floor(0.01 * len(sn)))] + 1
    ok = (n >= T) & (e <= 2 * s); ok1 = (n >= T) & (e <= s)
    return dict(T=float(T), correct=float(ok[~neg].mean()), correct1=float(ok1[~neg].mean()), ge1000=float(ok[~neg & (h >= 1000)].mean()), inl=float(np.median(n[~neg])),
                pts=float((10 * ok1 + 6 * (ok & ~ok1) - 20 * ((n >= T) & (e > 2 * s)))[~neg].mean()))


if __name__ == "__main__":
    P = pickle.load(open(HL.FT + "val_val.pkl", "rb")); allr = {}
    print("%-8s %-10s %-6s | %4s | %7s %8s %6s %5s %6s | %s" % ("ckpt", "variant", "fit", "T", "correct", "correct1", ">=1000", "inl", "pts/pos", "ms/pair"), flush=True)
    for spec in sys.argv[1:]:
        name, ckpt = spec.split("=", 1); model, torch = E3.load(ckpt); cm = model.coarse_matching; thr0 = cm.thr
        R, tt = {}, {}
        variants = ["thr%.2f" % t for t in THRS] + ["mnn_t8", "mnn_bb"]
        for p in P[:3]:   # warm-up (cudnn autotune, allocator), not timed
            E3.forward(model, torch, p["img0"], p["img1"])
        for p in P:
            h = float(p["meta"]["h_t"]); sig = float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481))
            for t in THRS:
                cm.thr = t; torch.cuda.synchronize(); t0 = time.perf_counter()
                mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"]); torch.cuda.synchronize()
                v = "thr%.2f" % t; tt[v] = tt.get(v, 0) + time.perf_counter() - t0
                for nm, (n, err) in LY.fit2(mk0, mk1, p, 3.0).items():
                    R.setdefault((v, nm), []).append((bool(p["neg"]), n, err, sig, h))
            cm.thr = thr0
            torch.cuda.synchronize(); t0 = time.perf_counter()
            F, (hc, wc) = LY.feats(model, torch, p["img0"], p["img1"]); torch.cuda.synchronize(); tf = time.perf_counter() - t0
            v0 = torch.from_numpy((__import__("cv2").resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=__import__("cv2").INTER_AREA) > 0).reshape(-1)).to(next(model.parameters()).device)
            for tap in ("t8", "bb"):
                t0 = time.perf_counter(); i, j, s = LY.mnn(F[tap][0], F[tap][1], torch, v0); torch.cuda.synchronize()
                v = "mnn_" + tap; tt[v] = tt.get(v, 0) + time.perf_counter() - t0 + tf     # tf = backbone + all 8 layers: an upper bound for bb
                p0 = np.c_[i % wc, i // wc] * 8.0 + 4.0; p1 = np.c_[j % wc, j // wc] * 8.0 + 4.0
                for nm, (n, err) in LY.fit2(p0, p1, p).items():
                    R.setdefault((v, nm), []).append((bool(p["neg"]), n, err, sig, h))
        res = {}
        for v in variants:
            for nm in ("homog", "sim"):
                s = score(R[(v, nm)]); res[v + "/" + nm] = s
                print("%-8s %-10s %-6s | %4.0f | %7.3f %8.3f %6.3f %5.0f %6.2f | %.1f" % (name, v, nm, s["T"], s["correct"], s["correct1"], s["ge1000"], s["inl"], s["pts"], 1000 * tt[v] / len(P)), flush=True)
        allr[name] = res; del model
    json.dump(allr, open(HL.FT + "thr.json", "w"), indent=1)
