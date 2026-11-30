"""Round 3, two experiments INSIDE the matcher, no retraining of its weights:
 A. Depth: match from the coarse features after 2 / 4 / 6 / 8 transformer layers (8 = the model as shipped; fewer layers = less time on the Orin), and from the average of the
    confidence matrices after 6 and 8 layers.
 B. Verification head: accept a pair on a small logistic model over what the matcher already computes (the shape of its coarse confidence matrix + RANSAC inliers and ratio), instead of
    the inlier count alone. Fitted on pairs of TRAIN sites, judged on the val-site pairs: share of true pairs accepted when at most 1 % (and 0.3 %) of impostors are.
  hif_exp3.py pairs N            -> FT/pairs_train.pkl (N positives + N impostors from train sites, run-time-like perturbation)
  hif_exp3.py run NAME=CKPT ...  -> FT/exp3_<NAME>.json and a printed table (CKPT 'stock' = MINIMA's weights)"""
import json, os, pickle, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL


def _one(a):
    r, seed, kind, rows = a
    try:
        p = HL.make_pair(r, seed, kind, rows, perturb=True, jitter=True); p["meta"]["lab"] = r["kind"]
        return p
    except Exception:  # noqa: BLE001
        return None


def pairs(n):
    from multiprocessing import Pool
    rows = HL.load_labels(("train",)); lab = [r for r in rows if r["kind"] in ("good", "roma")]
    rng = np.random.default_rng(77); hp, hn = HL.HifPairs(lab, 1), HL.HifPairs(rows, 1)
    jobs = [(lab[int(rng.choice(len(lab), p=hp.p))], int(rng.integers(1 << 30)), "pos", rows) for _ in range(n)]
    jobs += [(rows[int(rng.choice(len(rows), p=hn.p))], int(rng.integers(1 << 30)), "negA" if i % 2 == 0 else "negB", rows) for i in range(n)]
    with Pool(int(os.environ.get("HIF_PROCS", 40))) as pool:
        P = [p for p in pool.map(_one, jobs, chunksize=4) if p is not None]
    pickle.dump(P, open(HL.FT + "pairs_train.pkl", "wb")); print("train pairs", len(P), "pos", sum(not p["neg"] for p in P), flush=True)


def load(ckpt):
    import torch
    np.float = float
    try:
        import kornia.utils.grid  # noqa: F401
    except ImportError:
        import kornia.geometry.grid as _g
        sys.modules["kornia.utils.grid"] = _g
    import match_minima as mm
    if ckpt == "stock":
        os.environ.pop("NADIR_MINIMA_CKPT", None)
    else:
        os.environ["NADIR_MINIMA_CKPT"] = ckpt
    cwd = os.getcwd(); match = mm.load_matcher(os.environ["MINIMA_REPO"], "loftr", 0.2); os.chdir(cwd)
    return match.__self__.model.eval(), torch


def forward(model, torch, img0, img1, k=8, ens=None):
    """the model's own forward with the coarse transformer cut after k layers; ens = (k1, k2): the confidence matrix is the mean of the two depths' (fine stage from the deeper one).
    -> mk0, mk1, mconf (numpy), conf_matrix (L, S torch)"""
    from einops import rearrange
    dev = next(model.parameters()).device
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))[None, None].to(dev).float() / 255.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        i0, i1 = t(img0), t(img1)
        data = dict(image0=i0, image1=i1, bs=1, hw0_i=i0.shape[2:], hw1_i=i1.shape[2:])
        fc, ff = model.backbone(torch.cat([i0, i1], 0))
        (c0, c1), (f0, f1) = fc.split(1), ff.split(1)
        data.update(hw0_c=c0.shape[2:], hw1_c=c1.shape[2:], hw0_f=f0.shape[2:], hw1_f=f1.shape[2:])
        a = rearrange(model.pos_encoding(c0), "n c h w -> n (h w) c"); b = rearrange(model.pos_encoding(c1), "n c h w -> n (h w) c")
        lc = model.loftr_coarse; kk = max(ens) if ens else k; snaps = {}
        for li, (layer, name) in enumerate(zip(lc.layers, lc.layer_names)):
            if li >= kk:
                break
            if name == "self":
                a, b = layer(a, a, None, None), layer(b, b, None, None)
            else:
                a = layer(a, b, None, None); b = layer(b, a, None, None)
            snaps[li + 1] = (a, b)
        cm = model.coarse_matching
        if ens:
            confs = []
            for kx in ens:
                d = dict(data); cm(snaps[kx][0], snaps[kx][1], d); confs.append(d["conf_matrix"].float())
            conf = sum(confs) / len(confs)
            data.update(conf_matrix=conf); data.update(**cm.get_coarse_match(conf, data))
        else:
            cm(a, b, data)
        u0, u1 = model.fine_preprocess(f0, f1, a, b, data)
        if u0.size(0) != 0:
            u0, u1 = model.loftr_fine(u0, u1)
        model.fine_matching(u0, u1, data)
    return (data["mkpts0_f"].float().cpu().numpy().astype(np.float64), data["mkpts1_f"].float().cpu().numpy().astype(np.float64), data["mconf"].float().cpu().numpy(),
            data["conf_matrix"][0].float())


def fit(mk0, mk1, p):
    n, err, ratio = 0, float("inf"), 0.0
    if len(mk0) >= 4:
        H, m = cv2.findHomography(mk0.astype(np.float32).reshape(-1, 1, 2), mk1.astype(np.float32).reshape(-1, 1, 2), cv2.RANSAC, 3.0)
        if H is not None:
            n = int(m.sum()); ratio = n / len(mk0)
            if not p["neg"] and n >= 4:
                c = HL.apply_h(H, [[HL.CW / 2, HL.CH / 2]])[0]; t = HL.apply_h(p["H"], [[HL.CW / 2, HL.CH / 2]])[0]
                err = float(np.hypot(*(c - t)) * float(p["gsd"]))
    return n, err, ratio


def feats(conf, torch, n, ratio, nm, mconf):
    r = conf.max(1).values; c = conf.max(0).values
    top = torch.sort(r, descending=True).values[:32].cpu().numpy()
    cnt = [float((r > t).sum()) for t in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8)] + [float((c > t).sum()) for t in (0.2, 0.6)]
    return np.r_[top, np.log1p(cnt), np.log1p(float(r.sum())), np.log1p(n), ratio, np.log1p(nm), float(mconf.mean()) if len(mconf) else 0.0].astype(np.float32)


def run_set(model, torch, P, variants, with_feats=False):
    out = {v: [] for v in variants}; F = []
    for p in P:
        h = float(p["meta"]["h_t"]); base = dict(neg=bool(p["neg"]), sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), h=h, kind=p["meta"]["kind"], lab=p["meta"].get("lab"))
        for v in variants:
            k, ens = (None, v) if isinstance(v, tuple) else (v, None)
            mk0, mk1, mc, conf = forward(model, torch, p["img0"], p["img1"], k or 8, ens)
            n, err, ratio = fit(mk0, mk1, p)
            out[v].append(dict(base, n=n, err=err))
            if with_feats and v == 8:
                F.append(feats(conf, torch, n, ratio, len(mk0), mc))
    return out, (np.array(F) if with_feats else None)


def logit(torch, X, y, Xv, l2=1e-2):
    """L2-regularised logistic regression on standardised features (full-batch LBFGS, CPU); -> decision values of Xv"""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float64); t = torch.tensor(y.astype(np.float64)); V = torch.tensor((Xv - mu) / sd, dtype=torch.float64)
    with torch.enable_grad():
        w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, t) + l2 * (w * w).sum(); loss.backward(); return loss
        opt.step(closure)
    return (V @ w.detach() + b.detach()).numpy()


def at_fpr(score, neg, fpr):
    """share of positives above the threshold that lets at most fpr of the impostors through"""
    s_neg = np.sort(score[neg])[::-1]; k = int(np.floor(fpr * len(s_neg)))
    thr = s_neg[k] if k < len(s_neg) else -np.inf
    return float((score[~neg] > thr).mean())


def run(specs):
    import time
    VAL = pickle.load(open(HL.FT + "val_val.pkl", "rb")); TR = pickle.load(open(HL.FT + "pairs_train.pkl", "rb")) if os.path.exists(HL.FT + "pairs_train.pkl") else None
    variants = [2, 4, 6, 8, (6, 8)]
    print("%-22s %-6s | %3s %6s | %7s %6s %5s | %6s %6s %6s" % ("ckpt", "depth", "T", "impp99", "correct", "passT", "inl", ">=1000", "good", "roma"))
    for spec in specs:
        name, ckpt = spec.split("=", 1); model, torch = load(ckpt); res = {}
        t0 = time.time(); out, Fv = run_set(model, torch, VAL, variants, with_feats=True)
        for v in variants:
            s = HL.summarise(out[v]); res[str(v)] = s; c = lambda k: (s.get(k) or {}).get("correct", float("nan"))
            print("%-22s %-6s | %3d %6.0f | %7.3f %6.3f %5.0f | %6.3f %6.3f %6.3f" % (name, str(v), s["T"], s["imp_p99"], s["pos"]["correct"], s["pos"]["passT"], s["pos"]["median_inl"], c("pos_ge1000"), c("pos_good"), c("pos_roma")), flush=True)
        if TR is not None:
            o2, Ft = run_set(model, torch, TR, [8], with_feats=True)
            yt = np.array([not r["neg"] for r in o2[8]]); neg = np.array([r["neg"] for r in out[8]])
            n_val = np.array([r["n"] for r in out[8]], float)
            sv = logit(torch, Ft, yt, Fv, l2=3e-2); ss = logit(torch, Ft[:, -5:], yt, Fv[:, -5:], l2=1e-3)
            ok2 = np.array([(r["err"] <= 2 * r["sig"]) for r in out[8]])[~neg]
            row = {}
            for nm, sc in (("inliers", n_val), ("head_small(5 feats)", ss), ("head(conf shape)", sv)):
                row[nm] = dict(tpr_at_1pct=at_fpr(sc, neg, 0.01), tpr_at_0p3pct=at_fpr(sc, neg, 0.003))
                print("   accept by %-20s : true pairs accepted at 1%% impostors %.3f, at 0.3%% %.3f" % (nm, row[nm]["tpr_at_1pct"], row[nm]["tpr_at_0p3pct"]), flush=True)
            res["head"] = row; res["pos_within_2sigma"] = float(ok2.mean())
        json.dump(res, open(HL.FT + f"exp3_{name}.json", "w"), indent=1)
        print("   (%s: %.0f s)" % (name, time.time() - t0), flush=True)
        del model


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        pairs(int(sys.argv[2]))
    else:
        run(sys.argv[2:])
