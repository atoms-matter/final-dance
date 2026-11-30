"""Round 10: a fair, pair-level comparison of fine matchers: stock MINIMA-LoFTR, s250, fine-tuned L, each at LoFTR cut-off 0.2 / 0.05 and as layer-8 brute force, and MINIMA-RoMa.
Every matcher sees the SAME pairs; every one is fitted the same way (RANSAC homography and 4-DOF similarity, 3 px; 8 px for the coarse-only brute force) and accepted at ITS OWN threshold
T = the inlier count at most 1 % of that set's random impostors reach. Sets:
  hif_val    : the validation pairs (400 true, ~600 random impostors), HyTES val sites, no metadata error
  bench      : true pairs of the 5 HyTES bench sites incl. YoloCA (repetitive fields), run-time metadata error; impostors = random impostors of hif_val
  tuav_val   : Thermal-UAV low-altitude validation (300 true, 300 impostors), real flights 100-119 m
  near-shift : for every true pair of hif_val and bench, the SAME map one window beside the footprint (what the neighbouring windows of a pipeline crop see). Reported as the share of
               them above the matcher's T (lower = safer against the confident wrong answers seen at YoloCA / tuav_test).
  hif_cmp.py build             -> FT/cmp_pairs.pkl (CPU)
  hif_cmp.py run NAME=SPEC ... -> FT/cmp_<NAME>.json   SPEC = loftr:<ckpt|stock>:<thr> | brute:<ckpt|stock> | roma"""
import json, os, pickle, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL

C = np.array([[HL.CW / 2, HL.CH / 2]])


def _neg(a):
    r, seed, rows = a
    try:
        return HL.make_pair(r, seed, "negN", rows, perturb=True, jitter=True)
    except Exception:  # noqa: BLE001
        return None


def build():
    from multiprocessing import Pool
    val = pickle.load(open(HL.FT + "val_val.pkl", "rb")); bench = pickle.load(open(HL.FT + "pairs_bench.pkl", "rb"))
    bench = [p for p in bench if p["meta"]["site"] != "CanyonLands"]
    rows = {r["filename"]: r for r in HL.load_labels(("val", "bench"), ("good", "roma", "hard"))}
    rng = np.random.default_rng(31); jobs = []
    for p in [q for q in val if not q["neg"]] + bench:
        r = rows.get(p["meta"]["name"])
        if r is not None:
            jobs.append((r, int(rng.integers(1 << 30)), list(rows.values())))
    with Pool(16) as pool:
        N = [x for x in pool.map(_neg, jobs, chunksize=4) if x is not None]
    sys.path.insert(0, HL.R + "thermal_uav/ftlow/code"); import lowval as LV
    T = LV.val_pairs(n_pos=300, n_neg=300)
    for p in T:
        p["meta"]["h_t"] = float(p.get("alt", p["meta"].get("h_t", 110.0)))
    D = dict(hif_val=val, bench=bench, near=N, tuav_val=T)
    pickle.dump(D, open(HL.FT + "cmp_pairs.pkl", "wb")); print({k: (len(v), sum(not p["neg"] for p in v)) for k, v in D.items()}, flush=True)


def fits(mk0, mk1, p, tol):
    out = {}
    a, b = mk0.astype(np.float32).reshape(-1, 1, 2), mk1.astype(np.float32).reshape(-1, 1, 2)
    t = None if p["neg"] or p.get("H") is None else HL.apply_h(p["H"], C)[0]
    for nm in ("homog", "sim"):
        n, err = 0, float("inf")
        if len(mk0) >= 4:
            if nm == "homog":
                M, m = cv2.findHomography(a, b, cv2.RANSAC, tol)
            else:
                A, m = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=tol, maxIters=2000, confidence=0.999)
                M = None if A is None else np.vstack([A, [0, 0, 1]])
            if M is not None and m is not None:
                n = int(m.sum())
                if t is not None and n >= 4:
                    err = float(np.hypot(*(HL.apply_h(M, C)[0] - t)) * float(p["gsd"]))
        out[nm] = (n, err)
    return out


def load_any(ck):
    """22 Nov item 3: E3.load (full_v/repo_v4 loader, MINIMA strict) for plain checkpoints; for checkpoints with .bna_ keys (bottleneck adapters inside the
    coarse transformer): s250 for the architecture, arch_mods.add_bottleneck, then every weight from the checkpoint (missing / unexpected printed, must be 0 / 0)."""
    import hif_exp3 as E3
    import torch
    sd = torch.load(ck, map_location="cpu", weights_only=False) if ck != "stock" else {}
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else {}
    if not any(".bna_" in k for k in sd):
        return E3.load(ck)
    import arch_mods as AM
    model, torch = E3.load("/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt")
    AM.add_bottleneck(model, AM.bna_rank(sd)); model.to(next(model.parameters()).device)
    r_ = model.load_state_dict(sd, strict=False)
    print("BNA load", ck, "rank", AM.bna_rank(sd), "missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys), flush=True)
    return model.eval(), torch


def matcher(spec):
    import hif_exp3 as E3
    kind = spec.split(":")[0]
    if kind == "roma":
        from types import SimpleNamespace
        np.float = float
        try:
            import kornia.utils.grid  # noqa: F401
        except ImportError:
            import kornia.geometry.grid as _g
            sys.modules["kornia.utils.grid"] = _g
        repo = os.environ["MINIMA_REPO"]; cwd = os.getcwd(); os.chdir(repo); sys.path.insert(0, repo)
        import load_model as LM
        w = LM.load_roma(SimpleNamespace(ckpt=repo + "/weights/minima_roma.pth", ckpt2="large")); os.chdir(cwd)

        def f(p):
            d = w.from_cv_imgs(np.repeat(p["img0"][..., None], 3, -1), np.repeat(p["img1"][..., None], 3, -1))
            mk0, mk1 = np.asarray(d["mkpts0"], np.float64), np.asarray(d["mkpts1"], np.float64)
            i0 = np.clip(np.round(mk0).astype(int), 0, [HL.CW - 1, HL.CH - 1]); i1 = np.clip(np.round(mk1).astype(int), 0, [HL.CW - 1, HL.CH - 1])
            keep = p["valid0"][i0[:, 1], i0[:, 0]] & (p["img1"][i1[:, 1], i1[:, 0]] > 0)
            return mk0[keep], mk1[keep]
        return f, 3.0, None
    if kind == "xoftr":   # MINIMA-XoFTR. xoftr:m0 = map as image0 (XoFTR's visible side; its pseudo-thermal augmentation is applied to image1), xoftr:q0 = query first
        from types import SimpleNamespace
        np.float = float
        import torch
        repo = os.environ["MINIMA_REPO"]; cwd = os.getcwd(); os.chdir(repo); sys.path.insert(0, repo)
        import load_model as LM
        mt, ft = (float(x) for x in (spec.split(":")[2:4] if len(spec.split(":")) >= 4 else (0.3, 0.1)))
        w = LM.load_xoftr(SimpleNamespace(ckpt=repo + "/weights/minima_xoftr.ckpt", match_threshold=mt, fine_threshold=ft)); os.chdir(cwd)
        m0 = spec.split(":")[1] == "m0"

        def f(p):
            a, b = (p["img1"], p["img0"]) if m0 else (p["img0"], p["img1"])
            d = w.from_cv_imgs(a, b); k0, k1 = np.asarray(d["mkpts0"], np.float64), np.asarray(d["mkpts1"], np.float64)
            mk0, mk1 = (k1, k0) if m0 else (k0, k1)
            i0 = np.clip(np.round(mk0).astype(int), 0, [HL.CW - 1, HL.CH - 1]); i1 = np.clip(np.round(mk1).astype(int), 0, [HL.CW - 1, HL.CH - 1])
            keep = p["valid0"][i0[:, 1], i0[:, 0]] & (p["img1"][i1[:, 1], i1[:, 0]] > 0)
            return mk0[keep], mk1[keep]
        return f, 3.0, torch
    if kind == "dino":   # Stage 6 backbone test (16 Nov): FROZEN DINOv2 features, mutual nearest neighbours + RANSAC, no training.
        # dino:<hub name>:<block or -1 = last>:<up>   up = input scale; 1 = native 14 px patches, 1.75 = a 14-px patch covers 8 canvas px (LoFTR's cell)
        import torch
        import torch.nn.functional as TF
        import hif_layers as LY
        _, hub, blk, up = spec.split(":"); blk, up = int(blk), float(up)
        torch.hub.set_dir("/scratch/yashm.iitp/full_v/weights/torch/hub")     # the cached DINOv2 code + b14 / l14 weights (PARAM nodes cannot download)
        local = os.path.join(torch.hub.get_dir(), "facebookresearch_dinov2_main")
        net = torch.hub.load(local, hub, source="local").cuda().eval().half()
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        n_blk = len(net.blocks); take = [n_blk - 1 if blk < 0 else blk]

        def emb(img):
            h, w = img.shape; H, W = int(round(h * up / 14)) * 14, int(round(w * up / 14)) * 14
            x = torch.from_numpy(img).cuda().float()[None, None] / 255.0
            x = TF.interpolate(x, size=(H, W), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            with torch.no_grad():
                f = net.get_intermediate_layers(((x - mean) / std).half(), n=take, reshape=True, norm=True)[0][0]   # (C, H/14, W/14)
            return f.float(), (H, W)

        def f(p):
            a, (H, W) = emb(p["img0"]); b, _ = emb(p["img1"])
            c, hc, wc = a.shape
            v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).cuda()
            i, j, s = LY.mnn(TF.normalize(a.reshape(c, -1).T, dim=-1), TF.normalize(b.reshape(c, -1).T, dim=-1), torch, v0)
            sx, sy = p["img0"].shape[1] / W, p["img0"].shape[0] / H          # token grid -> canvas pixels
            cell = lambda k: np.c_[(k % wc + 0.5) * 14 * sx, (k // wc + 0.5) * 14 * sy]
            return cell(i), cell(j)
        return f, 14.0 / up, torch                                          # RANSAC tolerance = one cell, as 8 px for LoFTR's 8-px cells
    if kind == "dinotok":   # the COARSE stage's token features at fine scale: DINOv2-B block-9 VALUE tokens with the thermal<->map LoRA and its PCA
        # (production maplora, nadirx/coarse.py), centred by the map window's mean token, both polarities (the one with more RANSAC inliers kept).
        # dinotok:<lora|stock>:<polarity 0/1>:<up>
        import torch
        import torch.nn.functional as TF
        import hif_layers as LY
        sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/repo_bench")
        torch.hub.set_dir("/scratch/yashm.iitp/full_v/weights/torch/hub")
        import coarse.rankers.dino_tokens as PL
        _, which, pol, up = spec.split(":"); pol, up = pol == "1", float(up)
        lora = "/scratch/yashm.iitp/full_v/repo_merged/token-search-final/ckpt.pt" if which == "lora" else None
        ext = PL.Dino("dinov2_vitb14", ["v9"], "cuda", lora=lora); pca = ext.fixed_pca

        def tok(img):
            h, w = img.shape; H, W = int(round(h * up / 14)) * 14, int(round(w * up / 14)) * 14
            x = torch.from_numpy(cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)).cuda()[None, None]
            t = ext(x)["v9"]
            t = PL.project(t, pca) if pca is not None else TF.normalize(t, dim=1)
            return t[0], (H, W)

        def run1(p, inv):
            a, (H, W) = tok(255 - p["img0"] if inv else p["img0"]); b, _ = tok(p["img1"])
            c, hc, wc = a.shape
            vb = torch.from_numpy((cv2.resize((p["img1"] > 0).astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).cuda()
            A, B_ = a.reshape(c, -1).T, b.reshape(c, -1).T
            mu = B_[vb].mean(0) if vb.any() else B_.mean(0)                     # the map window's mean token (the coarse stage centres on the map's)
            A, B_ = TF.normalize(A - mu, dim=-1), TF.normalize(B_ - mu, dim=-1)
            v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).cuda()
            i, j, s = LY.mnn(A, B_, torch, v0)
            sx, sy = p["img0"].shape[1] / W, p["img0"].shape[0] / H
            cell = lambda k: np.c_[(k % wc + 0.5) * 14 * sx, (k // wc + 0.5) * 14 * sy]
            return cell(i), cell(j)

        def f(p):
            best = None
            for inv in ((False, True) if pol else (False,)):
                mk0, mk1 = run1(p, inv); n = 0
                if len(mk0) >= 4:
                    _, m = cv2.findHomography(mk0.astype(np.float32), mk1.astype(np.float32), cv2.RANSAC, 14.0 / up)
                    n = int(m.sum()) if m is not None else 0
                if best is None or n > best[0]:
                    best = (n, mk0, mk1)
            return best[1], best[2]
        return f, 14.0 / up, torch
    if kind == "aliked":   # Stage 6 test: stock ALIKED keypoints (edge / corner detector) + LightGlue, weights on PARAM (no download)
        import torch
        W = "/scratch/yashm.iitp/full_v/weights/matchers/w/"
        sys.path.insert(0, "/scratch/yashm.iitp/full_v/weights/matchers/src/LightGlue")
        from lightglue import ALIKED, LightGlue
        from lightglue.utils import rbd
        ext = ALIKED(max_num_keypoints=int(spec.split(":")[1]) if ":" in spec else 2048, detection_threshold=0.0)
        ext.load_state_dict(torch.load(W + "aliked-n16.pth", map_location="cpu"), strict=False); ext = ext.eval().cuda()
        lg = LightGlue(features=None, input_dim=128, weights=None).eval()
        lg.load_state_dict({k.replace("matcher.", ""): v for k, v in torch.load(W + "aliked_lightglue.pth", map_location="cpu").items()}, strict=False); lg = lg.cuda()

        def f(p):
            with torch.no_grad():
                t = lambda im: torch.from_numpy(im).cuda().float()[None, None].repeat(1, 3, 1, 1) / 255.0
                f0, f1 = ext.extract(t(p["img0"])), ext.extract(t(p["img1"]))
                m = rbd(lg({"image0": f0, "image1": f1})); f0, f1 = rbd(f0), rbd(f1)
                mk0 = f0["keypoints"][m["matches"][:, 0]].cpu().numpy().astype(np.float64); mk1 = f1["keypoints"][m["matches"][:, 1]].cpu().numpy().astype(np.float64)
            i0 = np.clip(np.round(mk0).astype(int), 0, [HL.CW - 1, HL.CH - 1]); i1 = np.clip(np.round(mk1).astype(int), 0, [HL.CW - 1, HL.CH - 1])
            keep = p["valid0"][i0[:, 1], i0[:, 0]] & (p["img1"][i1[:, 1], i1[:, 0]] > 0)
            return mk0[keep], mk1[keep]
        return f, 3.0, torch
    if kind == "maeloftr":   # E3 (21 Nov): MatchAnything-ELoFTR (zju-community/matchanything_eloftr, Apache-2.0), transformers 5.24 in pydeps_tf; native pair size (as every other matcher here), maeloftr:<thr>
        import torch
        sys.path.insert(0, "/scratch/yashm.iitp/pydeps_tf")
        from transformers import AutoImageProcessor, AutoModelForKeypointMatching
        W_ = "/scratch/yashm.iitp/full_v/weights/matchanything_eloftr"; thr = float(spec.split(":")[1]) if ":" in spec else 0.2
        dv_ = "cuda" if torch.cuda.is_available() else "cpu"; proc = AutoImageProcessor.from_pretrained(W_); mdl = AutoModelForKeypointMatching.from_pretrained(W_).eval().to(dv_)

        def f(p):
            h0, w0 = p["img0"].shape; h1, w1 = p["img1"].shape; H, Wd = max(h0, h1), max(w0, w1)
            def t(im):
                z = np.zeros((H, Wd), np.float32); z[:im.shape[0], :im.shape[1]] = im / 255.0
                return torch.from_numpy(z)[None].repeat(3, 1, 1)
            x = torch.stack([t(p["img0"]), t(p["img1"])])[None].to(dv_)
            with torch.no_grad():
                o = mdl(pixel_values=x)
            r = proc.post_process_keypoint_matching(o, [[(H, Wd), (H, Wd)]], threshold=thr)[0]
            mk0, mk1 = r["keypoints0"].float().cpu().numpy().astype(np.float64), r["keypoints1"].float().cpu().numpy().astype(np.float64)
            if not len(mk0):
                return mk0.reshape(0, 2), mk1.reshape(0, 2)
            i0 = np.clip(np.round(mk0).astype(int), 0, [HL.CW - 1, HL.CH - 1]); i1 = np.clip(np.round(mk1).astype(int), 0, [HL.CW - 1, HL.CH - 1])
            keep = p["valid0"][i0[:, 1], i0[:, 0]] & (p["img1"][i1[:, 1], i1[:, 0]] > 0)
            return mk0[keep], mk1[keep]
        return f, 3.0, (torch if dv_ == "cuda" else None)
    if kind == "eloftr":   # Stage 2 pointer / Stage 6: MINIMA-trained EfficientLoFTR (its own repo; run in its OWN process: both repos name their package `src`)
        import torch
        from copy import deepcopy
        R_ = "/scratch/yashm.iitp/nadir-param/models/EfficientLoFTR"; sys.path.insert(0, R_)
        from src.loftr import LoFTR as ELoFTR, full_default_cfg, reparameter
        cfg_ = deepcopy(full_default_cfg); thr = float(spec.split(":")[1]) if ":" in spec else 0.2
        cfg_["match_coarse"]["thr"] = thr
        mdl = ELoFTR(config=cfg_); sd = torch.load("/scratch/yashm.iitp/nadir-param/models/eloftr/minima_eloftr.ckpt", map_location="cpu")
        sd = sd.get("state_dict", sd); mdl.load_state_dict({k.replace("matcher.", ""): v for k, v in sd.items()}, strict=False)
        mdl = reparameter(mdl).eval().cuda().half()

        def f(p):
            t = lambda im: torch.from_numpy(im).cuda().half()[None, None] / 255.0
            b = {"image0": t(p["img0"]), "image1": t(p["img1"])}
            with torch.no_grad():
                mdl(b)
            mk0, mk1 = b["mkpts0_f"].float().cpu().numpy().astype(np.float64), b["mkpts1_f"].float().cpu().numpy().astype(np.float64)
            i0 = np.clip(np.round(mk0).astype(int), 0, [HL.CW - 1, HL.CH - 1]); i1 = np.clip(np.round(mk1).astype(int), 0, [HL.CW - 1, HL.CH - 1])
            keep = p["valid0"][i0[:, 1], i0[:, 0]] & (p["img1"][i1[:, 1], i1[:, 0]] > 0)
            return mk0[keep], mk1[keep]
        return f, 3.0, torch
    if kind == "swap":   # Stage 6 trained backbone test: swap:<ckpt>:<resnet|dino> = train_hif --swap checkpoint, scored by brute force on t8 like s250bf
        _, ck, sk = spec.split(":")
        model, torch = E3.load("/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt")
        import swap_bb
        swap_bb.wrap(model, sk)
        r_ = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["state_dict"], strict=False)
        print("swap load", ck, "missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys), r_.missing_keys[:3], flush=True)
        model.eval()
    else:
        ck = spec.split(":")[1]; model, torch = load_any(ck)
    if os.environ.get("NADIR_COARSE_ATTN", "linear") != "linear":   # training batch 17 Nov: E3.load uses full_v/repo_v4's loader (no attention switch), so apply it here
        import arch_mods
        arch_mods.set_coarse_attention(model, os.environ["NADIR_COARSE_ATTN"])
        print("COARSE_ATTN", os.environ["NADIR_COARSE_ATTN"], type(model.loftr_coarse.layers[0].attention).__name__, flush=True)
    if kind == "loftr":
        model.coarse_matching.thr = float(spec.split(":")[2])

        def f(p):
            mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"]); return mk0, mk1
        return f, 3.0, torch
    import hif_layers as LY
    dev = next(model.parameters()).device

    def f(p):
        F, (hc, wc) = LY.feats(model, torch, p["img0"], p["img1"])
        v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).to(dev)
        tap = "bb" if kind == "bb" else "t8"     # bb: the ResNet backbone alone (no transformer), Stage 6 baseline for the backbone tests
        i, j, s = LY.mnn(F[tap][0], F[tap][1], torch, v0)
        return np.c_[i % wc, i // wc] * 8.0 + 4.0, np.c_[j % wc, j // wc] * 8.0 + 4.0
    if kind in ("bfinv", "bfpol"):   # Stage 6 polarity test (16 Nov): the thermal query inverted (valid pixels v -> 256 - v, nodata stays 0, as the engine's
        f1 = f                       # 'inv' look); bfinv = always inverted, bfpol = both polarities, the one with more RANSAC inliers (8 px) kept

        def inv(p):
            q = dict(p); im = p["img0"].copy(); m = im > 0; im[m] = np.clip(256 - im[m].astype(int), 1, 255).astype(im.dtype); q["img0"] = im
            return q

        def f(p):
            if kind == "bfinv":
                return f1(inv(p))
            best = None
            for q in (p, inv(p)):
                mk0, mk1 = f1(q); n = 0
                if len(mk0) >= 4:
                    _, m_ = cv2.findHomography(mk0.astype(np.float32), mk1.astype(np.float32), cv2.RANSAC, 8.0)
                    n = int(m_.sum()) if m_ is not None else 0
                if best is None or n > best[0]:
                    best = (n, mk0, mk1)
            return best[1], best[2]
    return f, 8.0, torch


def run(specs):
    # CMP_PAIRS = a pickle of a plain pair list (stage 0 dev pairs) -> one set "dev"; default = the round-10 sets. CMP_OUT = output prefix.
    src = os.environ.get("CMP_PAIRS"); D = {"dev": pickle.load(open(src, "rb"))} if src else pickle.load(open(HL.FT + "cmp_pairs.pkl", "rb"))
    pre = os.environ.get("CMP_OUT", HL.FT + "cmp_")
    sh = os.environ.get("CMP_SHARD")   # "k/n": this process scores pairs k, k+n, ... of every set and writes <name>.part<k>.json (cmp_merge in cmp.sbatch joins them)
    if sh:
        k_, n_ = (int(x) for x in sh.split("/")); D = {k: v[k_::n_] for k, v in D.items()}
    for spec in specs:
        name, sp = spec.split("=", 1); f, tol, torch = matcher(sp); out = {}; tt = 0.0; nn = 0
        for k in [k for k in ("hif_val", "bench", "near", "tuav_val", "dev") if k in D]:
            R = []
            for p in D[k]:
                if torch is not None:
                    torch.cuda.synchronize()
                t0 = time.perf_counter(); mk0, mk1 = f(p)
                if torch is not None:
                    torch.cuda.synchronize()
                tt += time.perf_counter() - t0; nn += 1
                h = float(p["meta"].get("h_t", 110.0)); fi = fits(mk0, mk1, p, tol)
                R.append(dict(neg=bool(p["neg"]), h=h, nm=int(len(mk0)), sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), site=p["meta"].get("site"), name=p["meta"].get("name"),
                              lab=p["meta"].get("lab"), kind=p["meta"].get("kind"), band=p["meta"].get("band"), cluster=p["meta"].get("cluster"),
                              status=p["meta"].get("status"), perturbed=p["meta"].get("perturbed"), gsd=float(p.get("gsd") or 0), **{nm: v for nm, v in fi.items()}))
            out[k] = R
            print(name, k, len(R), "done", flush=True)
        out["ms_per_pair"] = 1000 * tt / nn
        json.dump(out, open(pre + "%s%s.json" % (name, ".part%d" % k_ if sh else ""), "w"))
        print(name, "ms per pair %.1f" % out["ms_per_pair"], flush=True)


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else run(sys.argv[2:])
