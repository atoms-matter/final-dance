"""speed_v2: fewer windows and less work per window in the fine stage (docs/speed_v2/fine.md, digest papers/P3_matcher_accel.md).

    from nadirx import fine_v2
    done = fine_v2.install(chain, {"fine_v2": "exact"})            # chain = a FineChain (nadirx/fine.py); install AFTER nadirx.fine_speed.install

Installed the way nadirx/fine_speed.install does its options: chain.match becomes a FineV2Matcher (a QueryCacheMinima that runs the rest of LoFTR.forward as
MINIMA's code does, split so that work can be skipped) and chain.mm gets a v2 match_candidate (through fine_speed.MatcherModule). Nothing in fine_bs/ or
nadirx/fine_speed.py is edited. Every option defaults to off; "orig" installs nothing.

Per-window work (the matcher), all EXACT up to float order:
  lazy_fpn      the CNN is split into the trunk (conv1 .. layer3, the 1/8 coarse features) and the FPN top-down branch that only feeds fine refinement; the branch
                runs after coarse matching, and not at all for a window that is skipped (skip below).
  sparse_head   layer1_outconv2 (26 % of the CNN) at the matched 5 x 5 patches only (9 x 9 inputs, valid convs; border_rm = 2 keeps every patch inside the map, so
                no zero padding is ever involved). Dense path when more than `sparse_max_m` matches.
  q_cache       the query's layer-0 self-attention output and its unfolded 5 x 5 fine windows are cached with the query CNN features (per canvas).
  skip          a window with M coarse matches cannot beat the candidate's best inliers b when M <= max(b, 3) (RANSAC inliers <= M, and fewer than 4 matches gives
                NO_MATCH), nor reach the early exit: its fine stage, FPN and RANSAC are skipped. "strict" is exact; skip_floor = n > 3 skips every window with M <= n
                (decision-exact if n < the lowest gate, 10, but changes the logged inliers of hopeless candidates) = CHANGES.
Per-candidate schedule (match_candidate), CHANGES RESULTS: order (windows by predicted footprint coverage), cut (stop a candidate after its probe window if it shows
nothing), slack (fewer windows for crops just over a window size), crop_trunk (CNN trunk once per crop, windows snapped to multiples of 8).
"""
import math

import numpy as np

from nadirx import fine_speed as FS

VERSIONS = {
    "orig": ("exact", "nothing installed"),
    "exact": ("exact", "lazy FPN + sparse fine head + query cache (layer 0, unfolded windows) + strict skip of windows that cannot change the result"),
    "order": ("changes", "exact + windows ordered by predicted footprint coverage (only the early-exit window can differ)"),
    "cut": ("changes", "exact + candidate cut after a probe window with no evidence (probe: first grid window or an extra centre window)"),
    "slack": ("changes", "exact + fewer windows for crops slightly larger than a window (layout slack)"),
    "crop_trunk": ("changes", "exact + CNN trunk once per crop, windows snapped to multiples of 8 px (border effect measured in tests/check_fine_v2.py)"),
    "schedule": ("changes", "exact + order + cut(centre probe)"),
}
PRESETS = {
    "orig": {},
    "exact": dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict"),
    "order": dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict", order="coverage"),
    "cut": dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict", cut=dict(k=1, probe="centre", tau_inl=5, tau_m=15)),
    "slack": dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict", slack=(64, 48)),
    "crop_trunk": dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict", crop_trunk=True),
    "schedule": dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict", order="coverage", cut=dict(k=1, probe="centre", tau_inl=5, tau_m=15)),
}
def skip_window(n, best_inliers, mode, floor=0):
    """True if a window with n coarse matches cannot change the candidate (best inliers so far `best_inliers`, None = unknown): RANSAC inliers <= n, a fit needs 4
    matches (fewer gives NO_MATCH, inliers 0) and only a strictly larger inlier count replaces the best. mode "strict" is exact; "floor" also skips n <= floor."""
    if not mode or best_inliers is None:
        return False
    return n <= max(int(best_inliers), 3, int(floor) if mode == "floor" else 0)


EMPTY = dict(mkpts0=np.zeros((0, 2)), mkpts1=np.zeros((0, 2)), mconf=np.zeros(0))


class _Captured:
    """A CUDA graph of fn(*tensors) -> tuple of tensors; calling it copies the inputs in, replays, and returns the graph's own output tensors (valid until the next
    replay). As fine_speed.QueryCacheMinima._graphs: kernels and their order are the captured ones."""

    def __init__(self, torch, fn, *example):
        self.ins = [e.clone() for e in example]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn(*self.ins)
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.outs = fn(*self.ins)

    def __call__(self, *xs):
        for i, x in zip(self.ins, xs):
            i.copy_(x)
        self.g.replay()
        return self.outs


class FineV2Matcher(FS.QueryCacheMinima):
    """QueryCacheMinima plus the exact per-window options (see the module docstring). Called like it: (qc, tc) uint8 canvases -> dict(mkpts0, mkpts1, mconf);
    the dict also has n_coarse (M) and skipped. Set `skip_below` (an int, the candidate's best inliers so far) before a call to enable the strict skip."""

    def __init__(self, match, fp16=True, cuda_graph=False, lazy_fpn=True, sparse_head=True, q_cache=True, skip="strict", skip_floor=0, sparse_max_m=1500,
                 crop_trunk=False):
        super().__init__(match, fp16, cuda_graph)
        self.opt = dict(lazy_fpn=lazy_fpn, sparse_head=sparse_head, q_cache=q_cache, skip=skip, skip_floor=int(skip_floor), sparse_max_m=int(sparse_max_m),
                        crop_trunk=bool(crop_trunk))
        bb = self.model.backbone
        self.split_ok = all(hasattr(bb, n) for n in ("conv1", "bn1", "layer1", "layer2", "layer3", "layer3_outconv", "layer2_outconv", "layer2_outconv2",
                                                    "layer1_outconv", "layer1_outconv2")) and not hasattr(bb, "layer4")
        self.skip_below = None
        self.last_m = 0
        self.stats = dict(windows=0, skipped=0, sparse=0, dense=0)
        self._qaux_for = None
        self._qaux = None
        self._gc = {}
        self._crop = None

    # ---- the backbone in two parts (the same ops, in the same order, as ResNetFPN_8_2.forward) ----
    def trunk(self, x):
        bb = self.model.backbone
        x0 = bb.relu(bb.bn1(bb.conv1(x)))
        x1 = bb.layer1(x0)
        x2 = bb.layer2(x1)
        x3 = bb.layer3(x2)
        return bb.layer3_outconv(x3), x1, x2

    def _lat(self, x1, x2, x3_out):
        """x1_out + upsampled x2_out: the input of layer1_outconv2 (dense, the cheap part)."""
        import torch.nn.functional as F
        bb = self.model.backbone
        x3_2x = F.interpolate(x3_out, scale_factor=2., mode="bilinear", align_corners=True)
        x2_out = bb.layer2_outconv2(bb.layer2_outconv(x2) + x3_2x)
        x2_2x = F.interpolate(x2_out, scale_factor=2., mode="bilinear", align_corners=True)
        return bb.layer1_outconv(x1) + x2_2x

    def fpn_dense(self, c, x1, x2):
        return self.model.backbone.layer1_outconv2(self._lat(x1, x2, c))

    def fpn_patches(self, c, x1, x2, j_ids, stride, wc, W=5):
        """layer1_outconv2 at the W x W fine windows of coarse cells j_ids only -> (M, W * W, C_out), as feat_f1_unfold[b_ids, j_ids] of the dense path. None if a patch
        would leave the map (then the caller runs the dense path)."""
        import torch
        import torch.nn.functional as F
        lat = self._lat(x1, x2, c)[0]                                     # (196, Hf, Wf)
        Hf, Wf = lat.shape[1:]
        half = W // 2 + 2                                                 # two valid 3 x 3 convs add 2 px each side to the window's W // 2
        r, q = j_ids // wc, j_ids % wc
        y0, x0 = r * stride - half, q * stride - half
        if int(y0.min()) < 0 or int(x0.min()) < 0 or int(y0.max()) + 2 * half + 1 > Hf or int(x0.max()) + 2 * half + 1 > Wf:
            return None
        ar = torch.arange(2 * half + 1, device=lat.device)
        P = lat[:, (y0[:, None] + ar)[:, :, None], (x0[:, None] + ar)[:, None, :]].permute(1, 0, 2, 3)      # (M, 196, 9, 9)
        L = self.model.backbone.layer1_outconv2
        h = F.conv2d(P, L[0].weight, L[0].bias, stride=1, padding=0)
        h = L[2](L[1](h))
        h = F.conv2d(h, L[3].weight, L[3].bias, stride=1, padding=0)    # (M, 128, W, W)
        return h.flatten(2).transpose(1, 2)

    # ---- per-canvas cache of the query side ----
    def _layers(self):
        tr = self.model.loftr_coarse
        return tr.layers, tr.layer_names

    def _query_aux(self, c0, f0):
        """(post-layer-0 query tokens, unfolded query fine windows) for the cached query canvas."""
        if self._qaux_for is self._qkey and self._qaux is not None:
            return self._qaux
        import torch.nn.functional as F
        from einops import rearrange
        m = self.model
        aux = {}
        if self.opt["q_cache"]:
            layers, names = self._layers()
            a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
            if names[0] == "self":
                aux["a0"] = layers[0](a, a, None, None)
        W = m.fine_preprocess.W
        stride = f0.shape[2] // c0.shape[2]
        u = F.unfold(f0, kernel_size=(W, W), stride=stride, padding=W // 2)
        aux["unf"] = rearrange(u, "n (c ww) l -> n l ww c", ww=W ** 2)
        self._qaux, self._qaux_for = aux, self._qkey
        return aux

    def _coarse(self, c0, c1, aux):
        from einops import rearrange
        m = self.model
        b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
        if "a0" not in aux:
            a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
            return m.loftr_coarse(a, b, None, None)
        layers, names = self._layers()
        f0, f1 = aux["a0"], layers[0](b, b, None, None)
        for layer, name in zip(layers[1:], names[1:]):
            if name == "self":
                f0, f1 = layer(f0, f0, None, None), layer(f1, f1, None, None)
            else:
                f0 = layer(f0, f1, None, None)
                f1 = layer(f1, f0, None, None)
        return f0, f1

    def _target(self, t):
        """trunk features of the target canvas (graph or eager)."""
        torch = self.torch
        if self.cuda_graph:
            key = ("trunk", tuple(t.shape[2:]))
            if key not in self._gc:
                def run(x):
                    with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
                        return self.trunk(x)
                self._gc[key] = _Captured(torch, run, t)
            c, x1, x2 = self._gc[key](t)
            return c.clone(), x1.clone(), x2.clone()
        return self.trunk(t)

    # ---- crop-wide trunk (CHANGES; see crop_trunk) ----
    def set_crop(self, crop_u8):
        """Run the trunk once on a whole crop (uint8 gray, H and W multiples of 8) for window(...)."""
        torch = self.torch
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                self._crop = (self.trunk(self._image(crop_u8)), crop_u8.shape)

    def window(self, qc, tc, x0, y0):
        """Like __call__, with the target window's trunk features sliced from the crop-wide ones (window offset (x0, y0) a multiple of 8)."""
        return self.__call__(qc, tc, _crop_at=(x0, y0))

    # ---- one window ----
    def __call__(self, qc, tc, _crop_at=None):
        o = self.opt
        if (getattr(self, "trt_coarse", None) is not None or not self.split_ok or not (self._direct(qc) and self._direct(tc) and qc.shape == tc.shape)
                or not (o["lazy_fpn"] or o["sparse_head"] or o["q_cache"] or o["skip"])):
            self.last_m = -1
            return super().__call__(qc, tc)
        torch, m = self.torch, self.model
        from einops import rearrange
        import torch.nn.functional as F
        self.stats["windows"] += 1
        with torch.no_grad():
            t = self._image(tc)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                c0, f0 = self._query(qc)
                aux = self._query_aux(c0, f0)
                if _crop_at is not None and self._crop is not None:
                    (C, X1, X2), (ch, cw) = self._crop
                    x0, y0 = _crop_at
                    h8, w8 = t.shape[2] // 8, t.shape[3] // 8
                    c1 = C[:, :, y0 // 8:y0 // 8 + h8, x0 // 8:x0 // 8 + w8]
                    x1 = X1[:, :, y0 // 2:y0 // 2 + t.shape[2] // 2, x0 // 2:x0 // 2 + t.shape[3] // 2]
                    x2 = X2[:, :, y0 // 4:y0 // 4 + t.shape[2] // 4, x0 // 4:x0 // 4 + t.shape[3] // 4]
                else:
                    c1, x1, x2 = self._target(t) if o["lazy_fpn"] else (None, None, None)
                    if not o["lazy_fpn"]:
                        c1, f1 = self._cnn(t)
                hw = t.shape[2:]
                if o["lazy_fpn"]:
                    fshape = (hw[0] // 2, hw[1] // 2)
                else:
                    fshape = f1.shape[2:]
                data = dict(bs=1, hw0_i=hw, hw1_i=hw, hw0_c=c0.shape[2:], hw1_c=c1.shape[2:], hw0_f=f0.shape[2:], hw1_f=fshape)
                a, b = self._coarse(c0, c1, aux)
                m.coarse_matching(a, b, data, mask_c0=None, mask_c1=None)
                n = int(data["b_ids"].shape[0])
                self.last_m = n
                if skip_window(n, self.skip_below, o["skip"], o["skip_floor"]):
                    self.stats["skipped"] += 1
                    return dict(EMPTY, n_coarse=n, skipped=True)
                if n == 0:
                    return dict(EMPTY, n_coarse=0, skipped=False)
                W, stride, wc = m.fine_preprocess.W, f0.shape[2] // c0.shape[2], int(c1.shape[3])
                i_ids, j_ids = data["i_ids"], data["j_ids"]
                f1u = None
                if o["lazy_fpn"] and o["sparse_head"] and n <= o["sparse_max_m"]:
                    f1u = self.fpn_patches(c1, x1, x2, j_ids, stride, wc, W)
                if f1u is not None:
                    self.stats["sparse"] += 1
                else:
                    self.stats["dense"] += 1
                    ff = self.fpn_dense(c1, x1, x2) if o["lazy_fpn"] else f1
                    data["hw1_f"] = ff.shape[2:]
                    u = F.unfold(ff, kernel_size=(W, W), stride=stride, padding=W // 2)
                    f1u = rearrange(u, "n (c ww) l -> n l ww c", ww=W ** 2)[data["b_ids"], j_ids]
                f0u = aux["unf"][data["b_ids"], i_ids]
                u0, u1 = self._fine_pre(f0u, f1u, a, b, data)
                u0, u1 = m.loftr_fine(u0, u1)
                m.fine_matching(u0, u1, data)
        one = np.ones(2, dtype=np.float64)
        return dict(mkpts0=data["mkpts0_f"].float().cpu().numpy() * one, mkpts1=data["mkpts1_f"].float().cpu().numpy() * one, mconf=data["mconf"].float().cpu().numpy(),
                    n_coarse=n, skipped=False)

    def _fine_pre(self, f0u, f1u, a, b, data):
        """FinePreprocess.forward from the windows on (its own ops)."""
        from einops import repeat
        torch = self.torch
        fp = self.model.fine_preprocess
        W = fp.W
        data.update({"W": W})
        if fp.cat_c_feat:
            fc = fp.down_proj(torch.cat([a[data["b_ids"], data["i_ids"]], b[data["b_ids"], data["j_ids"]]], 0))
            cf = fp.merge_feat(torch.cat([torch.cat([f0u, f1u], 0), repeat(fc, "n c -> n ww c", ww=W ** 2)], -1))
            f0u, f1u = torch.chunk(cf, 2, dim=0)
        return f0u, f1u


# ------------------------------------------------------------------------------------------------------------------------------------------------
def coverage_order(views, qshape, tshape, win):
    """Window views sorted by the overlap of the window with the predicted footprint (the query box centred on the crop centre), largest first; ties keep grid order."""
    qh, qw = qshape
    th, tw = tshape
    fx0, fx1, fy0, fy1 = tw / 2 - qw / 2, tw / 2 + qw / 2, th / 2 - qh / 2, th / 2 + qh / 2
    wh, ww = win

    def ov(v):
        x0, y0 = int(v[5][0]), int(v[5][1])
        return max(0, min(fx1, x0 + ww) - max(fx0, x0)) * max(0, min(fy1, y0 + wh) - max(fy0, y0))
    return sorted(views, key=lambda v: -ov(v))      # sorted is stable


def slack_starts(n, win, slack):
    """Window offsets with layout slack: k = ceil((n - slack) / win) windows spread over [slack / 2, n - slack / 2]."""
    if n <= win:
        return [0]
    k = max(1, int(math.ceil((n - slack) / win)))
    if k == 1:
        return [(n - win) // 2]
    return np.linspace(slack // 2, n - slack // 2 - win, k).astype(int)


def make_match_candidate(mm, me, opts, log=print):
    """mm.match_candidate (fine_bs/scripts/match_minima.py) with the v2 window loop. Identical to it (same windows, same fits, same result and nwin) unless an option that
    CHANGES results (order, cut, slack, crop_trunk) is set; falls back to it for policy != "grid", pooled RANSAC, the match dump, LOG_WINDOWS, a batched or non-v2 matcher."""
    orig = mm.match_candidate
    cut, order, slack, crop_trunk = opts.get("cut"), opts.get("order"), opts.get("slack"), opts.get("crop_trunk")

    def match_candidate(match, method, qimg, timg, early_exit=0, policy="grid", pool=None):
        if (policy != "grid" or pool or mm.DUMP is not None or mm.LOG_WINDOWS or not isinstance(match, FineV2Matcher) or getattr(match, "batch", 1) > 1):
            return orig(match, method, qimg, timg, early_exit, policy, pool=pool)
        win = (me.EDM_H, me.EDM_W)
        views = _views(me, qimg, timg, slack, crop_trunk)
        if order == "coverage":
            views = coverage_order(views, qimg.shape, timg.shape, win)
        if cut and cut.get("probe") == "centre":
            views = [mm.center_view(qimg, timg)] + views
        use_crop = bool(crop_trunk) and timg.shape[0] >= win[0] and timg.shape[1] >= win[1]
        if use_crop:
            ph, pw = -(-timg.shape[0] // 8) * 8, -(-timg.shape[1] // 8) * 8
            padded = np.full((ph, pw), int(np.median(timg)), np.uint8)
            padded[:timg.shape[0], :timg.shape[1]] = timg
            match.set_crop(padded)
        best, nwin, maxm = dict(me.NO_MATCH), 0, 0
        try:
            for wi, (qc, tc, sq, oq, st, ot) in enumerate(views):
                match.skip_below = best["inliers"]
                if use_crop and not (cut and cut.get("probe") == "centre" and wi == 0):
                    d = match.window(qc, tc, int(ot[0]), int(ot[1]))
                else:
                    d = match(qc, tc)
                nwin += 1
                maxm = max(maxm, int(d.get("n_coarse", 0) or 0))
                if not d.get("skipped"):
                    mk0, mk1, conf = d["mkpts0"].astype(np.float64), d["mkpts1"].astype(np.float64), np.asarray(d["mconf"])
                    res = me.fit(mk0 * sq + oq, mk1 * st + ot, conf, qimg.shape, timg.shape, 1.0, None)
                    if res["inliers"] > best["inliers"]:
                        best = res
                if early_exit and best["inliers"] >= early_exit:
                    break
                if cut and nwin == int(cut.get("k", 1)) and best["inliers"] < cut["tau_inl"] and maxm < cut["tau_m"]:
                    break
        finally:
            match.skip_below = None
        return best, nwin

    return match_candidate


def _views(me, q, t, slack, snap):
    """me.views(q, t, "windows") as a list; with slack or snap (starts multiples of 8) the starts differ."""
    if not slack and not snap:
        return list(me.views(q, t, "windows"))
    (qh, qw), (th, tw) = q.shape, t.shape
    qmed, tmed = int(np.median(q)), int(np.median(t))
    qx, qy = (me.EDM_W - qw) // 2, (me.EDM_H - qh) // 2
    qc = me.paste(q, me.EDM_H, me.EDM_W, qx, qy, qmed)
    sy = slack_starts(th, me.EDM_H, slack[1]) if slack else me.starts(th, me.EDM_H)
    sx = slack_starts(tw, me.EDM_W, slack[0]) if slack else me.starts(tw, me.EDM_W)
    if snap:
        sy, sx = [(int(v) // 8) * 8 for v in sy], [(int(v) // 8) * 8 for v in sx]
    out = []
    for y0 in sy:
        for x0 in sx:
            out.append((qc, me.paste(t[y0:y0 + me.EDM_H, x0:x0 + me.EDM_W], me.EDM_H, me.EDM_W, 0, 0, tmed), 1, np.array([-qx, -qy]), 1, np.array([x0, y0])))
    return out


def install(chain, cfg, log=print):
    """Apply the fine_v2 setting to a FineChain: cfg["fine_v2"] is a VERSIONS name, or a dict of options (see PRESETS). -> list of what was installed.
    Call after nadirx.fine_speed.install; it turns itself off when another of the chain's matcher options needs the vendored path (batch, cudnn_benchmark, compile, TRT backbone)."""
    spec = cfg.get("fine_v2", "orig")
    opts = dict(PRESETS[spec]) if isinstance(spec, str) else dict(spec)
    if not opts:
        return []
    fast = chain.cfg["match_batch"] > 1 or chain.cfg["cudnn_benchmark"] or chain.cfg["compile"] or chain.cfg.get("trt_backbone")
    if fast:
        log("fine_v2: off (the chain uses a batched / compiled / TensorRT matcher)")
        return []
    env = [k for k in ("NADIR_COARSE_ONLY", "NADIR_SUBCELL", "NADIR_FIT_DIRECT") if __import__("os").environ.get(k)]
    if env:     # final-dance: these change MINIMA's matching inside QueryCacheMinima, which FineV2Matcher does not reproduce
        log(f"fine_v2: off ({', '.join(env)} set: the final-dance matcher path must stay as it is)")
        return []
    base = chain.match
    if isinstance(base, FS.QueryCacheMinima):
        fp16, graph, orig = base.fp16, base.cuda_graph, base.orig
    elif hasattr(base, "__self__"):
        fp16, graph, orig = bool(chain.cfg["fp16"]), False, base
    else:
        return []
    chain.match = FineV2Matcher(orig, fp16, graph, lazy_fpn=opts.get("lazy_fpn", False), sparse_head=opts.get("sparse_head", False), q_cache=opts.get("q_cache", False),
                                skip=opts.get("skip"), skip_floor=opts.get("skip_floor", 0), sparse_max_m=opts.get("sparse_max_m", 1500), crop_trunk=opts.get("crop_trunk", False))
    chain.match.trt_coarse = getattr(base, "trt_coarse", None)
    mc = make_match_candidate(chain.mm, chain.me, opts, log)
    chain.mm = FS.MatcherModule(chain.mm, mc)
    done = ["fine_v2:" + (spec if isinstance(spec, str) else "custom")]
    log("fine_v2: " + ", ".join(f"{k}={v}" for k, v in opts.items()))
    return done
