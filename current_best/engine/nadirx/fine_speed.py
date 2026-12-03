"""Speed changes for best-ship's fine chain. fine_bs/ stays as vendored but for one setting-gated edit (verify_threads in nadir/ir_engine.py, 4 below):
nadirx/fine.py installs these on its FineChain, each behind a setting
(nadirx/config.py, fine_*), and turns them off when another of best-ship's matcher options needs the original path.

1. QueryCacheMinima (fine_query_cache): in grid mode every window of a candidate pairs the same query canvas with another 640 x 480 piece of the
   crop, and MINIMA's LoFTR runs its CNN on both every time. Here the query's CNN features are computed once per canvas and the rest of
   LoFTR.forward runs as written (MINIMA third_party/LoFTR_minima/src/loftr/loftr.py). The original runs the CNN on the two images as one batch of
   2, this on 1 + 1 (eval mode: BatchNorm uses its stored statistics, so a sample does not depend on its batch; the GPU may still pick another
   convolution kernel, so values can move in the last bits). MVP_Orin orin_nx_speed: 1.34x per window on the Orin emulation, 0 inlier
   difference over 24 real pairs.
2. match_candidate with the RANSAC off the main thread (fine_ransac_thread): window i's fit runs on a CPU thread while the GPU matches window
   i + 1. Fits are taken in window order and the early exit is decided on them in that order, so the best fit, the window count and the
   answer are the same; at most `depth` windows past an early exit are matched for nothing. OpenCV's RANSAC (findHomography, cv2.RANSAC)
   seeds its own generator on every call, so a fit does not depend on its thread (tests/check_fine_speed.py checks it). 1.53x per window
   together with 1 on the Orin emulation (orin_nx_speed).
4. verify z in parallel (fine_verify_threads): the up to 8 verify_z calls of an unanswered frame run on threads, values and order unchanged.
3. fused coarse matching (fine_fused_match, off): LoFTR's dual-softmax matching in the cuda_ops kernels (nadirx/fused_match.py, KERNELS.md).
"""
import collections
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class QueryCacheMinima:
    """Callable like the matcher load_matcher returns (MINIMA's DataIOWrapper.from_cv_imgs): (qc, tc) uint8 gray canvases -> dict(mkpts0, mkpts1,
    mconf) in canvas pixels. Canvases the cached path does not cover (a size the wrapper would resize, or padding on) go to the wrapper."""

    def __init__(self, match, fp16=True, cuda_graph=False, skip_fine_fpn=False):
        import torch
        self.torch, self.orig = torch, match
        self.wrapper = match.__self__
        self.model, self.dev = self.wrapper.model, self.wrapper.device
        self.fp16 = bool(fp16) and str(self.dev).startswith("cuda")
        self._qkey = self._qobj = self._qfeat = None
        self.trt_coarse = None
        self.cuda_graph = bool(cuda_graph) and str(self.dev).startswith("cuda")
        self._g = {}        # shape -> (backbone graph, coarse graph), see _graphs
        self._prefix = self._coarse_prefix() if skip_fine_fpn and not self.cuda_graph else None

    def _coarse_prefix(self):
        """Reuse the loaded ResNet and adapter up to the coarse output."""
        from third_party.LoFTR_minima.src.loftr.backbone.resnet_fpn import ResNetFPN_8_2
        import swap_bb

        backbone = self.model.backbone
        swapped = type(backbone) is swap_bb.SwapBB
        resnet = backbone.resnet if swapped else backbone
        if type(resnet) is not ResNetFPN_8_2 or resnet.training:
            return None
        if swapped and backbone.kind not in ("resnet", "resnet1x1"):
            return None

        def features(img):
            x = resnet.relu(resnet.bn1(resnet.conv1(img)))
            x = resnet.layer3(resnet.layer2(resnet.layer1(x)))
            coarse = resnet.layer3_outconv(x)
            if swapped and not swap_bb.BYPASS:
                coarse = backbone.adapter(coarse.float()).to(coarse.dtype)
            return coarse

        return features

    def _graphs(self, shape):
        """CUDA graphs of the two fixed-size parts for windows of `shape`: the CNN on one window, and the position encoding + coarse
        transformer on two coarse maps. A replay runs the captured kernels with no Python or launch overhead (the Orin's CPU launches each
        kernel slower than PARAM's); the kernels and their order are the captured ones, so the values are those of the same eager calls."""
        torch, m = self.torch, self.model
        from einops import rearrange
        if shape in self._g:
            return self._g[shape]
        x = torch.zeros((1, 1) + tuple(shape), device=self.dev)

        def cnn(xx):
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
                return m.backbone(xx)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                c, f = cnn(x)
        torch.cuda.current_stream().wait_stream(s)
        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g1):
            c, f = cnn(x)
        c0, c1 = c.clone(), c.clone()

        def tr(a0, a1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
                a = rearrange(m.pos_encoding(a0), "n c h w -> n (h w) c")
                b = rearrange(m.pos_encoding(a1), "n c h w -> n (h w) c")
                return m.loftr_coarse(a, b, None, None)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                a, b = tr(c0, c1)
        torch.cuda.current_stream().wait_stream(s)
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            a, b = tr(c0, c1)
        self._g[shape] = (g1, x, (c, f), g2, (c0, c1), (a, b))
        return self._g[shape]

    def _cnn(self, img):
        """backbone(img): the eager call, or a replay of its graph (outputs copied out: the next replay overwrites the graph's own)."""
        if not self.cuda_graph:
            return self.model.backbone(img)
        g1, x, (c, f) = self._graphs(tuple(img.shape[2:]))[:3]
        x.copy_(img)
        g1.replay()
        return c.clone(), f.clone()

    def _direct(self, a):
        """True if the wrapper would hand this canvas to the model unchanged (no resize, a multiple of df, no padding)."""
        w = self.wrapper
        h, wd = a.shape[:2]
        size = w.img0_size
        anysize = bool(__import__("os").environ.get("NADIR_FIT_DIRECT"))   # audit F1 (17 Nov): true brute force at any canvas (fit), default off
        return (a.ndim == 2 and not w.padding and (size is None or anysize or max(h, wd) == size)
                and (w.df is None or (h % w.df == 0 and wd % w.df == 0)))

    def _image(self, a):
        return self.torch.from_numpy(np.ascontiguousarray(a))[None, None].to(self.dev).float() / 255.0

    def reset_query(self):
        self._qkey = self._qobj = self._qfeat = None

    def _query(self, qc, prefix=None):
        """(coarse, fine) CNN features of the query canvas, recomputed only when the canvas changes."""
        needs_fine = prefix is None and self._qfeat is not None and self._qfeat[1] is None
        if needs_fine or (self._qobj is not qc and (self._qkey is None or self._qkey.shape != qc.shape or not np.array_equal(self._qkey, qc))):
            x = self._image(qc)
            self._qfeat = (prefix(x), None) if prefix is not None else self._cnn(x)
            self._qkey = np.array(qc, copy=True)
        self._qobj = qc
        return self._qfeat

    def __call__(self, qc, tc):
        direct = self._direct(qc) and self._direct(tc) and qc.shape == tc.shape
        if __import__("os").environ.get("NADIR_PATH_TRACE"):   # audit F1 (17 Nov): which matcher path each call takes (default off)
            import sys as _s; print("PATH_TRACE", "direct" if direct else "wrapper", tuple(qc.shape), tuple(tc.shape), file=_s.stderr, flush=True)
        if not direct:
            return self.orig(qc, tc)
        torch, m = self.torch, self.model
        from einops import rearrange
        coarse_only = bool(os.environ.get("NADIR_COARSE_ONLY"))
        prefix = self._prefix if coarse_only else None
        with torch.no_grad():
            t = self._image(tc)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                c0, f0 = self._query(qc, prefix)
                c1, f1 = (prefix(t), None) if prefix is not None else self._cnn(t)
                hw = t.shape[2:]
                data = dict(bs=1, hw0_i=hw, hw1_i=hw, hw0_c=c0.shape[2:], hw1_c=c1.shape[2:])
                if f0 is not None and f1 is not None:
                    data.update(hw0_f=f0.shape[2:], hw1_f=f1.shape[2:])
                if getattr(self, "trt_coarse", None) is not None:      # nadirx/trt.py part minima_coarse (off by default)
                    a, b = self.trt_coarse(c0, c1)
                elif self.cuda_graph:
                    g2, (s0, s1), (ga, gb) = self._graphs(tuple(hw))[3:]
                    s0.copy_(c0)
                    s1.copy_(c1)
                    g2.replay()
                    a, b = ga, gb           # used before the next replay, so no copy
                else:
                    a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
                    b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
                    a, b = m.loftr_coarse(a, b, None, None)
                m.coarse_matching(a, b, data, mask_c0=None, mask_c1=None)
                if coarse_only:     # hif_fine_v1 benchmark copy: layer-8 brute force = coarse matches as they are (with loftr_thr 0: every mutual nearest neighbour), no fine stage
                    one = np.ones(2, dtype=np.float64)
                    mk1 = data["mkpts1_c"].float()
                    if __import__("os").environ.get("NADIR_SUBCELL") and len(data["j_ids"]):   # round 11: map-side sub-cell position, parabola through the cosine similarity of the 4 neighbouring cells
                        h1, w1 = int(data["hw1_c"][0]), int(data["hw1_c"][1]); sc = float(hw[1]) / w1
                        fa = torch.nn.functional.normalize(a[0].float(), dim=-1)[data["i_ids"]]; fb = torch.nn.functional.normalize(b[0].float(), dim=-1)
                        jj = data["j_ids"]; jy, jx = jj // w1, jj % w1
                        nb = lambda dy, dx: (fa * fb[(jy + dy).clamp(0, h1 - 1) * w1 + (jx + dx).clamp(0, w1 - 1)]).sum(-1)
                        c0_ = nb(0, 0); l_, r_, u_, d_ = nb(0, -1), nb(0, 1), nb(-1, 0), nb(1, 0)
                        ox = ((l_ - r_) / (2 * (l_ - 2 * c0_ + r_)).clamp(max=-1e-6)).nan_to_num(0).clamp(-0.5, 0.5); oy = ((u_ - d_) / (2 * (u_ - 2 * c0_ + d_)).clamp(max=-1e-6)).nan_to_num(0).clamp(-0.5, 0.5)
                        ox[(jx == 0) | (jx == w1 - 1)] = 0; oy[(jy == 0) | (jy == h1 - 1)] = 0
                        mk1 = mk1 + torch.stack([ox, oy], 1) * sc
                    return dict(mkpts0=data["mkpts0_c"].float().cpu().numpy() * one, mkpts1=mk1.cpu().numpy() * one, mconf=data["mconf"].float().cpu().numpy())
                u0, u1 = m.fine_preprocess(f0, f1, a, b, data)
                if u0.size(0) != 0:
                    u0, u1 = m.loftr_fine(u0, u1)
                m.fine_matching(u0, u1, data)
        # as from_cv_imgs: points times the resize scale (1 here, a float64 array), confidences as they come
        one = np.ones(2, dtype=np.float64)
        return dict(mkpts0=data["mkpts0_f"].float().cpu().numpy() * one, mkpts1=data["mkpts1_f"].float().cpu().numpy() * one,
                    mconf=data["mconf"].float().cpu().numpy())


class MatcherModule:
    """Stands in for the match_minima module on one FineChain (Engine reads it as self.mm): match_candidate is replaced, everything else, and
    every attribute the engine sets (DUMP), goes to the real module. A later wrapper of match_candidate (nadirx/fine.py's match cache) stays on
    this proxy, so it wraps this chain's matcher and leaves the shared module alone."""

    def __init__(self, mm, match_candidate):
        object.__setattr__(self, "_mm", mm)
        object.__setattr__(self, "match_candidate", match_candidate)

    def __getattr__(self, k):
        return getattr(self._mm, k)

    def __setattr__(self, k, v):
        if k == "match_candidate":
            object.__setattr__(self, k, v)
        else:
            setattr(self._mm, k, v)


def threaded_match_candidate(mm, me, depth=2):
    """mm.match_candidate with each window's RANSAC on one worker thread. Calls the original for what it does not cover: the centre window
    (one window, nothing to overlap), batched windows (FastMinima), pooled RANSAC and the research match dump."""
    orig = mm.match_candidate
    workers = ThreadPoolExecutor(1, thread_name_prefix="ransac")

    def match_candidate(match, method, qimg, timg, early_exit=0, policy="grid", pool=None):
        if (policy != "grid" or getattr(match, "batch", 1) > 1 or pool or mm.DUMP is not None
                or getattr(mm, "LOG_WINDOWS", False) or getattr(mm, "WHOLE_MAP", False) or getattr(mm, "FILL_MASK", False)):
            # 3 Dec: the original also covers per-window logging (abstain hook / accept_model veto / exhaustive pass: res["wins"]),
            # map_side "whole" and fill_mask, which this copy does not reproduce
            return orig(match, method, qimg, timg, early_exit, policy, pool=pool)
        best, nwin = dict(me.NO_MATCH), 0
        pending = collections.deque()

        def one(m, v):
            mk0, mk1, conf = m
            return me.fit(mk0 * v[2] + v[3], mk1 * v[4] + v[5], conf, qimg.shape, timg.shape, 1.0, None)

        def take(everything):
            """Take finished fits in window order (all of them if `everything`, else while more than `depth` wait or the oldest is done).
            -> True once the early exit is reached; the fits still waiting are dropped."""
            nonlocal best, nwin
            while pending and (everything or len(pending) > depth or pending[0].done()):
                res = pending.popleft().result()
                nwin += 1
                if res["inliers"] > best["inliers"]:
                    best = res
                if early_exit and best["inliers"] >= early_exit:
                    for p in pending:
                        p.cancel()
                    pending.clear()
                    return True
            return False

        for v in me.views(qimg, timg, "windows"):
            pending.append(workers.submit(one, mm.minima_pairs(match, v[0], v[1], method), v))
            if take(False):
                return best, nwin
        take(True)
        return best, nwin

    match_candidate.workers = workers
    return match_candidate


def install(chain, cfg, log=print):
    """Apply the fine_* speed settings to a FineChain built by nadirx/fine.py. -> list of what was installed."""
    done = []
    fast = chain.cfg["match_batch"] > 1 or chain.cfg["cudnn_benchmark"] or chain.cfg["compile"] or chain.cfg.get("trt_backbone")
    if cfg.get("fine_fused_match"):
        from nadirx.fused_match import install as fused
        model = chain.match.model if hasattr(chain.match, "model") else chain.match.__self__.model
        fused(model.coarse_matching)
        done.append("fused_match")
    if cfg.get("fine_query_cache", True) and not fast and hasattr(chain.match, "__self__"):
        chain.match = QueryCacheMinima(chain.match, chain.cfg["fp16"], cuda_graph=cfg.get("fine_cuda_graph", False),
                                      skip_fine_fpn=cfg.get("fine_skip_fpn", False))
        done.append("query_cache" + (" + cuda_graph" if chain.match.cuda_graph else ""))
        if chain.match._prefix is not None:
            done.append("skip_fine_fpn")
    vt = int(cfg.get("fine_verify_threads", 1) or 1)
    if vt > 1:
        chain.cfg["verify_threads"] = vt
        done.append(f"verify_threads={vt}")
    if cfg.get("fine_ransac_thread", False):
        chain.mm = MatcherModule(chain.mm, threaded_match_candidate(chain.mm, chain.me))
        done.append("ransac_thread")
    if done:
        log("fine speed: " + ", ".join(done))
    return done


def load_minima(repo, fp16=True, query_cache=True, fused_match=False, cuda_graph=False):
    """For the benches and checks: MINIMA-LoFTR loaded the way FineChain loads it (fine_bs scripts/match_minima.py load_matcher, under fp16
    autocast on CUDA), plus the chosen speed options. -> (qc, tc) -> (query points, crop points, confidence), and match_edm (for paste / views)."""
    import os
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for p in (root / "fine_bs" / "scripts", root / "fine_bs"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import match_edm as me
    import match_minima as mm
    import torch
    cwd = os.getcwd()
    try:
        match = mm.load_matcher(str(repo), "loftr", 0.2)
    finally:
        os.chdir(cwd)
    if fp16 and torch.cuda.is_available():
        mm.autocast_fp16(match)
    if fused_match:
        from nadirx.fused_match import install as fused
        fused(match.__self__.model.coarse_matching)
    m = QueryCacheMinima(match, fp16, cuda_graph) if query_cache else match
    return (lambda qc, tc: mm.minima_pairs(m, qc, tc, "loftr")), me
