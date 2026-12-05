import collections
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class QueryCacheMinima:

    def __init__(self, match):
        import torch
        self.torch, self.orig = torch, match
        self.wrapper = match.__self__
        self.model, self.dev = self.wrapper.model, self.wrapper.device
        self.fp16 = str(self.dev).startswith("cuda")
        self._qkey = self._qobj = self._qfeat = None
        self.bb_fold = True
        self._prefix = self._coarse_prefix()
        self.tr_query_cache = self._tr_cacheable()
        self._trkey = self._trval = None

    def _coarse_prefix(self):
        from third_party.LoFTR_minima.src.loftr.backbone.resnet_fpn import ResNetFPN_8_2
        import swap_bb

        backbone = self.model.backbone
        swapped = type(backbone) is swap_bb.SwapBB
        resnet = backbone.resnet if swapped else backbone
        if type(resnet) is not ResNetFPN_8_2 or resnet.training:
            return None

        folded = self._folded(resnet)
        if folded is not None:
            def features_folded(img):
                coarse = folded(img)
                if swapped and not swap_bb.BYPASS:
                    coarse = backbone.adapter(coarse.float()).to(coarse.dtype)
                return coarse
            return features_folded
        self.bb_fold = False

        def features(img):
            x = resnet.relu(resnet.bn1(resnet.conv1(img)))
            x = resnet.layer3(resnet.layer2(resnet.layer1(x)))
            coarse = resnet.layer3_outconv(x)
            if swapped and not swap_bb.BYPASS:
                coarse = backbone.adapter(coarse.float()).to(coarse.dtype)
            return coarse

        return features

    def _folded(self, resnet):
        torch = self.torch
        nn = torch.nn
        F = nn.functional

        def fold(conv, bn):
            if not isinstance(conv, nn.Conv2d) or not isinstance(bn, nn.BatchNorm2d) or bn.training or not bn.track_running_stats:
                raise TypeError("not conv + eval BatchNorm")
            w = conv.weight.detach().float()
            g = bn.weight.detach().float() if bn.affine else torch.ones_like(bn.running_var)
            b = bn.bias.detach().float() if bn.affine else torch.zeros_like(bn.running_var)
            k = g / torch.sqrt(bn.running_var.float() + bn.eps)
            bias = b - bn.running_mean.float() * k + (conv.bias.detach().float() * k if conv.bias is not None else 0)
            out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups, True,
                            device=w.device)
            out.weight.data = (w * k[:, None, None, None])
            out.bias.data = bias
            return out

        try:
            mods = nn.ModuleList()
            plan = []
            mods.append(fold(resnet.conv1, resnet.bn1))
            for layer in (resnet.layer1, resnet.layer2, resnet.layer3):
                for blk in layer:
                    ds = blk.downsample
                    i = len(mods)
                    mods.append(fold(blk.conv1, blk.bn1))
                    mods.append(fold(blk.conv2, blk.bn2))
                    if ds is not None:
                        if len(ds) != 2:
                            raise TypeError("downsample")
                        mods.append(fold(ds[0], ds[1]))
                    plan.append((i, i + 1, i + 2 if ds is not None else None))
            oc = resnet.layer3_outconv
            if not isinstance(oc, nn.Conv2d):
                raise TypeError("layer3_outconv")
            mods.append(oc)
        except (TypeError, AttributeError):
            return None
        half = self.fp16
        mods = mods.to(memory_format=torch.channels_last)
        if half:
            mods = mods.half()
        mods.eval()
        for prm in mods.parameters():
            prm.requires_grad_(False)
        self._folded_mods = mods

        def run(img):
            x = img.half() if half else img
            x = x.contiguous(memory_format=torch.channels_last)
            x = F.relu(mods[0](x), inplace=True)
            for c1, c2, d in plan:
                y = F.relu(mods[c1](x), inplace=True)
                y = mods[c2](y)
                x = F.relu((mods[d](x) if d is not None else x) + y, inplace=True)
            return mods[-1](x).contiguous()
        return run

    def _tr_cacheable(self):
        tr = getattr(self.model, "loftr_coarse", None)
        names = list(getattr(tr, "layer_names", []) or [])
        return (tr is not None and "forward" not in tr.__dict__ and len(names) == len(getattr(tr, "layers", [])) and names[:1] == ["self"]
                and set(names) <= {"self", "cross"})

    def _coarse_tr(self, c0, c1):
        from einops import rearrange
        m = self.model
        tr = m.loftr_coarse
        if self._trkey is not c0:
            a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
            self._trval = tr.layers[0](a, a, None, None)
            self._trkey = c0
        feat0 = self._trval
        b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
        feat1 = tr.layers[0](b, b, None, None)
        for layer, name in zip(list(tr.layers)[1:], tr.layer_names[1:]):
            if name == "self":
                feat0 = layer(feat0, feat0, None, None)
                feat1 = layer(feat1, feat1, None, None)
            else:
                feat0 = layer(feat0, feat1, None, None)
                feat1 = layer(feat1, feat0, None, None)
        return feat0, feat1

    def _cnn(self, img):
        return self.model.backbone(img)

    def _direct(self, a):
        w = self.wrapper
        h, wd = a.shape[:2]
        return a.ndim == 2 and not w.padding and (w.df is None or (h % w.df == 0 and wd % w.df == 0))

    def _image(self, a):
        return self.torch.from_numpy(np.ascontiguousarray(a))[None, None].to(self.dev).float() / 255.0

    def reset_query(self):
        self._qkey = self._qobj = self._qfeat = None
        self._trkey = self._trval = None

    def _query(self, qc, prefix=None):
        needs_fine = prefix is None and self._qfeat is not None and self._qfeat[1] is None
        if needs_fine or (self._qobj is not qc and (self._qkey is None or self._qkey.shape != qc.shape or not np.array_equal(self._qkey, qc))):
            x = self._image(qc)
            self._qfeat = (prefix(x), None) if prefix is not None else self._cnn(x)
            self._qkey = np.array(qc, copy=True)
        self._qobj = qc
        return self._qfeat

    def __call__(self, qc, tc):
        direct = self._direct(qc) and self._direct(tc) and qc.shape == tc.shape
        if not direct:
            return self.orig(qc, tc)
        torch, m = self.torch, self.model
        from einops import rearrange
        prefix = self._prefix
        with torch.no_grad():
            t = self._image(tc)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                c0, f0 = self._query(qc, prefix)
                c1, f1 = (prefix(t), None) if prefix is not None else self._cnn(t)
                hw = t.shape[2:]
                data = dict(bs=1, hw0_i=hw, hw1_i=hw, hw0_c=c0.shape[2:], hw1_c=c1.shape[2:])
                if f0 is not None and f1 is not None:
                    data.update(hw0_f=f0.shape[2:], hw1_f=f1.shape[2:])
                if self.tr_query_cache:
                    a, b = self._coarse_tr(c0, c1)
                else:
                    a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
                    b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
                    a, b = m.loftr_coarse(a, b, None, None)
                m.coarse_matching(a, b, data, mask_c0=None, mask_c1=None)
                one = np.ones(2, dtype=np.float64)
                return dict(mkpts0=data["mkpts0_c"].float().cpu().numpy() * one, mkpts1=data["mkpts1_c"].float().cpu().numpy() * one,
                            mconf=data["mconf"].float().cpu().numpy())


class MatcherModule:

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
    workers = ThreadPoolExecutor(1, thread_name_prefix="ransac")

    def match_candidate(match, method, qimg, timg, early_exit=0, policy="grid"):
        best, nwin = dict(me.NO_MATCH), 0
        pending = collections.deque()

        def one(m, v):
            mk0, mk1, conf = m
            return me.fit(mk0 * v[2] + v[3], mk1 * v[4] + v[5], conf, qimg.shape, timg.shape)

        def take(everything):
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

        for v in me.views(qimg, timg):
            pending.append(workers.submit(one, mm.minima_pairs(match, v[0], v[1], method), v))
            if take(False):
                return best, nwin
        take(True)
        return best, nwin

    match_candidate.workers = workers
    return match_candidate


def install(chain, cfg, log=print):
    from nadirx.fused_match import install as fused
    done = []
    fused(chain.match.__self__.model.coarse_matching)
    done.append("fused_match v2")
    chain.match = QueryCacheMinima(chain.match)
    done.append("query_cache")
    if chain.match._prefix is not None:
        done.append("skip_fine_fpn" + (" + bb_fold" if chain.match.bb_fold else ""))
    if chain.match.tr_query_cache:
        done.append("tr_query_cache")
    chain.cfg["verify_threads"] = int(cfg["fine_verify_threads"])
    done.append(f"verify_threads={chain.cfg['verify_threads']}")
    chain.mm = MatcherModule(chain.mm, threaded_match_candidate(chain.mm, chain.me))
    done.append("ransac_thread")
    log("fine speed: " + ", ".join(done))
    return done
