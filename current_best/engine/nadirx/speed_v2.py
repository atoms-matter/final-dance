import types


def _corr(log):
    from coarse.rankers import dino_tokens as PL
    from coarse.rankers.tokcorr_v2 import MapFFTv2
    orig = PL.MapFFT

    def factory(M, group=8):
        return MapFFTv2(M, group=group)
    factory.orig = orig
    PL.MapFFT = factory
    return "v2_corr=half_bf16"


def _robust_v2():
    from coarse.rankers.dino_tokens import peaks
    from coarse.rankers.tokcorr_v2 import rerank_robust_v2

    def _robust(self, Pc, mk, S, Mc, allow, n, nms):
        ix, iy, _ = peaks(S, allow, nms, self.cfg["top_robust"])
        if not len(ix):
            return None
        rs = rerank_robust_v2(Pc, mk, Mc, iy, ix, n - 1, self.cfg["robust_q"])
        order = rs.argsort(descending=True)
        z = float((rs[order[0]] - rs.mean()) / rs.std().clamp(min=1e-9)) if len(rs) > 1 else 0.0
        return ix[order], iy[order], z
    return _robust


def _rerank(pipe, log):
    f = _robust_v2()
    for name in ("loc_sweep", "loc_rep"):
        loc = getattr(pipe.coarse, name)
        loc._robust = types.MethodType(f, loc)
    return "v2_rerank=fused"


def _cfog(pipe, log):
    from coarse.rankers.cfog_lean_v2 import CfogLean
    cf = pipe.coarse.cf
    pipe.coarse.cf = CfogLean(cf.dev, fused=cf.fused)
    return "v2_cfog=lean_num"


def _loftr(pipe, log):
    from nadirx import loftr_v2
    loftr_v2.install(pipe.fine.match.model)
    return "v2_loftr=fused_layer"


def _verify(pipe, log):
    import sys
    from nadirx.verify_v2 import verify_z_v2
    IE = sys.modules.get("nadir.ir_engine")
    if IE is None:
        from nadir import ir_engine as IE
    orig = IE.verify_z
    dev = getattr(pipe, "dev", "cuda")

    def verify_z(q, gray, H):
        return verify_z_v2(q, gray, H, dev=dev)
    verify_z.orig = orig
    IE.verify_z = verify_z
    return "v2_verify=fused"


def _search(log):
    from nadirx import coarse as NC
    from nadirx import search_v2 as SR
    a0 = NC._at_level

    def at_level(loc, f, scene, st, px, py, level):
        return SR.at_level_v2(loc, f, scene, st, px, py, level)
    at_level.orig = a0
    NC._at_level = at_level
    return "v2_search=exact"


KERNEL_MODULES = ("cuda_ops.v2_tokcorr", "cuda_ops.v2_cfoglean", "cuda_ops.v2_cfogncc", "cuda_ops.v2_loftr", "cuda_ops.v2_verifyz")


def kernel_status(dev, modules=KERNEL_MODULES):
    import importlib
    import torch
    out = {}
    if not str(dev).startswith("cuda") or not torch.cuda.is_available():
        return {m: "no cuda" for m in modules}
    d = torch.device("cuda", torch.cuda.current_device()) if str(dev) == "cuda" else torch.device(dev)
    for name in modules:
        try:
            mod = importlib.import_module(name)
            if mod.ops(d) is not None:
                out[name] = "ok"
            else:
                e = getattr(mod, "_state", {}).get("cuda_err", {}).get(d.index if d.index is not None else 0)
                out[name] = f"error: {type(e).__name__}: {e}" if e is not None else "error: ops() returned None"
        except Exception as e:
            out[name] = f"error: {type(e).__name__}: {e}"
    return out


def install(pipe, log=print):
    done, failed = [], []     # audit 5 Dec: what did not switch on is kept (pipe.speed_v2_failed, one log line, every frame's debug)
    for name, fn in (("corr", lambda: _corr(log)), ("search", lambda: _search(log)), ("rerank", lambda: _rerank(pipe, log)),
                     ("cfog", lambda: _cfog(pipe, log)), ("loftr", lambda: _loftr(pipe, log)), ("verify", lambda: _verify(pipe, log))):
        try:
            done.append(fn())
        except Exception as e:
            log(f"speed_v2 {name}: not switched on ({type(e).__name__}: {e}); keeping the current code")
            failed.append(f"{name}: {type(e).__name__}: {e}"[:200])
    if done:
        log("speed_v2: " + ", ".join(done))
    st = kernel_status(getattr(pipe, "dev", "cuda"))
    pipe.speed_v2_kernels = st
    for m, s in st.items():
        log(f"speed_v2 kernels {m}: {s}" + ("" if s == "ok" else " -> that stage runs its torch fallback"))
    pipe.speed_v2_failed = failed + [f"kernel {m}: {s}"[:200] for m, s in st.items() if s not in ("ok", "no cuda")]
    if pipe.speed_v2_failed:
        log("SPEED_V2 FAILED (results may differ from the measured setup): " + " | ".join(pipe.speed_v2_failed))
    return done
