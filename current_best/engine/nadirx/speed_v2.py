"""speed_v2: switch the new versions of each stage on from the config, at start-up, without editing the stage code.

Every key defaults to the current behaviour (nadirx/config.py, "speed_v2" block), so with the defaults install() changes nothing.
Docs per package: docs/speed_v2/<package>.md. Benchmarks: bench/v2_all.py. What each version is and whether it is exact:
the VERSIONS table of its module (printed by `python -m nadirx.speed_v2`).

Keys and modules:
  v2_corr     token-search correlation   coarse/rankers/tokcorr_v2.py MapFFTv2      bmm (today) | planar | planar3m | planar_tf32 | half | half_bf16
  v2_rerank   token-search re-rank       coarse/rankers/tokcorr_v2.py rerank_robust_v2  torch (today) | fused
  v2_cfog     CFOG + structural ranker   coarse/rankers/cfog_approx_v2.py locate_v2  orig (today) | ssd | ssd_zm | cascade | cascade_shared
              (and coarse/rankers/cfog_lean_v2.py CfogLean when present: lean | lean_rank | lean_num | lean_stride)
  v2_cfog_opts  dict of options passed to the CFOG version (e.g. {"K": 32})
  v2_loftr    MINIMA-LoFTR transformer   nadirx/loftr_v2.py install                 orig (today) | fused_attn | fused_layer | fused_fine | all
  v2_verify   fine verify_z              nadirx/verify_v2.py verify_z_v2             cpu (today) | torch | fused
  v2_search   token search per level + fallback  nadirx/search_v2.py at_level_v2 / search_stoppable_v2   orig (today) | exact
  v2_dino     token-search DINO          coarse/rankers/dino_v2.py DinoV2            orig (today) | trim (dense calls only: drop_blank keeps its sparse path)
  v2_fine     fine chain windows         nadirx/fine_v2.py install                   orig (today) | exact | order | cut | slack | crop_trunk | schedule
              (or a dict of fine_v2 options, see fine_v2.PRESETS)

install() returns a list of what it switched on (logged), and never raises: a version that cannot be set up logs the reason and the
stage keeps its current code. audit 5 Dec: what failed is also kept (pipe.speed_v2_failed, one "SPEED_V2 FAILED" log line, and every frame's
debug), since some versions change results; and a failed v2_corr makes v2_search use bmm too (it used to pass the failed v2_corr on, so
every frame raised).
"""
import types

KEYS = dict(v2_corr="bmm", v2_rerank="torch", v2_cfog="orig", v2_cfog_opts=None, v2_loftr="orig", v2_verify="cpu", v2_fine="orig", v2_search="orig", v2_dino="orig")


def _corr(cfg, log):
    impl = cfg.get("v2_corr", "bmm")
    if impl == "bmm":
        return None
    from coarse.rankers import dino_tokens as PL
    from coarse.rankers.tokcorr_v2 import MapFFTv2, VERSIONS
    assert impl in VERSIONS, f"v2_corr {impl!r} not in {sorted(VERSIONS)}"
    orig = PL.MapFFT

    def factory(M, cache=True, group=8):     # same positional signature as MapFFT(M, cache, group); both call sites read PL.MapFFT at call time
        return MapFFTv2(M, impl=impl, cache=cache, group=group)
    factory.orig = orig
    PL.MapFFT = factory
    return f"v2_corr={impl}"


def _robust_v2(impl):
    import torch
    from coarse.rankers.dino_tokens import peaks
    from coarse.rankers.tokcorr_v2 import rerank_robust_v2

    def _robust(self, Pc, mk, S, Mc, allow, n, nms):
        """Locator._robust with the re-rank scores from rerank_robust_v2 (same scores as windows_at + rerank_robust; the kernel never builds
        the (spots, C, n, n) window tensor)."""
        ix, iy, _ = peaks(S, allow, nms, self.cfg["top_robust"])
        if not len(ix):
            return None
        rs = rerank_robust_v2(Pc, mk, Mc, iy, ix, n - 1, self.cfg["robust_q"], impl=impl)
        order = rs.argsort(descending=True)
        z = float((rs[order[0]] - rs.mean()) / rs.std().clamp(min=1e-9)) if len(rs) > 1 else 0.0
        return ix[order], iy[order], z
    return _robust


def _rerank(pipe, cfg, log):
    impl = cfg.get("v2_rerank", "torch")
    if impl == "torch":
        return None
    f = _robust_v2(impl)
    for name in ("loc_sweep", "loc_rep"):
        loc = getattr(pipe.coarse, name, None)
        if loc is not None:
            loc._robust = types.MethodType(f, loc)
    return f"v2_rerank={impl}"


class _CfogProxy:
    """Hands locate_v2 the original Cfog (its own locate kept) while the instance's locate is replaced."""

    def __init__(self, cf, locate):
        self._cf, self.locate = cf, locate

    def __getattr__(self, k):
        return getattr(self._cf, k)


def _cfog(pipe, cfg, log):
    impl = cfg.get("v2_cfog", "orig")
    if impl == "orig":
        return None
    opts = dict(cfg.get("v2_cfog_opts") or {})
    cf = pipe.coarse.cf
    if impl.startswith("lean"):
        from coarse.rankers.cfog_lean_v2 import CfogLean
        pipe.coarse.cf = CfogLean(cf.dev, fused=cf.fused, impl=impl, **opts)
        return f"v2_cfog={impl}"
    from coarse.rankers.cfog_approx_v2 import VERSIONS, locate_v2
    assert impl in VERSIONS, f"v2_cfog {impl!r} not in {sorted(VERSIONS)}"
    proxy = _CfogProxy(cf, cf.locate)
    cf.locate = lambda f, scene, folder, px, py, err_cfg=None, dyaw=0.0, dscale=1.0: locate_v2(proxy, f, scene, folder, px, py, err_cfg, dyaw, dscale, impl=impl, **opts)
    return f"v2_cfog={impl}"


def _loftr_model(chain):
    m = getattr(chain, "match", None)
    model = getattr(m, "model", None)
    if model is None and hasattr(m, "__self__"):
        model = getattr(m.__self__, "model", None)
    if model is None and hasattr(m, "orig"):
        model = getattr(getattr(m.orig, "__self__", None), "model", None)
    return model


def _loftr(pipe, cfg, log):
    impl = cfg.get("v2_loftr", "orig")
    if impl == "orig":
        return None
    from nadirx import loftr_v2
    model = _loftr_model(pipe.fine)
    if model is None:
        raise RuntimeError("no MINIMA LoFTR model found on the fine chain")
    pipe._loftr_v2 = loftr_v2.install(model, impl)      # before the first frame, so CUDA graphs (fine_cuda_graph) capture the patched forward
    return f"v2_loftr={impl}"


def _verify(pipe, cfg, log):
    impl = cfg.get("v2_verify", "cpu")
    if impl == "cpu":
        return None
    import sys
    from nadirx.verify_v2 import VERSIONS, verify_z_v2
    assert impl in VERSIONS, f"v2_verify {impl!r} not in {sorted(VERSIONS)}"
    IE = sys.modules.get("nadir.ir_engine")
    if IE is None:
        from nadir import ir_engine as IE      # fine_bs is on sys.path once nadirx.fine has been imported
    orig = IE.verify_z
    dev = getattr(pipe, "dev", "cuda")

    def verify_z(q, gray, H):
        return verify_z_v2(q, gray, H, impl=impl, dev=dev)
    verify_z.orig = orig
    IE.verify_z = verify_z           # ir_engine calls verify_z by its module-global name
    return f"v2_verify={impl}"


def _search(cfg, log):
    impl = cfg.get("v2_search", "orig")
    if impl == "orig":
        return None
    from nadirx import coarse as NC
    from nadirx import search_v2 as SR
    assert impl in SR.VERSIONS, f"v2_search {impl!r} not in {sorted(SR.VERSIONS)}"
    a0, s0 = getattr(NC._at_level, "orig", NC._at_level), getattr(NC._search_stoppable, "orig", NC._search_stoppable)
    fft = cfg.get("v2_corr") if cfg.get("v2_corr", "bmm") != "bmm" else None

    def at_level(loc, f, scene, st, px, py, err_cfg, level):
        return SR.at_level_v2(loc, f, scene, st, px, py, err_cfg, level, impl=impl, **({"fft_impl": fft} if fft else {}))

    def search_stoppable(loc, f, scene, st, px, py, err_cfg, level, remaining, margin=0.3):
        return SR.search_stoppable_v2(loc, f, scene, st, px, py, err_cfg, level, remaining, margin, impl=impl, **({"fft_impl": fft} if fft else {}))
    at_level.orig, search_stoppable.orig = a0, s0
    NC._at_level, NC._search_stoppable = at_level, search_stoppable     # Coarse.locate / search86 call them by module-global name
    return f"v2_search={impl}"


class _DinoSwitch:
    """The token search's Dino with the dense calls through DinoV2(impl); calls with a `valid` mask (drop_blank, the sparse path) keep
    Dino.sparse unchanged, so the switch never changes what drop_blank computes. Everything else (trunk, prep, cell, ...) is the Dino's."""

    def __init__(self, dino, v2):
        self._dino, self._v2 = dino, v2

    def __call__(self, x, valid=None, ring=0):
        return self._dino(x, valid, ring) if valid is not None else self._v2(x)

    def __getattr__(self, k):
        return getattr(self._dino, k)


def _dino(pipe, cfg, log):
    impl = cfg.get("v2_dino", "orig")
    if impl == "orig":
        return None
    from coarse.rankers.dino_v2 import VERSIONS, DinoV2
    assert impl in VERSIONS, f"v2_dino {impl!r} not in {sorted(VERSIONS)}"
    assert impl == "trim", "v2_dino: only trim is wired (trt_explicit needs a TensorRT engine: tools/v2 / docs/speed_v2/dino.md)"
    ext = pipe.coarse.ext
    net = getattr(ext, "tnet", None) or getattr(ext, "net", None)
    need = ("norm1", "attn", "ls1", "norm2", "mlp", "ls2")
    if net is None or not all(hasattr(b, a) for b in getattr(net, "blocks", [None]) for a in need):
        raise RuntimeError("the token network does not have DINOv2's block layout (norm1 / attn / ls1 / norm2 / mlp / ls2), which trim needs")
    sw = _DinoSwitch(ext, DinoV2(ext, impl=impl))
    pipe.coarse.ext = sw
    for name in ("loc_sweep", "loc_rep", "loc86"):
        loc = getattr(pipe.coarse, name, None)
        if loc is not None and getattr(loc, "ext", None) is ext:
            loc.ext = sw
    if cfg.get("drop_blank") is not None:
        log("v2_dino=trim: drop_blank is set, so the token search's photo canvases keep the sparse path; trim applies to dense calls only")
    return f"v2_dino={impl}"


def _fine(pipe, cfg, log):
    spec = cfg.get("v2_fine", "orig")
    if spec in (None, "orig", {}):
        return None
    from nadirx import fine_v2
    done = fine_v2.install(pipe.fine, {"fine_v2": spec}, log)      # after nadirx.fine_speed (already installed by nadirx.fine.make)
    return ", ".join(done) if done else None


KERNEL_MODULES = ("cuda_ops.v2_tokcorr", "cuda_ops.v2_cfoglean", "cuda_ops.v2_cfogncc", "cuda_ops.v2_loftr", "cuda_ops.v2_verifyz")


def needed_kernels(cfg):
    """The custom-kernel modules the enabled versions launch (each falls back to torch when its module cannot be built)."""
    m = []
    if cfg.get("v2_rerank") == "fused":
        m.append("cuda_ops.v2_tokcorr")
    if str(cfg.get("v2_cfog", "orig")).startswith("lean"):
        m.append("cuda_ops.v2_cfoglean")
        if str((cfg.get("v2_cfog_opts") or {}).get("ncc", "full")) != "full":
            m.append("cuda_ops.v2_cfogncc")      # tiled masked NCC (ncc tiled / auto): built at start-up, not inside the first frame
    if cfg.get("v2_loftr", "orig") != "orig":
        m.append("cuda_ops.v2_loftr")
    if cfg.get("v2_verify") == "fused":
        m.append("cuda_ops.v2_verifyz")
    return m


def kernel_status(dev, modules=KERNEL_MODULES):
    """{module: "ok" | "error: ..." | reason}: builds each module's kernels for this device NOW (NVRTC), so a silent torch fallback is visible
    and the compile happens before any CUDA-graph capture or worker thread. Not a CUDA device -> "no cuda" (the CPU shim is test-only)."""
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


def install(pipe, cfg, log=print):
    """Switch on every non-default speed_v2 version for this pipeline. -> list of what was switched on.
    Order: the fine chain's matcher wrapper (v2_fine) before the LoFTR module patches (v2_loftr), which find the model through it."""
    done, failed = [], []
    eff = dict(cfg)      # the settings that really took: a failed v2_corr falls back to bmm for v2_search as well
    for name, fn in (("corr", lambda: _corr(eff, log)), ("search", lambda: _search(eff, log)), ("dino", lambda: _dino(pipe, eff, log)),
                     ("rerank", lambda: _rerank(pipe, eff, log)), ("cfog", lambda: _cfog(pipe, eff, log)),
                     ("fine", lambda: _fine(pipe, eff, log)), ("loftr", lambda: _loftr(pipe, eff, log)), ("verify", lambda: _verify(pipe, eff, log))):
        try:
            r = fn()
            if r:
                done.append(r)
        except Exception as e:       # a version that cannot be set up must never stop serving: keep the current code for that stage
            log(f"speed_v2 {name}: not switched on ({type(e).__name__}: {e}); keeping the current code")
            failed.append(f"{name}: {type(e).__name__}: {e}"[:200])
            if name == "corr":
                eff["v2_corr"] = "bmm"
    if done:
        log("speed_v2: " + ", ".join(done))
    if failed:
        log("SPEED_V2 FAILED (results may differ from the measured arm): " + " | ".join(failed))
    pipe.speed_v2_failed = failed
    mods = needed_kernels(cfg)
    if mods:          # build the kernels at start-up (not inside a CUDA-graph capture, not racing on verify threads) and say which backend runs
        st = kernel_status(getattr(pipe, "dev", "cuda"), mods)
        pipe.speed_v2_kernels = st
        for m, s in st.items():
            log(f"speed_v2 kernels {m}: {s}" + ("" if s == "ok" else " -> that stage runs its torch fallback"))
        pipe.speed_v2_failed = failed + [f"kernel {m}: {s}"[:200] for m, s in st.items() if s != "ok"]
    if __import__("os").environ.get("FINE_PROFILE") and getattr(pipe, "fine", None) is not None:      # where the fine stage's time goes (nadirx/fine_profile.py)
        try:
            from nadirx import fine_profile
            fine_profile.install(pipe.fine, log)
        except Exception as e:
            log(f"fine_profile: off ({type(e).__name__}: {e})")
    if __import__("os").environ.get("PIPE_PROFILE"):      # whole-pipeline profile + optional torch.profiler traces (nadirx/pipe_profile.py)
        try:
            from nadirx import pipe_profile
            pipe_profile.install(pipe, log)
        except Exception as e:
            log(f"pipe_profile: off ({type(e).__name__}: {e})")
    return done


def versions():
    """{key: {version: (exact|changes, description)}} for every package that imports here."""
    out = {}
    for key, mod in (("v2_corr", "coarse.rankers.tokcorr_v2"), ("v2_cfog", "coarse.rankers.cfog_approx_v2"), ("v2_cfog_lean", "coarse.rankers.cfog_lean_v2"),
                     ("v2_loftr", "nadirx.loftr_v2"), ("v2_verify", "nadirx.verify_v2"), ("v2_fine", "nadirx.fine_v2"),
                     ("v2_search", "nadirx.search_v2"), ("v2_dino", "coarse.rankers.dino_v2")):
        try:
            out[key] = __import__(mod, fromlist=["VERSIONS"]).VERSIONS
        except Exception as e:
            out[key] = {"(unavailable)": str(e)}
    return out


if __name__ == "__main__":
    for k, v in versions().items():
        print(k)
        for name, d in v.items():
            print(f"  {name:16s} {d}")
