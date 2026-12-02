"""Whole-pipeline profile on the board: where every frame's time goes, part by part. Off unless PIPE_PROFILE=1 (set it in an arm's "env").

Installed by nadirx/speed_v2.install after every speed_v2 version, so it wraps what actually runs. Each wrapped call is timed with a CUDA sync
before and after (GPU time lands in the right part; the syncs add a little overhead, so read shares, not absolute totals). Parts nest: e.g.
coarse > token_level > embed > dino, and coarse > cfog > cfog.<section>.

  coarse          Coarse.locate                      whole coarse stage of a frame
  crop / crop_load Coarse._crop / load_crop          token store read for one level (load_crop = the int8 chunks -> GPU)
  token_level     Locator.locate                     the token search at one level (all of it)
  embed           Locator._embed                     photo canvases -> DINO tokens (canvas building + DINO)
  dino            Dino.__call__                      the DINOv2 forward passes
  mapfft_build    MapFFT(...)                        map FFT spectra (with fft_cache: once per crop)
  corr            MapFFT.__call__ / .many            the FFT correlation passes (all versions)
  robust          Locator._robust                    peaks + robust re-rank of the best spots
  cfog            Coarse.cf.locate                   CFOG + structural; with the lean version also cfog.<section> (its own synced timers)
  fallback86      Coarse.search86                    the 86-version search after the fine stage
  fine.*          nadirx/fine_profile.py             backbone / coarse_tr / coarse_mt / fit per window (FINE_PROFILE is switched on too)
  frame           Pipeline.run                       the whole frame

Output, to stderr (the run's stderr.log): one line "PIPE_FRAME {json}" per frame (seconds per part for that frame) and "PIPE_PROFILE {json}"
at exit (calls, total s, mean ms per part); with PIPE_PROFILE_OUT=<path> the totals and per-frame rows are also written there as JSON.

TORCH_TRACE="2,5" (frame numbers, from 1): those frames also run under torch.profiler (CPU + CUDA kernels) and are exported as Chrome trace JSON
to TRACE_DIR (default /out) as trace_frame<k>.json: open in https://ui.perfetto.dev or chrome://tracing. Needs CUPTI in the image; if the
profiler cannot start, the frame runs without it and a line says why.
NVTX ranges named after the parts are pushed around every wrapped call, so an `nsys profile -t cuda,nvtx` run shows the stages on its timeline.

PROFILE_FRAMES="1-20" (window mode, for a full scored run): only those frames are profiled. Outside the window every wrapper passes straight
through (no sync, no timing, no NVTX), so the other frames run at full speed and their scores stay clean. In window mode the fine parts are
timed here (fine.backbone / fine.coarse_tr / fine.coarse_mt / fine.fit, NVTX-labelled) instead of by fine_profile (whose syncs would hit
every frame), and cudaProfilerStart / Stop are called at the window's edges, so `nsys profile --capture-range=cudaProfilerApi
--capture-range-end=stop` records only the window (tools/orin/profile_run.sh with NSYS_RANGE=1).
"""
import atexit
import collections
import json
import os
import sys
import time

T = collections.defaultdict(lambda: [0, 0.0])
FRAMES = []
_state = dict(frame=0, log=print, active=True)


def _sync_fn():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except Exception:
        pass
    return lambda: None


def _nvtx():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop
    except Exception:
        pass
    return (lambda n: None), (lambda: None)


def _wrap(owner, name, key, sync, instance=False):
    """Wrap owner.name (a module function, class method or instance attribute). Keeps the callable's attributes (e.g. .orig)."""
    f = getattr(owner, name, None)
    if f is None or getattr(f, "_pipe_profile", False):
        return False
    push, pop = _nvtx()

    def w(*a, **k):
        if not _state["active"]:
            return f(*a, **k)
        sync()
        push(key)
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            sync()
            pop()
            c = T[key]
            c[0] += 1
            c[1] += time.perf_counter() - t
    try:
        w.__dict__.update(getattr(f, "__dict__", {}))
    except Exception:
        pass
    w._pipe_profile = True
    w.__wrapped__ = f
    setattr(owner, name, w)
    return True


def _snapshot():
    return {k: v[1] for k, v in T.items()}


def summary():
    return {k: dict(calls=v[0], s=round(v[1], 3), ms=round(1000 * v[1] / max(v[0], 1), 1)) for k, v in sorted(T.items(), key=lambda kv: -kv[1][1])}


def _write():
    out = os.environ.get("PIPE_PROFILE_OUT")
    tot = summary()
    try:
        from nadirx import fine_profile as FP
        tot.update({f"fine.{k}": dict(calls=v[0], s=round(v[1], 3), ms=round(1000 * v[1] / max(v[0], 1), 1)) for k, v in FP.T.items()})
    except Exception:
        pass
    print("PIPE_PROFILE " + json.dumps(tot), file=sys.stderr, flush=True)
    if out:
        try:
            json.dump(dict(totals=tot, frames=FRAMES), open(out, "w"), indent=1)
        except Exception as e:
            print(f"pipe_profile: could not write {out}: {e}", file=sys.stderr, flush=True)


def _trace_frames():
    s = os.environ.get("TORCH_TRACE", "")
    return {int(x) for x in s.replace(" ", "").split(",") if x.isdigit()}


def install(pipe, log=print):
    if not os.environ.get("PIPE_PROFILE"):
        return []
    os.environ.setdefault("FINE_PROFILE", "1")
    _state["log"] = log
    sync = _sync_fn()
    done = []
    from nadirx import coarse as NC
    from coarse.rankers import dino_tokens as PL
    co = getattr(pipe, "coarse", None)
    classes = [c for c in (getattr(PL, "MapFFT", None),) if isinstance(c, type)]     # before PL.MapFFT itself is wrapped below
    for owner, name, key in ((NC, "load_crop", "crop_load"), (NC.Coarse, "_crop", "crop"), (NC.Coarse, "locate", "coarse"),
                             (NC.Coarse, "search86", "fallback86"), (PL.Locator, "locate", "token_level"), (PL.Locator, "_embed", "embed"),
                             (PL.Locator, "_robust", "robust"), (PL.Dino, "__call__", "dino"), (PL, "MapFFT", "mapfft_build")):
        if _wrap(owner, name, key, sync):
            done.append(key)
    # the correlation passes: whichever MapFFT class is live (stock, or speed_v2's MapFFTv2 behind a factory)
    try:
        from coarse.rankers import tokcorr_v2 as TV2
        classes.append(TV2.MapFFTv2)
    except Exception:
        pass
    for cls in classes:
        for m in ("__call__", "many"):
            if _wrap(cls, m, "corr", sync):
                done.append(f"corr:{cls.__name__}.{m}")
    # speed_v2's fused re-rank is a per-instance _robust override on the locators
    if co is not None:
        for ln in ("loc_sweep", "loc_rep", "loc86"):
            loc = getattr(co, ln, None)
            if loc is not None and "_robust" in loc.__dict__ and _wrap(loc, "_robust", "robust", sync):
                done.append(f"robust:{ln}")
        cf = getattr(co, "cf", None)
        if cf is not None:
            if hasattr(cf, "profile"):
                cf.profile = True           # CfogLean: its own section timers, device-synchronised
            if _wrap(cf, "locate", "cfog", sync):
                timed = cf.locate

                def with_sections(*a, **k):
                    r = timed(*a, **k)
                    for sec, v in (getattr(cf, "timings", None) or {}).items():
                        if not sec.startswith("_"):
                            c = T[f"cfog.{sec}"]
                            c[0] += 1
                            c[1] += float(v)
                    return r
                with_sections._pipe_profile = True
                cf.locate = with_sections
                done.append("cfog")
    # fine stage: per-window parts (window mode: here, gated; otherwise fine_profile, every frame)
    win = _window()
    if getattr(pipe, "fine", None) is not None:
        if win is not None:
            ch = pipe.fine
            m = getattr(ch, "match", None)
            if m is not None and hasattr(m, "_cnn"):
                if _wrap(m, "_cnn", "fine.backbone", sync):
                    done.append("fine.backbone")
                model = getattr(m, "model", None)
                if model is not None:
                    if _wrap(model.loftr_coarse, "forward", "fine.coarse_tr", sync):
                        done.append("fine.coarse_tr")
                    if _wrap(model.coarse_matching, "forward", "fine.coarse_mt", sync):
                        done.append("fine.coarse_mt")
                if _wrap(type(m), "__call__", "fine.window", sync):
                    done.append("fine.window")
            mm = sys.modules.get("match_minima") or getattr(ch, "mm", None)
            me = getattr(mm, "me", None) if mm is not None else None
            if me is not None and _wrap(me, "fit", "fine.fit", lambda: None):
                done.append("fine.fit")
        else:
            try:
                from nadirx import fine_profile as FP
                FP.install(pipe.fine, log)
                done.append("fine")
            except Exception as e:
                log(f"pipe_profile: fine part off ({type(e).__name__}: {e})")
    # the whole frame, per-frame rows and the optional torch.profiler traces
    cls = type(pipe)
    if hasattr(cls, "run") and not getattr(cls.run, "_pipe_profile", False):
        orig = cls.run
        trace = _trace_frames()
        tdir = os.environ.get("TRACE_DIR", "/out")

        def run(self, *a, **k):
            _state["frame"] += 1
            i = _state["frame"]
            if win is not None:
                _state["active"] = i in win
                if i == min(win):
                    log(f"pipe_profile: window starts at frame {i}" + (" (cudaProfilerStart)" if _cuda_profiler(True) else ""))
                if not _state["active"]:
                    if i == max(win) + 1:
                        log(f"pipe_profile: window ended before frame {i}" + (" (cudaProfilerStop)" if _cuda_profiler(False) else ""))
                    return orig(self, *a, **k)
            before = _snapshot()
            try:
                from nadirx import fine_profile as FP
                fb = {k: v[1] for k, v in FP.T.items()}
            except Exception:
                FP, fb = None, {}
            prof = None
            if i in trace:
                try:
                    import torch
                    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
                    prof.__enter__()
                except Exception as e:
                    prof = None
                    log(f"pipe_profile: torch.profiler off for frame {i} ({type(e).__name__}: {e})")
            sync()
            t = time.perf_counter()
            try:
                return orig(self, *a, **k)
            finally:
                sync()
                dt = time.perf_counter() - t
                c = T["frame"]
                c[0] += 1
                c[1] += dt
                if prof is not None:
                    try:
                        prof.__exit__(None, None, None)
                        p = os.path.join(tdir, f"trace_frame{i}.json")
                        prof.export_chrome_trace(p)
                        log(f"pipe_profile: trace of frame {i} -> {p}")
                    except Exception as e:
                        log(f"pipe_profile: trace export failed for frame {i} ({type(e).__name__}: {e})")
                now = _snapshot()
                row = {k: round(now.get(k, 0.0) - before.get(k, 0.0), 3) for k in now if now.get(k, 0.0) - before.get(k, 0.0) > 0}
                if FP is not None:
                    row.update({f"fine.{k}": round(v[1] - fb.get(k, 0.0), 3) for k, v in FP.T.items() if v[1] - fb.get(k, 0.0) > 0})
                row["_frame"] = i
                FRAMES.append(row)
                print("PIPE_FRAME " + json.dumps(row), file=sys.stderr, flush=True)
        run._pipe_profile = True
        cls.run = run
        done.append("frame")
    atexit.register(_write)
    log("pipe_profile: " + ", ".join(done))
    return done


def _window():
    """PROFILE_FRAMES "a-b" or "a,b,c" -> set of frame numbers (from 1), or None (profile every frame)."""
    v = os.environ.get("PROFILE_FRAMES", "").replace(" ", "")
    if not v:
        return None
    out = set()
    for part in v.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.add(int(part))
    return out


def _cuda_profiler(on):
    try:
        import torch
        rt = torch.cuda.cudart()
        (rt.cudaProfilerStart if on else rt.cudaProfilerStop)()
        return True
    except Exception:
        return False
