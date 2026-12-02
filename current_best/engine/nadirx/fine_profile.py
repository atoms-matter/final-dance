"""Where the fine stage's time goes, per part, on the real board. Off unless FINE_PROFILE=1 (set it in an arm's "env").

install(chain, log) wraps, with a CUDA sync before and after each call so the GPU time lands in the right part:
  match      QueryCacheMinima.__call__  one window pair, everything below plus the copy back to the CPU
  backbone   QueryCacheMinima._cnn      the CNN on a window (the query's is cached per canvas)
  query      QueryCacheMinima._query    the query canvas (CNN only on a new canvas)
  coarse_tr  model.loftr_coarse         position encoding is outside; the 4 self + cross layers on 60 x 80 coarse maps
  coarse_mt  model.coarse_matching      dual softmax + mutual nearest neighbours
  fit        match_minima.me.fit        RANSAC homography on the CPU
  pairs      match_minima.minima_pairs  the matcher call as match_candidate makes it
  views      me.views                   cutting / resizing the map windows (timed per window, inside the generator)
  homog      ir_engine.homography_ok    the homography sanity check per window
  gate       Engine.gate_ok             the candidate gate per window
  result     Engine.result              building the answer dict of a candidate (positions)
  verify     ir_engine.verify_z         photometric verify of a placement (CPU)
The syncs slow the GPU path a little, so the totals are an upper bound; the shares are what matter. A summary line "FINE_PROFILE" is written to
the log every `every` windows and at exit: calls, total s, mean ms per call, share of match + fit.
"""
import atexit
import os
import sys
import time

T = {}


def _wrap(obj, name, key, sync):
    f = getattr(obj, name, None)
    if f is None or getattr(f, "_fine_profile", False):
        return False

    def w(*a, **k):
        sync()
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            sync()
            c = T.setdefault(key, [0, 0.0])
            c[0] += 1
            c[1] += time.perf_counter() - t
    w._fine_profile = True
    setattr(obj, name, w)
    return True


def summary():
    base = (T.get("match", [0, 0.0])[1] + T.get("fit", [0, 0.0])[1]) or 1e-9
    parts = []
    for k in ("match", "backbone", "query", "coarse_tr", "coarse_mt", "fit", "pairs", "views", "homog", "gate", "result", "verify"):
        if k in T:
            n, s = T[k]
            parts.append(f"{k} n={n} {s:.1f}s {1000 * s / max(n, 1):.0f}ms {100 * s / base:.0f}%")
    return "FINE_PROFILE " + " | ".join(parts)


def install(chain, log=print, every=40):
    if not os.environ.get("FINE_PROFILE"):
        return []
    import torch
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    done = []
    m = getattr(chain, "match", None)
    if m is not None and hasattr(m, "_cnn"):
        done += [k for k, n in (("backbone", "_cnn"), ("query", "_query")) if _wrap(m, n, k, sync)]
        cls = type(m)
        if not getattr(cls.__call__, "_fine_profile", False):        # __call__ is looked up on the class
            orig = cls.__call__

            def call(self, *a, **k):
                sync()
                t = time.perf_counter()
                try:
                    return orig(self, *a, **k)
                finally:
                    sync()
                    c = T.setdefault("match", [0, 0.0])
                    c[0] += 1
                    c[1] += time.perf_counter() - t
                    if c[0] % every == 0:
                        log(summary())
            call._fine_profile = True
            cls.__call__ = call
            done.append("match")
        model = getattr(m, "model", None)
        if model is not None:
            if _wrap(model.loftr_coarse, "forward", "coarse_tr", sync):
                done.append("coarse_tr")
            if _wrap(model.coarse_matching, "forward", "coarse_mt", sync):
                done.append("coarse_mt")
    mm = sys.modules.get("match_minima") or getattr(chain, "mm", None)
    if mm is not None:
        me = getattr(mm, "me", None)
        if me is not None and _wrap(me, "fit", "fit", lambda: None):
            done.append("fit")
        if _wrap(mm, "minima_pairs", "pairs", sync):
            done.append("pairs")
    IE = sys.modules.get("nadir.ir_engine")
    if IE is not None:
        for k, n in (("homog", "homography_ok"), ("verify", "verify_z")):
            if _wrap(IE, n, k, lambda: None):
                done.append(k)
        eng = type(chain)
        for k, n in (("gate", "gate_ok"), ("result", "result")):
            if _wrap(eng, n, k, lambda: None):
                done.append(k)
    if mm is not None and getattr(mm, "me", None) is not None and not getattr(mm.me.views, "_fine_profile", False):
        orig_views = mm.me.views

        def views(*a, **k):
            it = iter(orig_views(*a, **k))
            while True:
                t = time.perf_counter()
                try:
                    v = next(it)
                except StopIteration:
                    c = T.setdefault("views", [0, 0.0]); c[1] += time.perf_counter() - t
                    return
                c = T.setdefault("views", [0, 0.0]); c[0] += 1; c[1] += time.perf_counter() - t
                yield v
        views._fine_profile = True
        mm.me.views = views
        done.append("views")
    atexit.register(lambda: print(summary(), file=sys.stderr, flush=True))
    try:
        from coarse.rankers import dino_tokens as PL
        log(f"fine_profile: PCA dims {PL.DEFAULTS['dims']}")      # the run's own record of the token size
    except Exception:
        pass
    log("fine_profile: " + ", ".join(done))
    return done
