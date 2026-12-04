"""Benchmark of nadirx/search_v2.py: per photo, for each version, the number of DINO images and calls, correlation passes over the cached map spectra
(and the bytes they read), mask passes, and the wall time; whether the answer equals the baseline.

  python -m bench.v2_search --tiny [--json out.json]     CPU, fake network and a fake 171 x 171 token map: counts are exact, times are only a code-path check
  python -m bench.v2_search --real ...                   GPU, real store / frames: not wired here (needs the pipeline's config); the same `counting` wrapper
                                                         and `rows` take any (loc, f, scene, st, px, py, err_cfg, level) from Coarse._crop / Coarse.locate.
rows(dev, reps, sizes) follows the speed_v2 convention: sizes "tiny" builds the fake scene; "real" raises (see above).
"""
import argparse
import json
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nadirx import search_v2 as SV  # noqa: E402
from tests.check_search_v2 import FULL, SWEEP, Fake, counting  # noqa: E402


def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def _run(fn, dev, reps):
    ts = []
    for _ in range(reps):
        _sync(dev)
        t = time.time()
        r = fn()
        _sync(dev)
        ts.append((time.time() - t) * 1000)
    return r, sorted(ts)[len(ts) // 2]


def rows(dev="cpu", reps=1, sizes="tiny", fk=None):
    if sizes != "tiny":
        raise NotImplementedError("real-size runs: call counting() / SV.at_level_v2 on the pipeline's own crop (see the module docstring)")
    own = fk is None
    tmp = tempfile.TemporaryDirectory() if own else None
    fk = fk or Fake(tmp.name, n_photos=2)
    out = []
    for f, px, py in fk.frames[:1]:
        base = {}
        main = None
        for impl in ("orig", "exact"):
            loc = fk.locator(**SWEEP)
            st = {}
            with counting(loc, st):
                r, ms = _run(lambda: SV.at_level_v2(loc, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl=impl, reuse_out=impl == "exact"), dev, reps)
            if impl == "exact":
                main = r["_reuse"]
            base.setdefault("level", r)
            same = r["reported"] == base["level"]["reported"] and r["searched"] == base["level"]["searched"] and r["hyp"]["dyaw"] == base["level"]["hyp"]["dyaw"]
            out.append(dict(stage="level (3 x 3 x 2 sweep)", version=impl, **{k: v // reps for k, v in st.items()}, ms=round(ms, 1), same_answer=same,
                            mb_per_photo=round(st["map_bytes"] / reps / 1e6, 1)))
        for impl, kw in (("orig", {}), ("exact", {}), ("exact+reuse", dict(reuse=main))):
            loc = fk.locator(**FULL)
            st = {}
            name = impl.split("+")[0]
            with counting(loc, st):
                r, ms = _run(lambda: SV.search_stoppable_v2(loc, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, lambda: 1e9, impl=name, **kw), dev, reps)
            base.setdefault("fb", r)
            same = r["spots"] == base["fb"]["spots"] and r["hyp"]["dyaw"] == base["fb"]["hyp"]["dyaw"]
            out.append(dict(stage="fallback (86 versions)", version=impl, **{k: v // reps for k, v in st.items()}, ms=round(ms, 1), same_answer=same,
                            mb_per_photo=round(st["map_bytes"] / reps / 1e6, 1)))
    if tmp:
        tmp.cleanup()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if not a.tiny:
        raise SystemExit("only --tiny is wired here (see the docstring)")
    r = rows("cpu", a.reps, "tiny")
    cols = ("stage", "version", "dino_images", "dino_calls", "corr_passes", "corr_versions", "mask_passes", "mask_versions", "mb_per_photo", "ms", "same_answer")
    print("  ".join(f"{c:>14}" for c in cols))
    for x in r:
        print("  ".join(f"{str(x[c]):>14}" for c in cols))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
