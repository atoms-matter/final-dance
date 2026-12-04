"""Checks early fine (pipeline cfg early_fine; nadirx/fine.py FineChain.prefetch) on a CPU.   python tests/check_early_fine.py   -> "early_fine ok"

The real FineChain from nadirx/fine.py make() (real match cache, real ir_engine Engine._pass / _frame_prefix / _crop_geometry / retrieve /
centres) on a tiny synthetic UTM map. Only the costly leaves are fakes that record every call: the query images, the crop read and the
matcher's match_candidate (no match on every window, so the chain runs all its stages). Each scenario runs the frame without early fine and
with it, and compares what the pass did.

1. Level 1 (early thread, then the pass): the pass takes the thread's query images and rank-1 crop. Query images are computed as often as
   without early fine (the gsd retry renders again), the crops read are the same set, the match calls (bytes, canvas, policy, early exit, pool) and the chain's candidates are the same.
2. Level 2: also the rank-1 match. It runs once, in the early thread, with the canvas and arguments the pass uses, and the pass reads it
   from the cache. No two matcher calls overlap.
3. Levels 1 and 2 with no gap between the thread start and the pass: same as 1 and 2. The pass waits for the thread's part; nothing runs twice.
4. A different rank 1 (the coarse Q1 does not start with the token search's rank 1): the crop and match are not reused (the query images,
   which depend on the record only, still are); the pass is the same as without early fine.
5. An error in the thread: the pass is the same as without early fine.
Not checked: CUDA streams, real weights and maps, the coarse hook (nadirx/coarse.py on_tokens), timing."""
import hashlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "fine_bs" / "scripts", ROOT / "fine_bs"):
    sys.path.insert(0, str(p))


def synthetic_map(root):
    """2000 x 2000 px RGB at 0.5 m, UTM 43N (EPSG:32643), ~19.0 N 73.1 E."""
    import rasterio
    from rasterio.transform import from_origin
    d = Path(root) / "reference_map" / "m"
    d.mkdir(parents=True)
    a = np.random.default_rng(0).integers(1, 255, (3, 2000, 2000), dtype=np.uint8)
    with rasterio.open(d / "ref.tif", "w", driver="GTiff", width=2000, height=2000, count=3, dtype="uint8", crs="EPSG:32643",
                       transform=from_origin(300000.0, 2102000.0, 0.5, 0.5)) as s:
        s.write(a)
    return Path(root)


CALLS = dict(match=[], crop=[], query=0)
ACTIVE = [0, 0]      # matcher calls running now, most at once
LOCK = threading.Lock()


def install_fakes(mm, me):
    def fake_match_candidate(match, method, q, gray, early_exit=0, policy="grid", pool=None):
        with LOCK:
            ACTIVE[0] += 1
            ACTIVE[1] = max(ACTIVE[1], ACTIVE[0])
        try:
            CALLS["match"].append(dict(thread=threading.current_thread().name, key=hashlib.md5(q.tobytes() + gray.tobytes()).hexdigest()[:10],
                                       shape=(q.shape, gray.shape), canvas=(me.EDM_W, me.EDM_H), policy=policy, early=early_exit, pool=pool))
            time.sleep(0.01)
            return dict(me.NO_MATCH), 3
        finally:
            with LOCK:
                ACTIVE[0] -= 1
    mm.match_candidate = fake_match_candidate
    mm.load_matcher = lambda *a, **k: (lambda qc, tc: None)
    mm.minima_pairs = lambda *a, **k: None
    mm.autocast_fp16 = lambda m: None


def install_engine_fakes(IE):
    def fake_query_images(self, rec):
        CALLS["query"] += 1
        rng = np.random.default_rng(int(rec["height_agl_m"]))
        self._g, self._rg, self._src, self._rsrc, self._rq = 1.0, 1.0, ("native",), None, ("rectifier", rec["name"])
        return rng.integers(1, 255, (240, 320), dtype=np.uint8), rng.integers(1, 255, (500, 700), dtype=np.uint8)      # fit canvas 704 x 512

    def fake_crop_at(self, lat, lon, size, gsd):
        CALLS["crop"].append((threading.current_thread().name, round(float(lat), 7), round(float(lon), 7), round(float(size), 3), float(gsd)))
        time.sleep(0.01)
        n = max(int(size / gsd / 8), 64)
        seed = int(abs(float(lat) * 1e7) + abs(float(lon) * 1e7)) % (2 ** 32)
        return np.random.default_rng(seed).integers(1, 255, (n, n), dtype=np.uint8), dict(lat_min=lat - 0.001, lat_max=lat + 0.001,
                                                                                            lon_min=lon - 0.001, lon_max=lon + 0.001, _t_read=0.01)
    IE.Engine.query_images = fake_query_images
    IE.Engine._crop_at = fake_crop_at


def record():
    return dict(name="f1", image="unused.png", height_agl_m=400.0, height_takeoff_m=400.0, camera=dict(width=640, height=512, f_px=1000.0),
                attitude_deg=dict(yaw=10.0, pitch=-90.0, roll=0.0), prior_lat=19.0, prior_lon=73.1)


def spots():
    rng = np.random.default_rng(3)
    return [(19.0 + float(a), 73.1 + float(b)) for a, b in rng.uniform(-0.004, 0.004, (30, 2))]


def frame(e, early=0, spot=None, sleep=0.2, make_rec=None):
    """One frame as pipeline.py runs it. -> (what the chain did, early-fine log, the pass's match calls, crops read, query-image calls)."""
    for k in ("match", "crop"):
        CALLS[k] = []
    CALLS["query"] = 0
    ACTIVE[1] = 0
    sp = spots()
    e.cache_frame("f1|None")
    rec, st = None, None
    if early:
        e.prefetch(make_rec or record, sp[0] if spot is None else spot, early, stream=False)
        time.sleep(sleep)        # the coarse stage's CFOG
        rec = e.prefetch_rec()
    rec = rec or record()
    out = e.run(rec, sp, lambda: 100.0, lambda v: None)
    if early:
        st = e.prefetch_end()
    d = out.get("debug") or {}
    chain = (out.get("status"), [(c["stage"], c["rank"], c["tile"], c["inliers"], c["ok"]) for c in d.get("candidates", [])], d.get("stage_reached"))
    return chain, st, list(CALLS["match"]), list(CALLS["crop"]), CALLS["query"]


def strip(calls):
    return [{k: v for k, v in c.items() if k != "thread"} for c in calls]


def main():
    tmp = tempfile.mkdtemp(prefix="early_fine_")
    ref = synthetic_map(tmp)
    import match_edm as me
    import match_minima as mm
    install_fakes(mm, me)
    from nadirx import fine as FN
    e = FN.make(str(ref), None, tmp, over=dict(map_name="m", match_canvas="fit", early_exit=322, verify_reserve_s=4.0, verify_mid=3.5), speed=None,
                log=lambda *a: None)
    install_engine_fakes(sys.modules["nadir.ir_engine"])

    base, _, bm, bc, bq = frame(e)
    assert bq >= 1 and len(bm) > 5 and len(bc) >= 5, (bq, len(bm), len(bc))      # bq > 1: the gsd retry renders the query again
    assert bm[0]["canvas"] != (640, 480), "match_canvas fit: rank 1 runs on its own canvas (so the early thread's canvas handling is exercised)"
    crops = lambda cs: sorted(c[1:] for c in cs)

    # 1. level 1
    ch, st, m1, c1, q1 = frame(e, early=1)
    assert ch == base, "level 1 changed what the chain did"
    assert st.get("query_hit") and st.get("crop_hit") and st.get("spot_hit") is True and "err" not in st, st
    assert q1 == bq, f"query images computed {q1} times, {bq} without early fine"
    assert crops(c1) == crops(bc), "level 1 read other crops"
    assert [c[0] for c in c1].count("early_fine") == 1, "the early thread reads the rank-1 crop only"
    assert strip(m1) == strip(bm), "level 1 changed the match calls"

    # 2. level 2
    ch, st, m2, c2, q2 = frame(e, early=2)
    assert ch == base, "level 2 changed what the chain did"
    assert st.get("query_hit") and st.get("crop_hit") and st.get("match_hit") and "err" not in st, st
    assert strip(m2) == strip(bm), "level 2: the match calls differ (or the rank-1 match ran twice)"
    assert m2[0]["thread"] == "early_fine" and all(c["thread"] != "early_fine" for c in m2[1:]), [c["thread"] for c in m2[:3]]
    assert ACTIVE[1] == 1, "two matcher calls overlapped"
    assert crops(c2) == crops(bc) and q2 == bq

    # 3. the pass starts at once (short CFOG)
    for lvl in (1, 2):
        ch, st, m3, c3, q3 = frame(e, early=lvl, sleep=0.0)
        assert ch == base and strip(m3) == strip(bm) and ACTIVE[1] == 1 and crops(c3) == crops(bc) and q3 == bq, st
        assert st.get("crop_hit") and st.get("query_hit") and bool(st.get("match_hit")) == (lvl == 2), st

    # 4. another rank 1: nothing reused, the pass as without early fine
    other = (19.003, 73.103)
    for lvl in (1, 2):
        ch, st, m4, c4, q4 = frame(e, early=lvl, spot=other)
        assert ch == base, f"level {lvl}, other rank 1: the chain changed"
        assert st.get("spot_hit") is False and not st.get("crop_hit") and not st.get("match_hit"), st
        own = [c for c in m4 if c["thread"] != "early_fine"]
        assert strip(own) == strip(bm), f"level {lvl}, other rank 1: the pass's match calls differ"
        assert len(m4) - len(own) == (1 if lvl == 2 else 0) and ACTIVE[1] == 1
        assert crops([c for c in c4 if c[0] != "early_fine"]) == crops(bc)
        assert q4 == bq and st.get("query_hit"), "the query images depend on the record only: still taken from the thread"

    # 5. an error in the thread
    def broken():
        raise ValueError("unreadable image")
    for lvl in (1, 2):
        ch, st, m5, c5, q5 = frame(e, early=lvl, make_rec=broken)
        assert ch == base and "err" in st and strip(m5) == strip(bm) and crops(c5) == crops(bc) and q5 == bq, st

    # the engine is left as it was: no early state, the next frame without early fine is the baseline
    assert e._pf is None and not e._pf_keys
    ch, _, m6, _, _ = frame(e)
    assert ch == base and strip(m6) == strip(bm)
    print(f"early_fine ok ({len(bm)} match calls and {len(bc)} crops per frame; candidates {len(base[1])}, stage reached {base[2]})")


if __name__ == "__main__":
    main()
