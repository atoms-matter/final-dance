"""Benchmark of the speed_v2 fine-stage versions (nadirx/fine_v2.py).

  python -m bench.v2_fine --json out.json     # a CUDA GPU, real 640 x 480 windows (random-weight LoFTR from tests/_ref_loftr, fp16 autocast)
  python -m bench.v2_fine --tiny              # the CPU, 128 x 96 windows, to check the code path only

rows(dev, reps, sizes) -> list of dicts: part, version, shape, ms (median, CUDA events + synchronize; per window or per candidate), peak_mb, max_diff, same, extra.
Parts: "window" (one window through QueryCacheMinima vs FineV2Matcher with the exact options added one by one: max_diff = mkpts1 vs the baseline, same = identical coarse
matches), "candidate" (one candidate on a crop with a planted copy of the query: the original match_candidate vs the v2 presets; same = same best inliers and
window count; the CHANGES presets report their own window count in `extra`). Random weights with a strengthened position encoding give matches without real weights, so
M and inlier counts are only indicative; use real weights on the board for the real numbers.
"""
import argparse
import json
import sys
import types
from pathlib import Path

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]     # bench/profile.py would shadow the stdlib module
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "fine_bs" / "scripts", ROOT / "fine_bs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
try:
    import kornia.utils.grid  # noqa: F401
except ImportError:
    for k in ("kornia", "kornia.utils", "kornia.utils.grid"):
        sys.modules.setdefault(k, types.ModuleType(k))
from bench.common import timed  # noqa: E402
import match_edm as me  # noqa: E402
import match_minima as mm  # noqa: E402
import _ref_loftr  # noqa: E402
from nadirx import fine_speed as FS  # noqa: E402
from nadirx import fine_v2 as F2  # noqa: E402


class FakeWrapper:
    def __init__(self, model, dev):
        self.model, self.device, self.img0_size, self.df, self.padding = model, dev, None, None, False

    def match(self, qc, tc):
        d = dict(image0=torch.from_numpy(qc)[None, None].to(self.device).float() / 255, image1=torch.from_numpy(tc)[None, None].to(self.device).float() / 255)
        self.model(d)
        return dict(mkpts0=d["mkpts0_f"].float().cpu().numpy() * np.ones(2), mkpts1=d["mkpts1_f"].float().cpu().numpy() * np.ones(2), mconf=d["mconf"].float().cpu().numpy())


def _peak(dev, fn):
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
    out = fn()
    return out, (torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None)


def _row(part, version, shape, ms, mb, diff, same, extra=""):
    return dict(part=part, version=version, shape=shape, ms=round(ms, 3), peak_mb=None if mb is None else round(mb, 1), max_diff=diff, same=bool(same), extra=extra)


def texture(h, w, seed):
    r = np.random.default_rng(seed)
    a = r.normal(size=(h, w)).cumsum(0).cumsum(1)
    return ((a - a.min()) / np.ptp(a) * 200).astype(np.uint8) ^ r.integers(0, 40, (h, w), dtype=np.uint8)


def rows(dev, reps=10, sizes="real"):
    dev = torch.device(dev)
    real = sizes == "real"
    wh, ww = (480, 640) if real else (96, 128)
    me.EDM_H, me.EDM_W = wh, ww
    torch.manual_seed(0)
    model = _ref_loftr.LoFTR(_ref_loftr.default_cfg()).to(dev).eval()
    model.pos_encoding.pe.mul_(10.0)
    fp16 = dev.type == "cuda"
    out = []
    q = texture(int(wh * .6), int(ww * .6), 1)
    qc = np.full((wh, ww), int(np.median(q)), np.uint8)
    y0, x0 = (wh - q.shape[0]) // 2, (ww - q.shape[1]) // 2
    qc[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = q
    tc = np.clip(qc.astype(np.int16) + np.random.default_rng(3).integers(-12, 12, qc.shape), 0, 255).astype(np.uint8)
    wrap = FakeWrapper(model, dev)
    base = FS.QueryCacheMinima(wrap.match, fp16=fp16)

    def go(m):
        return m(qc, tc)
    with torch.no_grad():
        r0 = go(base)
        ms0, _, _ = timed(lambda: go(base), reps)
        shape = f"{wh}x{ww}, M={len(r0['mkpts0'])}"
        out.append(_row("window", "baseline (QueryCacheMinima)", shape, ms0, _peak(dev, lambda: go(base))[1], 0.0, True))
        steps = [("lazy_fpn", dict(lazy_fpn=True, sparse_head=False, q_cache=False, skip=None)), ("+ sparse_head", dict(lazy_fpn=True, sparse_head=True, q_cache=False, skip=None)),
                 ("+ q_cache", dict(lazy_fpn=True, sparse_head=True, q_cache=True, skip=None))]
        for name, o in steps:
            v = F2.FineV2Matcher(wrap.match, fp16, **o)
            r = go(v)
            ok = len(r["mkpts0"]) == len(r0["mkpts0"]) and np.array_equal(r["mkpts0"], r0["mkpts0"])
            d = float(np.abs(r["mkpts1"] - r0["mkpts1"]).max()) if ok and len(r0["mkpts0"]) else float("nan")
            ms, _, _ = timed(lambda: go(v), reps)
            out.append(_row("window", name, shape, ms, _peak(dev, lambda: go(v))[1], d, ok and d < (0.05 if fp16 else 1e-2), f"sparse {v.stats['sparse']} dense {v.stats['dense']}"))
        v = F2.FineV2Matcher(wrap.match, fp16, **F2.PRESETS["exact"])
        v.skip_below = len(r0["mkpts0"])
        go(v)
        ms, _, _ = timed(lambda: go(v), reps)
        out.append(_row("window", "skipped window (M <= best)", shape, ms, None, 0.0, True, "coarse stage only"))
        # candidates
        t = texture(int(wh * 1.6), int(ww * 1.6), 2)
        t[wh // 4:wh // 4 + q.shape[0], ww // 4:ww // 4 + q.shape[1]] = np.clip(q.astype(np.int16) + 5, 0, 255)
        import cv2
        for ee in (0, 60):
            cv2.setRNGSeed(1)
            ref, n0 = mm.match_candidate(base, "loftr", q, t, ee, "grid")
            ms0, _, _ = timed(lambda: mm.match_candidate(base, "loftr", q, t, ee, "grid"), max(2, reps // 3))
            out.append(_row("candidate", f"baseline ee={ee}", f"crop {t.shape}, {n0} windows", ms0, None, 0.0, True, f"inliers {ref['inliers']}"))
            for name in ("exact", "order", "cut", "slack", "crop_trunk", "schedule"):
                v = F2.FineV2Matcher(wrap.match, fp16, **{k: x for k, x in F2.PRESETS[name].items() if k in ("lazy_fpn", "sparse_head", "q_cache", "skip", "crop_trunk")})
                f = F2.make_match_candidate(mm, me, F2.PRESETS[name])
                cv2.setRNGSeed(1)
                b, nb = f(v, "loftr", q, t, ee, "grid")
                ms, _, _ = timed(lambda: f(v, "loftr", q, t, ee, "grid"), max(2, reps // 3))
                same = nb == n0 and b["inliers"] == ref["inliers"]
                out.append(_row("candidate", f"{name} ee={ee} ({F2.VERSIONS[name][0]})", f"crop {t.shape}, {nb} windows", ms, None, abs(b["inliers"] - ref["inliers"]), same if F2.VERSIONS[name][0] == "exact" else True,
                                f"windows {nb} vs {n0}, inliers {b['inliers']} vs {ref['inliers']}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    assert a.tiny or torch.device(a.device).type == "cuda", "on the CPU only --tiny runs"
    res = rows(a.device, 1 if a.device == "cpu" else a.reps, "tiny" if a.tiny else "real")
    print(f"{'part':10s} {'version':34s} {'shape':32s} {'ms':>9s} {'peak MB':>8s} {'max diff':>9s} same  extra")
    for r in res:
        print(f"{r['part']:10s} {r['version']:34s} {r['shape']:32s} {r['ms']:9.2f} {str(r['peak_mb']):>8s} {r['max_diff']:9.2e} {'y' if r['same'] else 'N'}     {r['extra']}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
