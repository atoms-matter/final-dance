"""Checks nadirx/fine_v2.py (fewer windows, less work per window) on a CPU: the vendored real LoFTR with random weights at 128 x 96 windows
(tests/_ref_loftr), best-ship's own match_candidate / me.fit, and a fake FineChain.   python tests/check_fine_v2.py   -> "fine_v2 ok"

1. The CNN split (trunk + dense FPN) equals the backbone bit for bit; the sparse layer1_outconv2 head equals the dense unfold + gather.
2. FineV2Matcher (exact options) vs fine_speed.QueryCacheMinima on the same windows: same coarse matches, mkpts within float rounding.
3. v2 match_candidate (exact preset) vs the original match_candidate: same best fit, same window count, with and without early exit; and with a fake matcher whose
   window match counts include 0..3 matches and ties, so the skip rule is exercised against the real me.fit.
4. Result-changing options: order, cut, slack, crop_trunk: windows run, best inliers, and (crop_trunk) the feature difference against the distance from the window border.
5. install() on a fake chain.
Not checked: CUDA graphs, fp16, TensorRT, real weights, real maps."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "fine_bs" / "scripts", ROOT / "fine_bs"):
    sys.path.insert(0, str(p))
try:
    import kornia.utils.grid  # noqa: F401
except ImportError:
    for k in ("kornia", "kornia.utils", "kornia.utils.grid"):
        sys.modules.setdefault(k, types.ModuleType(k))
import match_edm as me  # noqa: E402
import match_minima as mm  # noqa: E402
import _ref_loftr  # noqa: E402
from nadirx import fine_speed as FS  # noqa: E402
from nadirx import fine_v2 as F2  # noqa: E402

me.EDM_W, me.EDM_H = 128, 96                      # small windows for the CPU
torch.set_grad_enabled(False)


class FakeWrapper:
    """What QueryCacheMinima reads from MINIMA's DataIOWrapper, around the vendored LoFTR."""

    def __init__(self, model):
        self.model, self.device, self.img0_size, self.df, self.padding = model, "cpu", None, None, False

    def match(self, qc, tc):
        d = dict(image0=torch.from_numpy(qc)[None, None].float() / 255, image1=torch.from_numpy(tc)[None, None].float() / 255)
        self.model(d)
        return dict(mkpts0=d["mkpts0_f"].numpy() * np.ones(2), mkpts1=d["mkpts1_f"].numpy() * np.ones(2), mconf=d["mconf"].numpy())


def model():
    torch.manual_seed(0)
    m = _ref_loftr.LoFTR(_ref_loftr.default_cfg()).eval()
    m.pos_encoding.pe.mul_(10.0)                  # random weights give near-constant coarse features; the position term makes matches
    return m


def img(h, w, seed):
    r = np.random.default_rng(seed)
    a = r.normal(size=(h, w)).cumsum(0).cumsum(1)
    return ((a - a.min()) / np.ptp(a) * 200).astype(np.uint8) ^ r.integers(0, 40, (h, w), dtype=np.uint8)


def check_split(m):
    x = torch.rand(1, 1, 96, 128)
    ref_c, ref_f = m.backbone(x)
    v = F2.FineV2Matcher(FakeWrapper(m).match, fp16=False)
    assert v.split_ok
    c, x1, x2 = v.trunk(x)
    f = v.fpn_dense(c, x1, x2)
    assert torch.equal(c, ref_c) and torch.equal(f, ref_f), "split backbone differs"
    hc, wc = c.shape[2:]
    cells = torch.tensor([r * wc + q for r in range(2, hc - 2) for q in range(2, wc - 2)])
    sp = v.fpn_patches(c, x1, x2, cells, 4, wc)
    import torch.nn.functional as Fn
    from einops import rearrange
    dense = rearrange(Fn.unfold(f, kernel_size=(5, 5), stride=4, padding=2), "n (c ww) l -> n l ww c", ww=25)[0, cells]
    d = (sp - dense).abs().max().item()
    rel = d / dense.abs().max().item()
    assert rel < 1e-5, f"sparse head differs from the dense unfold: {d} (relative {rel})"
    assert v.fpn_patches(c, x1, x2, torch.tensor([0]), 4, wc) is None      # a patch leaving the map falls back to dense
    print(f"CNN split == backbone (torch.equal, trunk + dense FPN); sparse fine head vs dense unfold + gather over {len(cells)} cells: max abs diff {d:.1e} (relative {rel:.1e}, the features reach {dense.abs().max().item():.0f})")


def check_matcher(m):
    base = FS.QueryCacheMinima(FakeWrapper(m).match, fp16=False)
    v = F2.FineV2Matcher(FakeWrapper(m).match, fp16=False, **F2.PRESETS["exact"])
    q = img(60, 80, 1)
    qc = np.full((96, 128), int(np.median(q)), np.uint8)
    qc[18:78, 24:104] = q
    worst = 0.0
    for k in range(3):
        tc = np.clip(qc.astype(np.int16) + np.random.default_rng(k).integers(-12, 12, qc.shape), 0, 255).astype(np.uint8)
        tc = np.roll(tc, (4 * k, 8 * k), (0, 1))
        a, b = base(qc, tc), v(qc, tc)
        assert len(a["mkpts0"]) == len(b["mkpts0"]) == b["n_coarse"] and np.array_equal(a["mkpts0"], b["mkpts0"]), "coarse matches differ"
        d = np.abs(a["mkpts1"] - b["mkpts1"]).max() if len(a["mkpts0"]) else 0.0
        dc = np.abs(a["mconf"] - b["mconf"]).max() if len(a["mkpts0"]) else 0.0
        assert d < 1e-2 and dc < 1e-3, f"matcher differs: {d} {dc}"
        worst = max(worst, d)
        v.skip_below = b["n_coarse"]                  # a window with M <= best cannot win
        s = v(qc, tc)
        assert s["skipped"] and s["n_coarse"] == b["n_coarse"] and len(s["mkpts0"]) == 0
        v.skip_below = None
    assert v.stats["sparse"] == 3 and v.stats["skipped"] == 3
    print(f"FineV2Matcher exact vs QueryCacheMinima, 3 windows ({len(a['mkpts0'])} matches in the last): identical coarse matches, mkpts1 max abs diff {worst:.1e} px; skip returns no matches")


class FakeV2(F2.FineV2Matcher):
    """A FineV2Matcher without a model: the fake window matches of tests/check_fine_speed.py with a chosen number of matches per window, honouring skip_below like the real one."""

    def __init__(self, plan, opt):
        self.opt, self.skip_below, self.plan, self.k, self.stats, self.batch = opt, None, plan, 0, dict(skipped=0), 1

    def __call__(self, qc, tc):
        seed = int(tc[::37, ::41].astype(np.int64).sum()) % (2 ** 31)
        r = np.random.default_rng(seed)
        n = int(r.choice(self.plan))
        n_in = int(r.integers(0, n + 1))
        p0 = r.uniform(0, [128, 96], (n, 2))
        H = np.array([[1.0, 0.02, 5.0], [-0.02, 1.0, -3.0], [0, 0, 1.0]])
        p1 = cv2.perspectiveTransform(p0[None].astype(np.float64), H)[0] if n else p0
        p1[n_in:] = r.uniform(0, [128, 96], (n - n_in, 2))
        if F2.skip_window(n, self.skip_below, self.opt["skip"], self.opt.get("skip_floor", 0)):
            self.stats["skipped"] += 1
            return dict(F2.EMPTY, n_coarse=n, skipped=True)
        return dict(mkpts0=p0, mkpts1=p1, mconf=r.uniform(0.2, 1, n).astype(np.float32), n_coarse=n, skipped=False)


def same_res(a, b):
    return a["inliers"] == b["inliers"] and a.get("H") == b.get("H") and a.get("inlier_pts") == b.get("inlier_pts")


def check_candidate_fake():
    rng = np.random.default_rng(0)
    skipped = 0
    for plan in ([0, 2, 3, 4, 6, 10, 40, 100], [0, 1, 2, 3], [5, 6, 7, 8], [100]):
        v2 = F2.make_match_candidate(mm, me, F2.PRESETS["exact"])
        fake = FakeV2(plan, F2.PRESETS["exact"])
        for trial in range(5):
            q = rng.integers(0, 255, (50, 70), dtype=np.uint8)
            t = rng.integers(0, 255, (150 + 40 * trial, 200 + 20 * trial), dtype=np.uint8)
            for ee in (0, 60, 20):
                cv2.setRNGSeed(trial)
                a, na = mm.match_candidate(fake, "loftr", q, t, ee, "grid")        # fake ignores skip_below (None): the original loop
                cv2.setRNGSeed(trial)
                b, nb = v2(fake, "loftr", q, t, ee, "grid")
                assert na == nb and same_res(a, b), f"plan {plan} crop {t.shape} ee {ee}: windows {na}/{nb}, inliers {a['inliers']}/{b['inliers']}"
        skipped += fake.stats["skipped"]
    assert skipped > 0
    print(f"v2 match_candidate (exact) vs the original with a fake matcher: identical best fit and window count on 4 match-count plans x 5 crops x 3 early exits; {skipped} windows skipped")


def check_candidate_real(m):
    base = FS.QueryCacheMinima(FakeWrapper(m).match, fp16=False)
    v = F2.FineV2Matcher(FakeWrapper(m).match, fp16=False, **F2.PRESETS["exact"])
    v2 = F2.make_match_candidate(mm, me, F2.PRESETS["exact"])
    q = img(60, 80, 1)
    t = img(150, 200, 2)
    t[40:100, 60:140] = np.clip(q.astype(np.int16) + 5, 0, 255)
    for ee in (0, 20):
        cv2.setRNGSeed(1)
        a, na = mm.match_candidate(base, "loftr", q, t, ee, "grid")
        cv2.setRNGSeed(1)
        b, nb = v2(v, "loftr", q, t, ee, "grid")
        assert na == nb and a["inliers"] == b["inliers"] and np.allclose(np.array(a["H"] or [0]), np.array(b["H"] or [0]), atol=1e-2), f"real model: {na}/{nb} {a['inliers']}/{b['inliers']}"
        print(f"v2 match_candidate (exact) on the real LoFTR, early_exit {ee}: windows {na}, inliers {a['inliers']}, same; matcher stats {v.stats}")
    return q, t, base, v


def check_changes(m, q, t, base, v):
    win = (96, 128)
    cv2.setRNGSeed(2)
    ref, n0 = mm.match_candidate(base, "loftr", q, t, 0, "grid")
    print(f"changes tier, baseline: {n0} windows, {ref['inliers']} inliers")
    # order: same windows, so same best inliers and windows without an early exit
    o = F2.make_match_candidate(mm, me, F2.PRESETS["order"])
    cv2.setRNGSeed(2)
    b, nb = o(v, "loftr", q, t, 0, "grid")
    assert nb == n0 and b["inliers"] == ref["inliers"], "order changed the result without an early exit"
    views = F2.coverage_order(list(me.views(q, t, "windows")), q.shape, t.shape, win)
    print(f"order: same {nb} windows and best inliers; first window offset {tuple(int(x) for x in views[0][5])}")
    # cut: a probe that shows nothing stops the candidate
    flat = np.full((150, 200), 128, np.uint8)
    cut = F2.make_match_candidate(mm, me, dict(F2.PRESETS["exact"], cut=dict(k=1, probe="grid", tau_inl=10 ** 6, tau_m=10 ** 6)))
    c, nc = cut(v, "loftr", q, flat, 0, "grid")
    assert nc == 1, nc
    cc = F2.make_match_candidate(mm, me, dict(F2.PRESETS["exact"], cut=dict(k=1, probe="centre", tau_inl=0, tau_m=0)))
    d, nd = cc(v, "loftr", q, t, 0, "grid")
    assert nd == n0 + 1, "a probe that is not cut adds the centre window"
    print(f"cut: always-cut rule runs 1 window of {n0}; never-cut centre probe runs {nd} (the grid + the centre window), best inliers {d['inliers']}")
    # slack
    for n, w, s in ((150, 96, 20), (200, 128, 64), (740, 640, 64), (1000, 640, 64)):
        a = F2.slack_starts(n, w, s)
        print(f"slack n={n} win={w} s={s}: starts {list(a)} (original {list(me.starts(n, w))})") if n in (740, 1000) else None
    sl = F2.make_match_candidate(mm, me, dict(F2.PRESETS["exact"], slack=(64, 48)))
    e, ne = sl(v, "loftr", q, t, 0, "grid")
    print(f"slack (64, 48) on a 150x200 crop: {ne} windows instead of {n0}, best inliers {e['inliers']} (baseline {ref['inliers']})")
    assert ne <= n0
    # crop trunk: border effect
    crop = np.zeros((152, 200), np.uint8)
    crop[:150] = t
    crop[150:] = int(np.median(t))
    v.set_crop(crop)
    xs = [(0, 0), (72, 0), (0, 56), (72, 56)]
    import torch.nn.functional as Fn
    pre = v.torch
    C, X1, X2 = v._crop[0]
    bins = {}
    for x0, y0 in xs:
        w = crop[y0:y0 + 96, x0:x0 + 128]
        cw, x1w, x2w = v.trunk(v._image(w))
        for name, full, win_, k in (("coarse 1/8", C, cw, 8), ("x1 1/2", X1, x1w, 2), ("x2 1/4", X2, x2w, 4)):
            sl_ = full[:, :, y0 // k:y0 // k + win_.shape[2], x0 // k:x0 // k + win_.shape[3]]
            err = (sl_ - win_).abs().amax(1)[0]
            scale = win_.abs().mean().item()
            h, w_ = err.shape
            yy, xx = np.mgrid[:h, :w_]
            for dist in range(0, 6):
                # distance (in cells of this level) to the nearest window edge that is NOT a crop edge
                dl = []
                if x0 > 0:
                    dl.append(xx)
                if x0 + 128 < 200:
                    dl.append(w_ - 1 - xx)
                if y0 > 0:
                    dl.append(yy)
                if y0 + 96 < 152:
                    dl.append(h - 1 - yy)
                if not dl:
                    continue
                dd = np.minimum.reduce(dl)
                sel = dd == dist if dist < 5 else dd >= 5
                if sel.any():
                    bins.setdefault((name, dist), []).append(err.numpy()[sel].max() / scale)
    print("crop-wide trunk vs per-window trunk, max |diff| / mean |feature| by distance (cells of that level) from an interior window edge:")
    for name in ("coarse 1/8", "x2 1/4", "x1 1/2"):
        print("   " + name + ": " + "  ".join(f"d={d}: {max(bins[(name, d)]):.1e}" for d in range(6) if (name, d) in bins))
    # the border effect is NOT confined to the border cells: with random weights (BN at identity) the trunk's receptive field is wide, so the error decays with the
    # distance from the window edge but is still a few percent 5 cells (40 px) in. Only the trend is asserted; the real size needs real weights.
    c_by = [max(bins[("coarse 1/8", d)]) for d in range(6) if ("coarse 1/8", d) in bins]
    assert c_by[0] > c_by[-1] and c_by[-1] < 0.25, f"error should fall with the distance from the edge: {c_by}"
    ct = F2.make_match_candidate(mm, me, F2.PRESETS["crop_trunk"])
    cv2.setRNGSeed(2)
    g, ng = ct(v, "loftr", q, t, 0, "grid")
    print(f"crop_trunk match_candidate: {ng} windows, best inliers {g['inliers']} (baseline {ref['inliers']})")


class FakeChain:
    def __init__(self, base, m):
        self.cfg = dict(match_batch=1, cudnn_benchmark=False, compile=False, fp16=False)
        self.match, self.mm, self.me = base, mm, me


def check_install(m):
    wrap = FakeWrapper(m)
    base = FS.QueryCacheMinima(wrap.match, fp16=False)
    ch = FakeChain(base, m)
    assert F2.install(ch, {"fine_v2": "orig"}) == [] and ch.match is base
    done = F2.install(ch, {"fine_v2": "exact"}, log=lambda *a: None)
    assert done and isinstance(ch.match, F2.FineV2Matcher) and ch.match.orig == base.orig
    q, t = img(60, 80, 1), img(150, 200, 2)
    cv2.setRNGSeed(3)
    a, na = mm.match_candidate(base, "loftr", q, t, 0, "grid")
    cv2.setRNGSeed(3)
    b, nb = ch.mm.match_candidate(ch.match, "loftr", q, t, 0, "grid")
    assert na == nb and a["inliers"] == b["inliers"]
    ch2 = FakeChain(FS.QueryCacheMinima(wrap.match, fp16=False), m)
    ch2.cfg["match_batch"] = 4
    assert F2.install(ch2, {"fine_v2": "exact"}, log=lambda *a: None) == []
    print(f"install() on a fake chain: exact preset gives the same candidate result ({na} windows, {a['inliers']} inliers); off for a batched matcher")


if __name__ == "__main__":
    m = model()
    check_split(m)
    check_matcher(m)
    check_candidate_fake()
    q, t, base, v = check_candidate_real(m)
    check_changes(m, q, t, base, v)
    check_install(m)
    print("fine_v2 ok")
