"""CPU check of nadirx/search_v2.py on a tiny fake scene (fake network, 171 x 171 token map): the "exact" versions must equal the existing
_at_level / _search_stoppable (identical spot lists, z and hyp), and cost fewer DINO calls and correlation passes. Approximate versions
report their agreement with the original.  Run: python tests/check_search_v2.py   -> "search_v2 ok"   (about a minute; < 1 GB RSS).
"""
import contextlib
import math
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from coarse.photo import rectify  # noqa: E402
from coarse.rankers import dino_tokens as PL  # noqa: E402
from nadirx import coarse as NC  # noqa: E402
from nadirx import search_v2 as SV  # noqa: E402
from tests.fakenet import FakeViT  # noqa: E402

X0, Y0, RES, FX = 500000.0, 4000000.0, 0.5, 200.0


def _H(cam, h, mpp, N):
    """frame -> north-up canvas homography of coarse.photo.rectify for north_az 0 and zero pitch / roll."""
    K = np.array([[FX, 0, cam["cam_cx"]], [0, FX, cam["cam_cy"]], [0, 0, 1.0]])
    y = math.radians(cam["yaw"])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]])
    B = np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    A = np.array([[0, 1.0, 0], [-1.0, 0, 0], [0, 0, 1.0]])
    Kt = np.array([[h / mpp, 0, N / 2], [0, h / mpp, N / 2], [0, 0, 1.0]])
    return Kt @ A @ Rz @ B @ np.linalg.inv(K)


class Scene:
    def north_az(self, lat, lon):
        return 0.0


class Fake:
    """A fake map (blurred noise + rectangles), its token store, and frames cut from it at 100 m."""

    def __init__(self, root, n_photos=3, size=2394, seed=0, yaw_err=10.0):
        g = np.random.default_rng(seed)
        base = cv2.GaussianBlur(g.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 14)
        for _ in range(250):
            x, y, w, h = g.integers(0, size, 4)
            cv2.rectangle(base, (int(x), int(y)), (int(x + 30 + w % 90), int(y + 30 + h % 90)), float(g.normal(0, 0.15)), -1)
        u8 = np.clip((base - base.min()) / np.ptp(base) * 255, 0, 255).astype(np.uint8)
        self.dev = "cpu"
        self.ext = PL.Dino("fake", ["v9"], "cpu", net=FakeViT().eval(), half=False)
        with torch.no_grad():
            t = self.ext(torch.from_numpy(u8)[None, None])["v9"][0]                    # (64, 171, 171) stand-in tokens of the map
            mu = t.permute(1, 2, 0).reshape(-1, t.shape[0]).mean(0)
            self.pcas = {"v9": (mu, None, None)}
            M = PL.project(t[None], self.pcas["v9"])[0]
        h = M.shape[1]
        self.st = PL.Store(M.half(), torch.ones(1, h, h), X0, Y0, 14 * RES, M.float().mean((1, 2)), M.float().std((1, 2)))
        self.scene, self.err_cfg, self.frames = Scene(), dict(yaw_err_deg=yaw_err), []
        for i in range(n_photos):
            cx, cy = int(g.integers(700, size - 700)), int(g.integers(700, size - 700))
            yaw, N = float(g.uniform(0, 360)), 700
            cam = dict(cam_fx=FX, cam_fy=FX, cam_cx=160.0, cam_cy=128.0, cam_k1=0.0, cam_k2=0.0, cam_p1=0.0, cam_p2=0.0, cam_k3=0.0, yaw=yaw, pitch=0.0, roll=0.0)
            canvas = u8[cy - N // 2:cy + N // 2, cx - N // 2:cx + N // 2]
            frame = cv2.warpPerspective(canvas, np.linalg.inv(_H(cam, 100.0, RES, N)), (320, 256), flags=cv2.INTER_LINEAR)
            if i % 3 == 2:
                frame = 255 - frame
            path = f"{root}/f{i}.png"
            cv2.imwrite(path, frame.astype(np.uint16) * 100 + 500)
            f = dict(path=path, cam=cam, key=f"fake{i}", gsd=100.0 / FX, h=100.0, lat=0.0, lon=0.0)
            self.frames.append((f, X0 + cx * RES + 150.0, Y0 - cy * RES - 90.0))     # prior: the truth, 175 m off

    def locator(self, **cfg):
        return PL.Locator(self.ext, dict(self.pcas), "v9", "cpu", dict(cfg))


SWEEP = dict(NC.SWEEP, corr_batch=8, drop_blank=None, polarity_from="all")
FULL = dict(search="always", corr_batch=8, drop_blank=None)       # the 86-version grid (loc86)


class _Ext:
    def __init__(self, e, s):
        self._e, self._s = e, s

    def __call__(self, x, *a, **k):
        self._s["dino_calls"] += 1
        self._s["dino_images"] += len(x)
        return self._e(x, *a, **k)

    def __getattr__(self, n):
        return getattr(self._e, n)


@contextlib.contextmanager
def counting(loc, stats):
    """Count DINO images / calls on `loc` and correlation / mask passes over the cached map spectra (and the bytes they read) in `stats`."""
    from coarse.rankers import tokcorr_v2 as TV
    for k in ("dino_images", "dino_calls", "corr_passes", "mask_passes", "corr_versions", "mask_versions", "map_bytes"):
        stats.setdefault(k, 0)
    saved, inside = [], [False]

    def wrap(cls):
        orig = cls.many

        def many(self, Ks):
            if inside[0]:
                return orig(self, Ks)
            inside[0] = True
            try:
                r = orig(self, Ks)
            finally:
                inside[0] = False
            n, p = len(Ks), -(-len(Ks) // self.group)
            kind = "mask" if self.M.shape[0] == 1 else "corr"
            stats[f"{kind}_passes"] += p
            stats[f"{kind}_versions"] += n
            if kind == "corr":
                stats["map_bytes"] += p * (self.f.numel() * 8 if self.f is not None else 0)
            return r
        saved.append((cls, orig))
        cls.many = many
    wrap(PL.MapFFT)
    wrap(TV.MapFFTv2)
    ext = loc.ext
    loc.ext = _Ext(ext, stats)
    try:
        yield stats
    finally:
        loc.ext = ext
        for cls, orig in saved:
            cls.many = orig


def _same_level(a, b, tol=1e-4):
    """Identical lists, z within tol, same hyp."""
    for k in ("reported", "searched"):
        assert a[k] == b[k], (k, a[k][:3], b[k][:3])
    for k in ("z_reported", "z_searched"):
        assert abs(a[k] - b[k]) <= tol * max(1.0, abs(a[k])), (k, a[k], b[k])
    ha, hb = a["hyp"], b["hyp"]
    assert (ha is None) == (hb is None)
    if ha:
        assert (ha["dyaw"], ha["dscale"], ha["inverted"]) == (hb["dyaw"], hb["dscale"], hb["inverted"]), (ha, hb)
        assert abs(ha["z_map"] - hb["z_map"]) <= tol * max(1.0, abs(ha["z_map"]))
    assert a["n_hyp"] == b["n_hyp"] and a["n_versions"] == b["n_versions"]


def check_level(fk):
    tot = dict(orig={}, exact={})
    for f, px, py in fk.frames:
        loc = fk.locator(**SWEEP)
        res = {}
        for impl in ("orig", "exact"):
            with counting(loc, tot[impl]):
                res[impl] = SV.at_level_v2(loc, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl=impl)
        _same_level(res["orig"], res["exact"])
        print(f"  {f['key']}: hyp {res['orig']['hyp']['dyaw']:+.0f} deg x{res['orig']['hyp']['dscale']}, z_sweep {res['orig']['z_searched']:.2f}, "
              f"z_rep {res['orig']['z_reported']:.2f}, same lists/z/hyp in exact")
        # the other polarity modes and the reported-only locator are passed through: identical by construction
        for cfg in (dict(search="off", corr_batch=8), dict(SWEEP, polarity_from="reported")):
            loc2 = fk.locator(**cfg)
            a, b = SV.at_level_v2(loc2, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl="orig"), SV.at_level_v2(loc2, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl="exact")
            assert a["reported"] == b["reported"] and a.get("searched") == b.get("searched")
        # the reported version winning (no heading error): the re-rank is skipped, the answers still equal
        r0 = SV.at_level_v2(loc, f, fk.scene, fk.st, px, py, {}, 0, impl="orig")
        r1 = SV.at_level_v2(loc, f, fk.scene, fk.st, px, py, {}, 0, impl="exact")
        _same_level(r0, r1)
        # a changed level (the L-1 path of Coarse.locate is the reported-only locator; use the swept one at level 1 on the same store: only the pixel size differs)
    print("  per photo, DINO images / calls / corr passes / mask passes (3 photos):",
          {k: (v["dino_images"], v["dino_calls"], v["corr_passes"], v["mask_passes"]) for k, v in tot.items()})
    assert tot["exact"]["dino_images"] == tot["orig"]["dino_images"]
    assert tot["exact"]["dino_calls"] < tot["orig"]["dino_calls"], tot
    assert tot["exact"]["corr_passes"] < tot["orig"]["corr_passes"], tot
    assert tot["exact"]["mask_versions"] < tot["orig"]["mask_versions"], tot
    assert tot["exact"]["map_bytes"] < tot["orig"]["map_bytes"], tot
    return tot


def check_backend(fk):
    """MapFFTv2 as an optional backend: same lists for the exact impls (rounding may differ in the last bits)."""
    f, px, py = fk.frames[0]
    loc = fk.locator(**SWEEP)
    a = SV.at_level_v2(loc, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl="exact")
    b = SV.at_level_v2(loc, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl="exact", fft_impl="planar")
    assert a["searched"][:5] == b["searched"][:5] and a["hyp"]["dyaw"] == b["hyp"]["dyaw"], (a["hyp"], b["hyp"])
    print(f"  MapFFTv2 'planar' backend: same top-5 and hyp; z_searched {a['z_searched']:.4f} vs {b['z_searched']:.4f}")


def _same_fallback(a, b, tol=1e-4):
    assert a["spots"] == b["spots"] and a["spot"] == b["spot"], (a["spots"][:2], b["spots"][:2])
    assert abs(a["z"] - b["z"]) <= tol * max(1.0, abs(a["z"]))
    assert (a["hyp"]["dyaw"], a["hyp"]["dscale"], a["hyp"]["inverted"]) == (b["hyp"]["dyaw"], b["hyp"]["dscale"], b["hyp"]["inverted"]), (a["hyp"], b["hyp"])
    assert a["first_pass"]["spot"] == b["first_pass"]["spot"] and abs(a["first_pass"]["z"] - b["first_pass"]["z"]) < tol * max(1.0, abs(a["first_pass"]["z"]))
    assert a["n_hyp"] == b["n_hyp"] and a["stopped"] == b["stopped"] is False


def check_fallback(fk):
    tot = dict(orig={}, exact={}, exact_reuse={})
    for f, px, py in fk.frames[:2]:
        loc_s, loc86 = fk.locator(**SWEEP), fk.locator(**FULL)
        main = SV.at_level_v2(loc_s, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, impl="exact", reuse_out=True)
        always = lambda: 1e9
        r = {}
        with counting(loc86, tot["orig"]):
            r["orig"] = SV.search_stoppable_v2(loc86, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, always, impl="orig")
        with counting(loc86, tot["exact"]):
            r["exact"] = SV.search_stoppable_v2(loc86, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, always, impl="exact")
        with counting(loc86, tot["exact_reuse"]):
            r["reuse"] = SV.search_stoppable_v2(loc86, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, always, impl="exact", reuse=main["_reuse"])
        r["grid"] = SV.search_stoppable_v2(loc86, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, always, impl="exact", order="grid")
        for k in ("exact", "reuse", "grid"):
            _same_fallback(r["orig"], r[k])
        print(f"  {f['key']}: fallback best {r['orig']['hyp']['dyaw']:+.1f} deg x{r['orig']['hyp']['dscale']:.3f} inv={r['orig']['hyp']['inverted']} n_hyp={r['orig']['n_hyp']}: "
              f"orig / exact / exact+reuse / grid-order all the same; DINO images {r['orig']['n_versions']} / {r['exact']['n_versions']} / {r['reuse']['n_versions']}")
        # a clock that stops the search: valid answer, best so far among what was scored, flagged stopped
        left = [3]

        def clock():
            left[0] -= 1
            return 1.0 if left[0] >= 0 else 0.0
        part = SV.search_stoppable_v2(loc86, f, fk.scene, fk.st, px, py, fk.err_cfg, 0, clock, impl="exact")
        assert part["stopped"] and part["hyp"] is not None and 0 < part["n_hyp"] < r["orig"]["n_hyp"], part["n_hyp"]
        print(f"    stopped after 3 chunks: n_hyp {part['n_hyp']}, hyp {part['hyp']['dyaw']:+.1f} deg x{part['hyp']['dscale']:.2f}")
    print("  fallback DINO images / calls / corr passes (2 photos):", {k: (v["dino_images"], v["dino_calls"], v["corr_passes"]) for k, v in tot.items()})
    assert tot["exact"]["dino_calls"] < tot["orig"]["dino_calls"] and tot["exact"]["corr_passes"] < tot["orig"]["corr_passes"], tot
    assert tot["exact_reuse"]["dino_images"] < tot["exact"]["dino_images"] == tot["orig"]["dino_images"], tot


def check_warp_geometry(fk):
    """Test G: the reported canvas resampled by token_grid (cell = 1, i.e. in pixels) equals canvas_of(dyaw, dscale) inside the mask, and the sign of the
    rotation is the right one (the flipped sign is far worse). Then warp_tokens is the identity at (0, 1)."""
    import torch.nn.functional as F
    from coarse.common import mpp_of
    from coarse.photo import canvas_of, load_frame
    f = fk.frames[0][0]
    img = load_frame(f["path"], f["cam"])
    c0, m0 = canvas_of(f, img, 0.0, mpp_of(0), 14, {}, 0.0, 1.0)
    src, sm = torch.from_numpy(c0.astype(np.float32))[None, None], torch.from_numpy(m0.astype(np.float32))[None, None]
    for dy, ds in ((10.0, 1.0), (-10.0, 1.0), (0.0, 1.07), (0.0, 0.87), (20.0, 1.15)):
        c1, m1 = canvas_of(f, img, 0.0, mpp_of(0), 14, {}, dy, ds)
        err = []
        for sgn in (1, -1):
            g = SV.token_grid(c0.shape[0], c1.shape[0], sgn * dy, ds, 1)
            w = F.grid_sample(src, g, mode="bilinear", align_corners=False)[0, 0].numpy()
            ok = (F.grid_sample(sm, g, mode="nearest", align_corners=False)[0, 0].numpy() > 0.5) & (m1 > 0) & (w != 0)
            err.append(float(np.abs(w - c1)[ok].mean()))
        assert err[0] < 2.0 and (dy == 0.0 or err[1] > 5 * err[0]), (dy, ds, err)
    X = torch.randn(4, 33, 33)
    assert torch.allclose(SV.warp_tokens(X, 0.0, 1.0, 33), X, atol=1e-5)
    print("  warp geometry ok: canvas_of(dyaw, dscale) = resampled reported canvas (mean abs diff < 2 grey levels), rotation sign checked")


if __name__ == "__main__":
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as t:
        fk = Fake(t)
        print("per-level search (exact vs orig):")
        check_level(fk)
        check_backend(fk)
        print("fallback (exact vs orig):")
        check_fallback(fk)
        check_warp_geometry(fk)
    print("search_v2 ok")
