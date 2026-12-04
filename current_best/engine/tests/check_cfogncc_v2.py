"""Checks the tiled masked-NCC versions (coarse/rankers/cfog_ncc_v2.py, cuda_ops/v2_cfogncc.cu) against masked_ncc on a CPU.

  python tests/check_cfogncc_v2.py        -> "cfogncc_v2 ok"

1. AddressSanitizer / UB build of the kernels at awkward sizes (map smaller than a tile, odd sizes, one-tile batches).
2. exact versions: tiled (CPU kernel shim, and the pure-torch implementation) vs masked_ncc and vs a float64 oracle: max abs diff, same top-20 peaks
   (CF.peaks with Cfog.one's NMS) on planted-query cases: n 300..700, query 23..120, odd sizes, query at the crop corners, an all-zero region, the
   `allow` circle (skipped tiles).
3. tiled_mixed: fp16 emulation on the CPU: deviation and whether the top-20 peaks change (reported, loosely bounded).
Not checked here: CUDA compilation, native fp16 cuFFT, CUDA graphs, speed.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coarse.rankers import cfog as CF  # noqa: E402
from coarse.rankers import cfog_ncc_v2 as N2  # noqa: E402
from cuda_ops import v2_cfogncc as V2  # noqa: E402

OPS = ROOT / "cuda_ops"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"

ASAN_MAIN = r"""
#include <cstdio>
#include <vector>
template <class... T> static bool run(const char* k, dim3 g, dim3 b, T... v) {
    void* a[] = {(void*)&v...};
    const char* e = v2n_shim_run(k, g.x, g.y, g.z, b.x, b.y, b.z, a);
    if (e) std::printf("%s: %s\n", k, e);
    return e == nullptr;
}
int main() {
    for (auto cfg : {std::vector<int>{8, 3, 2, 5, 7}, std::vector<int>{4, 1, 1, 9, 2}, std::vector<int>{16, 2, 3, 16, 16}}) {
        const int T = cfg[0], C = cfg[1], nb = cfg[2], nh = cfg[3], nw = cfg[4];
        const int Tf = T / 2 + 1, E = T * Tf;
        std::vector<float> fm((size_t)C * nh * nw, 1.f), sq((size_t)nh * nw, 2.f), mu(C, .5f), tl((size_t)nb * (C + 1) * T * T);
        std::vector<unsigned short> th((size_t)nb * C * T * T);
        std::vector<int> org;
        for (int b = 0; b < nb; ++b) { org.push_back(b * 3); org.push_back(b * 2); }       // tiles reaching past the map
        const int* op = org.data();
        if (!run("v2n_gather_f32", dim3(3), dim3(32), tl.data(), (const float*)fm.data(), (const float*)sq.data(), op, nh, nw, T, C, nb)) return 1;
        if (!run("v2n_gather_f16", dim3(3), dim3(32), th.data(), (const float*)fm.data(), (const float*)mu.data(), op, 2.f, nh, nw, T, C, nb)) return 1;
        std::vector<float> Fm((size_t)nb * (C + 1) * E * 2, 1.f), Fq((size_t)C * E * 2, 2.f), Fk((size_t)E * 2, 3.f), o((size_t)nb * (C + 2) * E * 2),
            ov((size_t)nb * (C + 1) * E * 2);
        if (!run("v2n_prod", dim3(2), dim3(32), o.data(), (const float*)Fm.data(), (const float*)Fq.data(), (const float*)Fk.data(), E, C, nb)) return 1;
        if (!run("v2n_prod_var", dim3(2), dim3(32), ov.data(), (const float*)Fm.data(), (const float*)Fk.data(), E, C, nb)) return 1;
        std::vector<unsigned short> Fh((size_t)nb * C * E * 2, 0x3c00), Fqh((size_t)C * E * 2, 0x3c00), A((size_t)nb * E * 2);
        if (!run("v2n_prod_h", dim3(2), dim3(32), A.data(), (const unsigned short*)Fh.data(), (const unsigned short*)Fqh.data(), 0.5f, E, C, nb)) return 1;
        const int Bh = T - 2, Bw = T - 3, Ho = nh - 1, Wo = nw - 2;
        std::vector<float> out((size_t)Ho * Wo), num((size_t)nb * T * T, 1.f), vb((size_t)nb * (C + 1) * T * T, 2.f);
        if (!run("v2n_finish", dim3(2), dim3(32), out.data(), (const float*)num.data(), (long long)T * T, (const float*)vb.data(), (long long)(C + 1) * T * T,
                 op, 1.f, 5.f, 3.f, C, T, Bh, Bw, Ho, Wo, nb)) return 1;
    }
    std::puts("asan run clean");
    return 0;
}
"""


def build(tmp):
    lib = Path(tmp) / "libv2n_shim.so"
    base = [CXX, "-std=c++20", "-ffp-contract=off", f"-I{OPS}"]
    subprocess.run(base + ["-O2", "-shared", "-fPIC", str(OPS / "v2_cfogncc_shim.cpp"), "-o", str(lib)], check=True)
    main = Path(tmp) / "asan_main.cpp"
    main.write_text(f'#include "{OPS / "v2_cfogncc_shim.cpp"}"\n' + ASAN_MAIN)
    exe = Path(tmp) / "asan_main"
    subprocess.run(base + ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", str(main), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, f"AddressSanitizer run failed:\n{out.stdout}\n{out.stderr[-4000:]}"
    print(out.stdout.strip())
    return lib


def smooth_map(n, seed):
    """uint8 map-like image: blurred noise (hills), roads (lines), blocks, so CFOG has edges at several scales."""
    r = np.random.default_rng(seed)
    a = cv2.GaussianBlur(r.normal(size=(n, n)).astype(np.float32), (0, 0), 6)
    a = (a - a.min()) / (np.ptp(a) + 1e-9) * 120 + 40
    for _ in range(max(3, n // 40)):
        x0, y0, x1, y1 = r.integers(0, n, 4)
        cv2.line(a, (int(x0), int(y0)), (int(x1), int(y1)), float(r.integers(20, 230)), int(r.integers(1, 4)))
    for _ in range(max(3, n // 30)):
        x, y = r.integers(0, n - 12, 2)
        a[y:y + int(r.integers(4, 12)), x:x + int(r.integers(4, 12))] = float(r.integers(10, 250))
    return np.clip(a + r.normal(0, 3, a.shape), 0, 255).astype(np.uint8)


def footprint(h, w, angle):
    """Rotated footprint mask eroded as Cfog.one does."""
    m = np.zeros((h, w), np.uint8)
    box = cv2.boxPoints(((w / 2, h / 2), (w * 0.8, h * 0.8), angle)).astype(np.int32)
    cv2.fillPoly(m, [box], 1)
    return cv2.erode(m, np.ones((5, 5), np.uint8)).astype(np.float32)


def case(n, h, w, r, c, seed, zero_block=None, feat=CF.cfog, angle=17.0):
    img = smooth_map(n, seed)
    if zero_block:
        y0, y1, x0, x1 = zero_block
        img[y0:y1, x0:x1] = 0
    patch = img[r:r + h, c:c + w].copy()
    fm = feat(torch.from_numpy(img))
    q = feat(torch.from_numpy(patch))
    sq = torch.zeros(fm.shape[1:])
    for k in range(len(fm)):
        sq += fm[k] ** 2
    mask = torch.from_numpy(footprint(h, w, angle))
    return fm, sq, q, mask


def oracle(fm, q, mask):
    """masked_ncc in float64."""
    C, H, W = fm.shape
    fm, q, mask = fm.double(), q.double(), mask.double()
    n = mask.sum()
    qz = (q - (q * mask).sum((1, 2), keepdim=True) / n) * mask
    Fk = torch.conj(torch.fft.rfft2(mask, s=(H, W)))
    num = sum(torch.fft.irfft2(torch.fft.rfft2(fm[c]) * torch.conj(torch.fft.rfft2(qz[c], s=(H, W))), s=(H, W)) for c in range(C))
    var = torch.fft.irfft2(torch.fft.rfft2((fm ** 2).sum(0)) * Fk, s=(H, W))
    for c in range(C):
        var = var - torch.fft.irfft2(torch.fft.rfft2(fm[c]) * Fk, s=(H, W)) ** 2 / n
    h, w = mask.shape
    return (num / torch.sqrt(var.clamp_min(1e-6) * (qz ** 2).sum()))[:H - h + 1, :W - w + 1].float()


def top(ncc, allow=None, nms=5):
    allow = torch.ones_like(ncc, dtype=torch.bool) if allow is None else allow
    ix, iy, v = CF.peaks(ncc, allow, nms, 20)
    return ix, iy, v


def same_peaks(a, b, tol):
    """Same 20 positions in the same order; or the same set where every rank that differs is a near tie (values within tol)."""
    if torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]):
        return True
    sa, sb = set(zip(a[0].tolist(), a[1].tolist())), set(zip(b[0].tolist(), b[1].tolist()))
    return sa == sb and bool(((a[2] - b[2]).abs() < tol).all())


def check_exact():
    # (n, h, w, planted row, col, seed, tile T, zero block, label)
    cases = [(300, 23, 31, 100, 120, 0, 128, None, "n=300 23x31"),
             (301, 57, 57, 0, 0, 1, 256, None, "odd n=301, query at the top-left corner"),
             (333, 40, 61, 333 - 40, 333 - 61, 2, 128, None, "n=333, query at the bottom-right corner"),
             (420, 70, 70, 150, 200, 3, 256, (0, 420, 0, 150), "n=420, all-zero strip of the map"),
             (420, 40, 40, 300, 300, 3, 128, (0, 420, 0, 260), "n=420, all-zero columns 0..260: whole tiles skipped"),
             (511, 120, 99, 200, 50, 4, 512, None, "n=511 120x99, T=512 (one tile row)"),
             (700, 61, 83, 300, 400, 5, 256, None, "n=700 61x83, T=256"),
             (520, 100, 100, 211, 213, 6, None, None, "n=520 100x100, auto tile")]
    worst = 0.0
    for n, h, w, r, c, seed, T, zb, label in cases:
        fm, sq, q, mask = case(n, h, w, r, c, seed, zb)
        Ho, Wo = n - h + 1, n - w + 1
        ref = N2.masked_ncc_v2(fm, sq, q, mask, Ho, Wo, impl="full")
        orc = oracle(fm, q, mask)
        ref_err = (ref - orc).abs().max().item()
        pr = top(ref)
        row = [f"{label}: full vs float64 oracle {ref_err:.1e}"]
        for name, kw in (("tiled kernels", dict(use_kernels=True)), ("tiled torch", dict(use_kernels=False))):
            st = {}
            out = N2.masked_ncc_v2(fm, sq, q, mask, Ho, Wo, impl="tiled", T=T, tiles_per_batch=3, stats=st, **kw)
            d = (out - ref).abs().max().item()
            do = (out - orc).abs().max().item()
            ok = same_peaks(top(out), pr, 2e-5)
            # in an all-zero region the variance is clamped and masked_ncc returns FFT rounding noise (up to ~1e-3 at n=420) where the float64
            # oracle gives 0; there the criterion is "no farther from the oracle than masked_ncc is"
            assert out.shape == ref.shape and (d < 1e-5 or (zb and do <= ref_err + 1e-6)) and ok, f"{label} {name}: diff {d}, peaks same {ok}"
            assert out.isfinite().all()
            worst = max(worst, d)
            row.append(f"{name} vs full {d:.1e} (vs oracle {do:.1e}, {st['kept']}/{st['tiles']} tiles, {st['zero']} zero), peaks same {ok}")
        # the planted place is the best peak when the mask is inside the image
        assert (int(pr[1][0]), int(pr[0][0])) == (r, c), f"{label}: best peak {(int(pr[1][0]), int(pr[0][0]))} not at {(r, c)}"
        print("; ".join(row))
    # kernels == pure-torch tiled math, tighter
    fm, sq, q, mask = case(300, 23, 31, 100, 120, 0)
    a = N2.masked_ncc_v2(fm, sq, q, mask, impl="tiled", T=128, tiles_per_batch=2, use_kernels=True)
    b = N2.masked_ncc_v2(fm, sq, q, mask, impl="tiled", T=128, tiles_per_batch=2, use_kernels=False)
    dk = (a - b).abs().max().item()
    assert dk < 2e-6, f"kernel vs torch tiled {dk}"
    print(f"tiled kernels vs the pure-torch tiled oracle: max diff {dk:.1e}")
    # structural features (no fused sq): sq computed inside, 8 channels
    fm, sq, q, mask = case(260, 33, 29, 90, 70, 7, feat=CF.structural)
    ref = N2.masked_ncc_v2(fm, None, q, mask, impl="full")
    out = N2.masked_ncc_v2(fm, None, q, mask, impl="tiled", T=128)
    d = (out - ref).abs().max().item()
    assert d < 1e-5 and same_peaks(top(out), top(ref), 2e-5), f"structural diff {d}"
    print(f"structural 8 channels: tiled vs full max diff {d:.1e}, peaks same")
    # allow circle: tiles with no allowed output are skipped (-inf), allowed outputs identical
    n, h, w = 400, 40, 50
    fm, sq, q, mask = case(n, h, w, 180, 150, 8)
    Ho, Wo = n - h + 1, n - w + 1
    yy, xx = torch.meshgrid(torch.arange(Ho), torch.arange(Wo), indexing="ij")
    allow = (yy - Ho / 2) ** 2 + (xx - Wo / 2) ** 2 <= (Ho / 2) ** 2
    ref = N2.masked_ncc_v2(fm, sq, q, mask, Ho, Wo, impl="full")
    st = {}
    out = N2.masked_ncc_v2(fm, sq, q, mask, Ho, Wo, impl="tiled", allow=allow, T=128, stats=st)
    d = (out[allow] - ref[allow]).abs().max().item()
    assert st["skipped"] > 0 and d < 1e-5 and same_peaks(top(out, allow), top(ref, allow), 2e-5), f"allow: diff {d}, {st}"
    assert torch.isinf(out[~allow]).any() and not torch.isinf(out[allow]).any()
    z_ref = float((top(ref, allow)[2][0] - ref[allow].mean()) / ref[allow].std())
    z_out = float((top(out, allow)[2][0] - out[allow].mean()) / out[allow].std())
    print(f"allow circle: {st['skipped']}/{st['tiles']} tiles skipped, diff inside {d:.1e}, z {z_ref:.4f} vs {z_out:.4f}")
    return worst


def check_mixed():
    for n, h, w, r, c, seed, T in ((300, 23, 31, 100, 120, 0, 128), (420, 70, 70, 150, 200, 3, 256), (520, 100, 100, 211, 213, 6, 256)):
        fm, sq, q, mask = case(n, h, w, r, c, seed)
        Ho, Wo = n - h + 1, n - w + 1
        ref = N2.masked_ncc_v2(fm, sq, q, mask, Ho, Wo, impl="full")
        for k in (True, False):
            st = {}
            out = N2.masked_ncc_v2(fm, sq, q, mask, Ho, Wo, impl="tiled_mixed", T=T, tiles_per_batch=3, stats=st, use_kernels=k)
            d = (out - ref).abs()
            pa, pb = top(ref), top(out)
            n_same = len(set(zip(pa[0].tolist(), pa[1].tolist())) & set(zip(pb[0].tolist(), pb[1].tolist())))
            best_same = (int(pa[0][0]), int(pa[1][0])) == (int(pb[0][0]), int(pb[1][0]))
            assert torch.isfinite(out).all() and d.max() < 0.05 and best_same, f"mixed n={n}: diff {d.max()}"
            print(f"tiled_mixed {'kernels' if k else 'torch'} n={n} {h}x{w}: max abs dev {d.max():.1e}, mean {d.mean():.1e}, top-20 positions shared "
                  f"{n_same}/20, ordered identical {torch.equal(pa[0], pb[0]) and torch.equal(pa[1], pb[1])}, best peak same {best_same}, "
                  f"fallbacks {st['half_fallbacks']}, scales sm={st['sm']:.3g} sq={st['sq_scale']:.3g}")


def check_plan():
    p = N2.plan(5184, 128, 128)
    assert p["tiles"] > p["kept"] > 0 and p["tiled"]["flops"] < p["full"]["flops"], p
    print(f"plan(5184, 128, 128): T={p['T']} tiles {p['tiles']} kept {p['kept']}, full {p['full']['flops']:.2e} flops {p['full']['bytes']:.2e} B, "
          f"tiled {p['tiled']['flops']:.2e} flops {p['tiled']['bytes']:.2e} B")


if __name__ == "__main__":
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as t:
        V2.use_cpu_shim(build(t))
        check_exact()
        check_mixed()
        check_plan()
    print("cfogncc_v2 ok")
