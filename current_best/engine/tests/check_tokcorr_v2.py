"""Checks coarse/rankers/tokcorr_v2.py and cuda_ops/v2_tokcorr.cu on a CPU, small sizes only.

  python tests/check_tokcorr_v2.py        -> "tokcorr_v2 ok"

Part A: every MapFFTv2 version against the baseline MapFFT (and the baseline against F.conv2d): max abs / rel diff, top-200 peak agreement, z change;
        the two half versions emulate the fp16 / bf16 storage rounding on the CPU and only report their deviation (asserted under loose bounds).
        Tile skipping: exact on allowed outputs; the saved fraction at realistic geometry is printed.
Part B: the fused re-rank kernel (CPU shim build, driven by cuda_ops/v2_tokcorr.py) against windows_at + rerank_robust, random data, edge spots,
        nvalid odd, ties; plus an AddressSanitizer / UBSan run at awkward sizes.
Not checked here: NVRTC compilation, GPU speed, bmm(out_dtype=float32) on CUDA, TF32 / tensor-core rounding.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coarse.rankers.dino_tokens as DT  # noqa: E402
from coarse.rankers import tokcorr_v2 as TV  # noqa: E402
from cuda_ops import v2_tokcorr  # noqa: E402

OPS = ROOT / "cuda_ops"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"

ASAN_MAIN = r"""
#include <cstdio>
#include <random>
#include <vector>
template <class... T> static bool run(const char* k, dim3 g, dim3 b, T... v) {
    void* a[] = {(void*)&v...};
    const char* e = shim_run(k, g.x, g.y, g.z, b.x, b.y, b.z, a);
    if (e) std::printf("%s: %s\n", k, e);
    return e == nullptr;
}
int main() {
    std::mt19937 rng(1);
    std::normal_distribution<float> N(0.f, 1.f);
    struct Case { int C, n, H, W, K, bt; };
    for (Case cs : {Case{3, 1, 4, 4, 2, 32}, Case{5, 2, 3, 7, 3, 64}, Case{7, 7, 20, 25, 5, 64}, Case{4, 47, 60, 70, 2, 256}, Case{6, 9, 5, 5, 4, 128}}) {
        const int nn = cs.n * cs.n, pad = cs.n - 1;
        std::vector<float> P(cs.C * nn), m(nn), M(cs.C * cs.H * cs.W), out(cs.K);
        std::vector<_Float16> Mh(M.size());
        for (auto& v : P) v = N(rng);
        for (auto& v : M) v = N(rng);
        for (size_t i = 0; i < M.size(); ++i) Mh[i] = (_Float16)M[i];
        for (auto& v : m) v = (rng() % 3) ? 1.f : 0.f;
        m[0] = 1.f;
        std::vector<int> ys(cs.K), xs(cs.K);
        for (int i = 0; i < cs.K; ++i) { ys[i] = (int)(rng() % (cs.H + pad)); xs[i] = (int)(rng() % (cs.W + pad)); }
        if (!run("rerank_robust_kernel", dim3(cs.K), dim3(cs.bt), (const float*)P.data(), (const float*)m.data(), (const float*)M.data(), (const int*)ys.data(),
                 (const int*)xs.data(), out.data(), cs.C, cs.n, cs.H, cs.W, pad, 0.5f)) return 1;
        if (!run("rerank_robust_kernel_f16", dim3(cs.K), dim3(cs.bt), (const float*)P.data(), (const float*)m.data(), (const unsigned short*)Mh.data(),
                 (const int*)ys.data(), (const int*)xs.data(), out.data(), cs.C, cs.n, cs.H, cs.W, pad, 0.3f)) return 1;
    }
    std::puts("asan run clean");
    return 0;
}
"""


def build(tmp):
    lib = Path(tmp) / "libv2_tokcorr_shim.so"
    base = [CXX, "-std=c++20", "-ffp-contract=off", f"-I{OPS}"]
    subprocess.run(base + ["-O2", "-shared", "-fPIC", str(OPS / "v2_tokcorr_shim.cpp"), "-o", str(lib)], check=True)
    main = Path(tmp) / "asan_main.cpp"
    main.write_text(f'#include "{OPS / "v2_tokcorr_shim.cpp"}"\n' + ASAN_MAIN)
    exe = Path(tmp) / "asan_main"
    subprocess.run(base + ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", str(main), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, f"AddressSanitizer run failed:\n{out.stdout}\n{out.stderr[-4000:]}"
    print(out.stdout.strip())
    return lib


def structured(C, H, W, seed, n=9):
    """Smooth random unit tokens (C, H, W) and a photo cut from them (plus noise): the best peak is known."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(C, H, W, generator=g)
    x = F.avg_pool2d(x[None], 5, 1, 2)[0]
    x = F.normalize(x, dim=0)
    y0, x0 = H // 3, W // 2
    K = x[:, y0:y0 + n, x0:x0 + n].clone() + 0.05 * torch.randn(C, n, n, generator=g)
    return x, F.normalize(K, dim=0), (y0, x0)


def peak_stats(S, allow, k=200, nms=2):
    ix, iy, v = DT.peaks(S, allow, nms, k)
    z = float((v[0] - v.mean()) / v.std().clamp(min=1e-9))
    return set(zip(ix.tolist(), iy.tolist())), z


def check_A():
    old_tile = DT.TILE
    DT.TILE = 32                                  # several tiles at small sizes
    try:
        C, H, W, n = 16, 70, 85, 9
        M, K0, _ = structured(C, H, W, 0, n)
        Ks = [K0, F.normalize(K0 + 0.1 * torch.randn(C, n, n), dim=0), K0.flip(2).contiguous(), F.normalize(torch.randn(C, 7, 7), dim=0)[:, :, :]]
        Ks = [Ks[0], Ks[1], Ks[2], Ks[3]]
        base = DT.MapFFT(M, group=3)
        ref = base.many(Ks)
        for K, r in zip(Ks, ref):
            c = F.conv2d(M[None], K[None], padding=K.shape[-1] - 1)[0, 0]
            assert (c - r).abs().max() < 2e-4, "baseline vs conv2d"
        allow = {n_: torch.ones(H + n_ - 1, W + n_ - 1, dtype=torch.bool) for n_ in (7, 9)}
        pk0 = [peak_stats(r, allow[r.shape[0] - H + 1]) for r in ref]
        print(f"A: baseline vs conv2d ok; tiles {base.ny}x{base.nx}, T={base.T}")
        bounds = {"planar": 5e-5, "planar3m": 5e-5, "planar_tf32": 5e-5, "half": 5e-3, "half_bf16": 5e-2}
        for impl in ("bmm", "planar", "planar3m", "planar_tf32", "half", "half_bf16"):
            for cache in (True, False):
                if impl == "half" and not cache:
                    continue
                f = TV.MapFFTv2(M, impl=impl, group=3, cache=cache)
                out = f.many(Ks)
                scale = max(r.abs().max().item() for r in ref)
                d = max((a - b).abs().max().item() for a, b in zip(out, ref))
                rel = d / scale
                pk = [peak_stats(r, allow[r.shape[0] - H + 1]) for r in out]
                agree = sum(len(a[0] & b[0]) / max(1, len(b[0])) for a, b in zip(pk, pk0)) / len(pk)
                dz = max(abs(a[1] - b[1]) for a, b in zip(pk, pk0))
                kind = TV.VERSIONS[impl][0]
                print(f"A: {impl:12s} cache={cache!s:5s} [{kind:7s}] max abs {d:.2e} rel-to-max {rel:.2e} top-200 agreement {agree:.3f} max |dz| {dz:.4f}")
                if impl in ("bmm", "planar", "planar3m"):
                    assert rel < 5e-6 and agree == 1.0, f"{impl} must be exact"
                else:
                    assert rel < bounds[impl], f"{impl}: deviation {rel}"
        # half variants: other scale mode, and the fp16-output fallback emulation
        for kw in (dict(impl="half", scale="l1"), dict(impl="half", scale="l1", cache=False), dict(impl="half", emulate_fp16_out=True)):
            f = TV.MapFFTv2(M, group=3, **kw)
            out = f.many(Ks)
            rel = max((a - b).abs().max().item() for a, b in zip(out, ref)) / max(r.abs().max().item() for r in ref)
            print(f"A: half {kw} rel-to-max {rel:.2e}")
            assert rel < 3e-2
        # tile skipping: exact on allowed outputs
        for impl in ("bmm", "planar", "planar3m", "half"):
            cx, cy, R = W / 2, H / 2, 18
            amasks = [TV.circle_allow(H, W, K.shape[-1], R, (cy, cx)) for K in Ks]
            f = TV.MapFFTv2(M, impl=impl, group=3, allow_tiles=[a for a in amasks])
            out = f.many(Ks)
            tol = 5e-3 if impl == "half" else 5e-6
            for o, r, a in zip(out, ref, amasks):
                assert (o - r)[a].abs().max() < tol * r.abs().max() + 1e-9, f"tile skip {impl}"
            print(f"A: tile skip {impl:7s}: tiles kept {f.nt}/{f.ny * f.nx} ({f.tile_fraction:.2f}), allowed outputs match the baseline")
        # zero active tiles
        f = TV.MapFFTv2(M, impl="planar", allow_tiles=lambda ny, nx, B: torch.zeros(ny, nx, dtype=torch.bool))
        assert all((o == 0).all() for o in f.many(Ks[:2]))
        # many() called twice and with a larger kernel later (re-prepare)
        f = TV.MapFFTv2(M, impl="planar", group=2)
        a = f.many([Ks[3]])[0]
        b = f.many([Ks[0]])[0]
        assert (a - ref[3]).abs().max() < 1e-4 and (b - ref[0]).abs().max() < 1e-4
    finally:
        DT.TILE = old_tile


def tile_saving():
    """Fraction of tiles skipped at realistic geometry (T = 256: n up to 47): crop radius 5.2 / 6 / 7 km, circle 5 km, token = 7 m at L0 up to 17 m at L3."""
    print("A: tile skipping at realistic geometry (circle radius 5 km centred in the crop; T=256, kernel 47):")
    for tok_m in (7.0, 10.9, 17.1):
        row = []
        for R in (5.2, 6.0, 7.0):
            side = int(round(2 * R * 1000 / tok_m))
            allow = TV.circle_allow(side, side, 47, 5000 / tok_m)
            g = TV.geometry(side, side, 46)
            tm = TV.tile_mask_from_allow(allow, g["B"], g["ny"], g["nx"])
            row.append(f"R={R}km {side}tok {g['ny']}x{g['nx']} tiles: skip {1 - tm.float().mean().item():.0%}")
        print(f"   token {tok_m:5.1f} m: " + "; ".join(row))


def reference(P, m, M, ys, xs, pad, q):
    n = P.shape[-1]
    return torch.cat([DT.rerank_robust(P, m, DT.windows_at(M, ys[i:i + 25], xs[i:i + 25], n, pad), q) for i in range(0, len(ys), 25)])


def check_B(lib):
    v2_tokcorr.use_cpu_shim(lib, threads=64)
    o = v2_tokcorr.ops("cpu")
    g = torch.Generator().manual_seed(3)
    worst = 0.0
    for C, n, H, W, K in ((16, 9, 30, 33, 40), (8, 5, 12, 11, 30), (16, 1, 9, 9, 6), (12, 13, 20, 15, 40), (8, 47, 60, 55, 3)):
        pad = n - 1
        P = torch.randn(C, n, n, generator=g)
        m = (torch.rand(1, n, n, generator=g) > 0.35).float()
        m[0, 0, 0] = 1
        M = torch.randn(C, H, W, generator=g)
        ys = torch.randint(0, H + pad, (K,), generator=g)           # spots over the whole score map: crop edges and corners included
        xs = torch.randint(0, W + pad, (K,), generator=g)
        ys[0], xs[0], ys[-1], xs[-1] = 0, 0, H + pad - 1, W + pad - 1
        for q in (0.5, 0.25, 1.0):
            ref = reference(P, m, M, ys, xs, pad, q)
            got = o.rerank_robust(P, m, M, ys, xs, pad, q)
            rel = ((got - ref).abs() / ref.abs().clamp(min=0.1 * ref.abs().max().item())).max().item()
            worst = max(worst, rel)
            assert rel < 2e-5, f"fused vs torch: n={n} q={q} rel {rel} nvalid={int(m.sum())}"
            Mh = M.half()
            got16 = o.rerank_robust(P, m, Mh, ys, xs, pad, q)
            ref16 = reference(P, m, Mh.float(), ys, xs, pad, q)
            rel16 = ((got16 - ref16).abs() / ref16.abs().clamp(min=0.1 * ref16.abs().max().item())).max().item()
            assert rel16 < 2e-5, f"fp16 map: rel {rel16}"
    # ties: integer-valued data gives many exactly equal dot products; the mean must still match torch.topk
    C, n, H, W, K = 8, 7, 14, 14, 30
    pad = n - 1
    P = torch.randint(-1, 2, (C, n, n), generator=g).float()
    m = torch.ones(1, n, n)
    m[0, ::3, 1] = 0
    M = torch.randint(-1, 2, (C, H, W), generator=g).float()
    ys, xs = torch.randint(0, H + pad, (K,), generator=g), torch.randint(0, W + pad, (K,), generator=g)
    for q in (0.5, 0.3):
        ref = reference(P, m, M, ys, xs, pad, q)
        got = o.rerank_robust(P, m, M, ys, xs, pad, q)
        assert (got - ref).abs().max() < 1e-5, f"ties: {(got - ref).abs().max()}"
    # all-zero windows (spot far outside the crop): every value 0
    got = o.rerank_robust(P, m, M, torch.tensor([0]), torch.tensor([0]), pad, 0.5)
    assert torch.isfinite(got).all()
    got = o.rerank_robust(P, m, M, torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long), pad, 0.5)
    assert got.numel() == 0
    print(f"B: fused re-rank == windows_at + rerank_robust, worst difference relative to max(|score|, 0.1 max|score|) {worst:.1e} (fp32 map and fp16 map, q 0.5 / 0.25 / 1.0, ties ok)")
    # wrapper, torch impl (the fused path through the wrapper on cpu goes via ops(M.device), which is the shim here)
    P = torch.randn(8, 5, 5, generator=g)
    m = torch.ones(1, 5, 5)
    M = torch.randn(8, 10, 10, generator=g)
    ys, xs = torch.randint(0, 14, (7,), generator=g), torch.randint(0, 14, (7,), generator=g)
    a = TV.rerank_robust_v2(P, m, M, ys, xs, 4, 0.5, impl="torch")
    b = TV.rerank_robust_v2(P, m, M, ys, xs, 4, 0.5, impl="fused")
    assert TV.rerank_robust_v2.last_impl == "fused" and (a - b).abs().max() < 1e-5
    v2_tokcorr.use_cpu_shim(None)


def check_plan():
    r = TV.plan(1430, 1430, 47, 19, 8, "bmm")
    h = TV.plan(1430, 1430, 47, 19, 8, "half")
    assert h["cache_bytes"] * 2 == r["cache_bytes"] and r["passes"] == 3
    print(f"plan: 1430-token crop, n=47: bmm cache {r['cache_bytes'] / 1e9:.2f} GB x {r['passes']} passes (19 versions, group 8); half {h['cache_bytes'] / 1e9:.2f} GB")


if __name__ == "__main__":
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        check_B(lib)
    check_A()
    tile_saving()
    check_plan()
    print("tokcorr_v2 ok")
