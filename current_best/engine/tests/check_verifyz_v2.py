"""Checks nadirx/verify_v2.py (GPU verify_z) against the original verify_z, on a CPU (no GPU needed):

  python tests/check_verifyz_v2.py          -> "verifyz_v2 ok"        (about 2-4 minutes; --quick for fewer cases)

1. the warp: OpenCV's table, the "fixed5" warp against cv2.remap with its fixed-point maps (bit exact), the auto-detected warp against
   cv2.warpPerspective on this build (pixels that differ), the nearest-neighbour mask.
2. the CUDA kernel cuda_ops/v2_verifyz.cu built with cpu_shim.h: an AddressSanitizer run at awkward sizes (tiny crops, shifts larger than the
   crop, empty regions), then the "fused" version through that CPU build.
3. z of "torch" and "fused" against the original for >= 30 placements (a textured 600 x 800 crop, a 200 x 250 query cut from it with a mild
   homography; true, slightly wrong, wrong and far placements; NaN cases): max |dz|, NaN pattern; and verify_z_many against single calls.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cuda_ops  # noqa: E402
import cuda_ops.v2_verifyz as VK  # noqa: E402
from nadirx import verify_v2 as V  # noqa: E402

OPS = ROOT / "cuda_ops"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"
TOL = 1e-3
FUSED_SUBSET = {"s0 true", "s0 off 3px", "s0 off 25px", "s0 wrong 170px", "s1 true", "s1 wrong 170px"}   # the kernel runs through the slow CPU build

ASAN_MAIN = r"""
#include <cstdio>
#include <random>
#include <vector>
int main() {
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> U(0.f, 1.f);
    const int shifts[50] = {0,0, 16,0, 11,11, 0,16, -11,11, -16,0, -11,-11, 0,-16, 11,-11, 24,0, 17,17, 0,24, -17,17, -24,0, -17,-17, 0,-24, 17,-17,
                            32,0, 23,23, 0,32, -23,23, -32,0, -23,-23, 0,-32, 23,-23};
    // candidates: tiny, 1 x 1, narrower than the shifts, odd sizes
    const int dims[5][2] = {{5, 7}, {1, 1}, {40, 33}, {17, 64}, {70, 90}};
    std::vector<float> Fq, Fc; std::vector<unsigned char> M; std::vector<int> desc;
    int offF = 0, offM = 0;
    for (auto& d : dims) {
        int h = d[0], w = d[1];
        desc.insert(desc.end(), {h, w, offF, offM});
        for (int i = 0; i < 9 * h * w; ++i) { Fq.push_back(U(rng)); Fc.push_back(U(rng)); }
        for (int i = 0; i < h * w; ++i) M.push_back(U(rng) > 0.2f);
        offF += 9 * h * w; offM += h * w;
    }
    std::vector<float> out(5 * 25 * 9); std::vector<int> cnt(5 * 25);
    const float* pq = Fq.data(); const float* pc = Fc.data(); const unsigned char* pm = M.data(); const int* pd = desc.data(); const int* ps = shifts;
    float* po = out.data(); int* pn = cnt.data();
    void* a[] = {&pq, &pc, &pm, &pd, &ps, &po, &pn};
    const char* e = v2vz_shim_run("v2vz_ncc", 225, 5, 1, 256, 1, 1, a);
    if (e) { std::printf("%s\n", e); return 1; }
    std::printf("asan run clean (count of the 70 x 90 candidate at shift 0: %d)\n", cnt[4 * 25]);
    return 0;
}
"""


def build(tmp):
    base = [CXX, "-std=c++20", "-ffp-contract=off", f"-I{OPS}"]
    libs = {}
    for nm, src in (("geoloc", "shim_api.cpp"), ("v2vz", "v2_verifyz_shim.cpp")):
        libs[nm] = Path(tmp) / f"lib{nm}_shim.so"
        subprocess.run(base + ["-O2", "-shared", "-fPIC", "-DRT=64", str(OPS / src), "-o", str(libs[nm])], check=True)
    main = Path(tmp) / "asan_main.cpp"
    main.write_text(f'#include "{OPS / "v2_verifyz_shim.cpp"}"\n' + ASAN_MAIN)
    exe = Path(tmp) / "asan_main"
    subprocess.run(base + ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", str(main), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, f"AddressSanitizer run failed:\n{out.stdout}\n{out.stderr[-4000:]}"
    print(out.stdout.strip())
    return libs


# ------------------------------------------------------------------------------------------------------------------------------------
def crop(rng, h, w):
    """A map-crop-like uint8 image: texture at several scales plus line features."""
    img = np.zeros((h, w), np.float32)
    for s, a in ((64, 1.0), (24, .6), (8, .4), (3, .25)):
        r = rng.random((h // s + 3, w // s + 3)).astype(np.float32)
        img += a * cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(40):
        p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(img, p, (p[0] + int(rng.integers(-80, 80)), p[1] + int(rng.integers(-80, 80))), float(rng.random() * 2), 2)
    img = (img - img.min()) / (img.max() - img.min())
    return np.clip(img * 230 + 10 + rng.normal(0, 1.5, (h, w)), 1, 255).astype(np.uint8)


def scene(seed, ch=600, cw=800, qh=200, qw=250):
    """-> (gray crop, query cut from it, the true homography query -> crop)."""
    rng = np.random.default_rng(seed)
    g = crop(rng, ch, cw)
    ang, s = rng.uniform(-0.15, 0.15), rng.uniform(0.9, 1.15)
    H0 = np.array([[s * np.cos(ang), -s * np.sin(ang), rng.uniform(20, cw - 1.4 * qw - 20)], [s * np.sin(ang), s * np.cos(ang), rng.uniform(20, ch - 1.4 * qh - 20)],
                   [rng.uniform(-3e-5, 3e-5), rng.uniform(-3e-5, 3e-5), 1.0]])
    q = cv2.warpPerspective(g, np.linalg.inv(H0), (qw, qh), flags=cv2.INTER_LINEAR)
    return g, q, H0


def shifted(H, dx, dy, s=1.0, ang=0.0):
    A = np.array([[s * np.cos(ang), -s * np.sin(ang), dx], [s * np.sin(ang), s * np.cos(ang), dy], [0, 0, 1.0]])
    return A @ H


# ------------------------------------------------------------------------------------------------------------------------------------
def check_warp():
    rng = np.random.default_rng(0)
    # 1. OpenCV's 8-bit bilinear table = what cv2.remap uses (all 1024 phases, random pixels)
    T = V._tab("cpu").numpy().astype(np.int64)
    idx = np.arange(1024)
    bad = 0
    for _ in range(10):
        img = rng.integers(0, 256, (40, 50), dtype=np.uint8)
        xy = np.zeros((1, 1024, 2), np.int16)
        xy[..., 0], xy[..., 1] = rng.integers(0, 48, 1024), rng.integers(0, 38, 1024)
        out = cv2.remap(img, xy, idx.astype(np.uint16)[None], cv2.INTER_LINEAR)[0]
        sx, sy = xy[0, :, 0].astype(int), xy[0, :, 1].astype(int)
        v = np.stack([img[sy, sx], img[sy, sx + 1], img[sy + 1, sx], img[sy + 1, sx + 1]], 1).astype(np.int64)
        bad += int((np.clip(((T[idx] * v).sum(1) + 16384) >> 15, 0, 255) != out).sum())
    assert bad == 0, f"bilinear table differs from cv2.remap at {bad} samples"
    # 2. the fixed-point warp against cv2.remap fed with the same fixed-point coordinates, incl. out-of-image taps (bit exact)
    tot = 0
    for k in range(6):
        g, q, H0 = scene(100 + k, 300, 400, 120, 160)
        H = shifted(H0, rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(0.8, 1.2), rng.uniform(-0.4, 0.4))
        Mi = [float(x) for x in V._inverse(H).reshape(-1)]
        X, Y = V._coords(Mi, 300, 400, False, "cpu")
        m1 = (X >> 5).clamp(-32768, 32767).numpy().astype(np.int16)
        m2 = (Y >> 5).clamp(-32768, 32767).numpy().astype(np.int16)
        ph = (((Y & 31) * 32) + (X & 31)).numpy().astype(np.uint16)
        ref = cv2.remap(q, np.stack([m1, m2], -1), ph, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mine = V.warp_linear(q, H, 300, 400, "cpu", "fixed5").numpy()
        assert (ref == mine).all(), "fixed5 warp differs from cv2.remap with the same fixed-point maps"
        tot += ref.size
    print(f"warp: bilinear table and fixed5 warp bit-exact against cv2.remap ({tot} px)")
    # 3. the warp this cv2 build really does, and the nearest mask
    print(f"  detected cv2.warpPerspective arithmetic: {V._detect_mode()} (probe errors {V._MODE['err']}), cv2 {cv2.__version__}")
    bad, tot, mb, ties = 0, 0, 0, 0
    for k in range(12):
        g, q, H0 = scene(200 + k)
        H = shifted(H0, rng.uniform(-80, 80), rng.uniform(-60, 60), rng.uniform(0.85, 1.2), rng.uniform(-0.5, 0.5))
        ref = cv2.warpPerspective(q, H, (800, 600), flags=cv2.INTER_LINEAR)
        mine = V.warp_linear(q, H, 600, 800, "cpu").numpy()
        d = ref != mine
        bad += int(d.sum())
        tot += int((ref > 0).sum())
        m1 = cv2.warpPerspective((q > 0).astype(np.uint8), H, (800, 600), flags=cv2.INTER_NEAREST) > 0
        mb += int((m1 != V.warp_nearest_mask(torch.from_numpy(q > 0), H, 600, 800, "cpu").numpy()).sum())
    print(f"  warp vs cv2.warpPerspective: {bad} differing px of {tot} non-zero px (max 1 level), nearest mask: {mb} differing px")
    assert bad <= 1e-5 * tot + 5 and mb == 0


def check_kernel_direct():
    """The kernel against a float64 numpy NCC on random features, including shifts that leave the crop."""
    rng = np.random.default_rng(5)
    K = VK.ops("cpu")
    for (h, w) in ((60, 70), (45, 130), (13, 17)):
        Fq, Fc = rng.random((9, h, w)).astype(np.float32), rng.random((9, h, w)).astype(np.float32)
        Fq[:, :, : w // 3] *= 0.2
        M = rng.random((h, w)) > 0.3
        d = torch.tensor([[h, w, 0, 0]], dtype=torch.int32)
        sh = torch.tensor(V.SHIFTS, dtype=torch.int32)
        o = torch.empty((1, 25, 9)); c = torch.empty((1, 25), dtype=torch.int32)
        K.ncc(torch.from_numpy(Fq.reshape(-1).copy()), torch.from_numpy(Fc.reshape(-1).copy()), torch.from_numpy(M.reshape(-1).astype(np.uint8)), d, sh, o, c, 1)
        mx = 0.0
        for s, (dx, dy) in enumerate(V.SHIFTS):
            Fs, Ms = np.roll(np.roll(Fq, dy, 1), dx, 2), np.roll(np.roll(M, dy, 0), dx, 1)
            if dy > 0: Ms[:dy] = False
            elif dy < 0: Ms[dy:] = False
            if dx > 0: Ms[:, :dx] = False
            elif dx < 0: Ms[:, dx:] = False
            assert int(c[0, s]) == int(Ms.sum()), "kernel count"
            if Ms.sum() < 2:
                continue
            for ch in range(9):
                a, b = Fs[ch][Ms].astype(np.float64), Fc[ch][Ms].astype(np.float64)
                a -= a.mean(); b -= b.mean()
                dd = np.sqrt((a * a).sum() * (b * b).sum())
                mx = max(mx, abs(float(o[0, s, ch]) - ((a * b).sum() / dd if dd > 0 else 0.0)))
        assert mx < 2e-6, f"kernel NCC differs from float64 by {mx}"
    print(f"kernel: NCC matches float64 (max |d| {mx:.1e} on the last size), counts exact")


def cases(quick):
    """-> list of (name, q, gray, H)."""
    out = []
    n_scene = 3 if quick else 8
    rng = np.random.default_rng(11)
    for k in range(n_scene):
        g, q, H0 = scene(300 + k)
        out.append((f"s{k} true", q, g, H0))
        out.append((f"s{k} off 3px", q, g, shifted(H0, 3, -2)))
        out.append((f"s{k} off 25px", q, g, shifted(H0, 25, 10, 1.03, 0.02)))
        out.append((f"s{k} wrong 170px", q, g, shifted(H0, 170 * rng.choice([-1, 1]), 90)))
        if not quick:
            out.append((f"s{k} scale 1.25", q, g, shifted(H0, 0, 0, 1.25)))
    g, q, H0 = scene(900)
    out.append(("nan: footprint off the crop", q, g, shifted(H0, 2000, 0)))
    qs = np.zeros_like(q); qs[90:110, 120:140] = q[90:110, 120:140]
    out.append(("nan: tiny footprint (400 px)", qs, g, H0))
    qc = np.full_like(q, 120)
    out.append(("flat query", qc, g, H0))
    gz = g.copy(); gz[:, :] = 0
    out.append(("blank map", q, gz, H0))
    out.append(("footprint at the crop corner", q[:60, :70].copy(), g, np.array([[1, 0, 0.], [0, 1, 0], [0, 0, 1]])))
    out.append(("footprint 700 px, mid", q[:25, :28].copy(), g, shifted(H0, 0, 0)))
    return out


def check_z(quick, fused_too=True):
    allc = cases(quick)
    worst = {"torch": (0.0, ""), "fused": (0.0, "")}
    nan_bad = 0
    t_cpu = 0.0
    rows = []
    for name, q, g, H in allc:
        t0 = time.perf_counter()
        zc = V.verify_z_cpu(q, g, H)
        t_cpu += time.perf_counter() - t0
        res = {"cpu": zc}
        for impl in (("torch", "fused") if fused_too else ("torch",)):
            if impl == "fused" and name not in FUSED_SUBSET and not name.startswith(("nan:", "flat", "blank", "footprint")):
                continue                      # the kernel runs through the slow CPU build: a subset of the cases
            z = V.verify_z_v2(q, g, H, impl, "cpu")
            res[impl] = z
            if np.isnan(z) != np.isnan(zc):
                nan_bad += 1
                print(f"  NaN MISMATCH {impl}: {name}: cpu {zc} vs {z}")
            elif np.isfinite(zc):
                dz = abs(z - zc)
                if dz > worst[impl][0]:
                    worst[impl] = (dz, name)
                assert dz <= TOL, f"{impl}: {name}: |dz| = {dz} (cpu {zc}, gpu {z})"
        rows.append((name, res))
    n = len(allc)
    nfin = sum(np.isfinite(r["cpu"]) for _, r in rows)
    print(f"z: {n} placements ({nfin} finite, {n - nfin} NaN), NaN mismatches: {nan_bad}")
    zs = np.array([r["cpu"] for _, r in rows if np.isfinite(r["cpu"])])
    print(f"   z range of the finite cases {zs.min():.2f} .. {zs.max():.2f}")
    for impl, (dz, nm) in worst.items():
        cnt = sum(impl in r for _, r in rows)
        print(f"   {impl}: max |dz| = {dz:.2e} over {cnt} cases (worst: {nm or '-'})")
    assert nan_bad == 0
    # the original function, if the vendored package imports here, equals the copy (so the copy is a valid baseline)
    orig = V._verify_z_original()
    if orig is not V.verify_z_cpu:
        for name, q, g, H in allc[:4]:
            a, b = orig(q, g, np.asarray(H, np.float64)), V.verify_z_cpu(q, g, H)
            assert (np.isnan(a) and np.isnan(b)) or a == b, "verbatim copy differs from the vendored verify_z"
        print("   the verbatim copy equals the vendored ir_engine.verify_z")
    else:
        print("   (vendored ir_engine does not import here: baseline = the verbatim copy)")
    # batched call = single calls
    sel = [c for c in allc if c[0].startswith("s0")]
    q0 = sel[0][1]
    for impl in ("torch", "fused"):
        k = 3 if impl == "torch" else 1
        many = V.verify_z_many(q0, [c[2] for c in sel[:k]] + [allc[-3][2]], [c[3] for c in sel[:k]] + [allc[-3][3]], impl, "cpu")
        one = [V.verify_z_v2(q0, c[2], c[3], impl, "cpu") for c in sel[:k]] + [V.verify_z_v2(q0, allc[-3][2], allc[-3][3], impl, "cpu")]
        for a, b in zip(many, one):
            assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9, f"verify_z_many differs from single calls ({impl}): {many} vs {one}"
    print("   verify_z_many == single calls (torch, fused)")
    print(f"   cpu original: {t_cpu / n * 1000:.0f} ms per call on this laptop")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as t:
        libs = build(t)
        cuda_ops.use_cpu_shim(libs["geoloc"], rt=64)
        VK.use_cpu_shim(libs["v2vz"])
        check_warp()
        check_kernel_direct()
        check_z(quick)
    print("verifyz_v2 ok")
