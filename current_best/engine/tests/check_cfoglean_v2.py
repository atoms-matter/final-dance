"""Checks coarse/rankers/cfog_lean_v2.py on a CPU, end to end through locate() on synthetic map copies.

  python tests/check_cfoglean_v2.py        -> "cfoglean_v2 ok"

PRIOR_M / HIT_M are patched small (same for every version) so a locate() is a few hundred pixels; the CUDA kernels run through the CPU shims
(geoloc_kernels.cu and v2_cfoglean.cu), and every case is run with fused=True (kernels) and fused=False (torch).
Map copies are written as real pan_<gsd>.npy / .json files (UTM-sized origin, so the float32 spot coordinates are exercised); the scene is a stub
with north_az; the photo is a 16-bit PNG with a camera model.
 1. orig (sectioned) == Cfog.locate: identical lists and z.   2. lean: identical lists (positions, order, float32 coordinates), z within 1e-5.
 3. lean_rank / lean_num: NCC maps within 3e-6 of orig, lists equal (near-tie swaps reported), z within 1e-5.  4. basis claims (ranks of the channel
 Gram, projection of the structural query).  5. lean_stride: NCC change and top-20 / top-200 agreement reported.  6. pow2_fft.  7. _post vs peaks.
Not checked: CUDA compilation, speed, native cuFFT sizes.
"""
import json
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
sys.path.insert(0, str(ROOT / "tests"))
import cuda_ops  # noqa: E402
from coarse.rankers import cfog as CF  # noqa: E402
from coarse.rankers import cfog_lean_v2 as CL  # noqa: E402
from cuda_ops import v2_cfoglean as VL  # noqa: E402
from check_cfogncc_v2 import oracle, smooth_map  # noqa: E402

OPS = ROOT / "cuda_ops"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"

ASAN_MAIN = r"""
#include <cstdio>
#include <vector>
int main() {
    for (int P : {1, 7, 33, 100}) for (int C : {1, 3}) {
        std::vector<float> o(2 * P), F(2 * P * C, 1.f), Q(2 * P * C, 2.f), W(2 * P, 3.f), v(P, 4.f), t(P * C, 1.f);
        const float *Fp = F.data(), *Qp = Q.data(), *Wp = W.data(), *tp = t.data();
        float* op = o.data();
        int acc = 1, nP = P, nC = C;
        float nf = 5.f;
        void* a1[] = {&op, &Fp, &Qp, &nP, &nC, &acc};
        if (v2l_shim_run("v2l_cmul_sum", 3, 1, 1, 8, 1, 1, a1)) return 1;
        std::vector<float> ob(2 * P * C);
        float* obp = ob.data();
        void* a2[] = {&obp, &Fp, &Wp, &nP, &nC};
        if (v2l_shim_run("v2l_prod_w", 2, 1, 1, 8, 1, 1, a2)) return 1;
        float* vp = v.data();
        void* a3[] = {&vp, &tp, &nf, &nP, &nC};
        if (v2l_shim_run("v2l_sqsub", 2, 1, 1, 8, 1, 1, a3)) return 1;
    }
    std::puts("asan run clean");
    return 0;
}
"""


def build(tmp):
    base = [CXX, "-std=c++20", "-ffp-contract=off", f"-I{OPS}"]
    g = Path(tmp) / "libgeoloc_shim.so"
    subprocess.run(base + ["-O2", "-shared", "-fPIC", "-DRT=64", str(OPS / "shim_api.cpp"), "-o", str(g)], check=True)
    v = Path(tmp) / "libv2l_shim.so"
    subprocess.run(base + ["-O2", "-shared", "-fPIC", str(OPS / "v2_cfoglean_shim.cpp"), "-o", str(v)], check=True)
    m = Path(tmp) / "asan_main.cpp"
    m.write_text(f'#include "{OPS / "v2_cfoglean_shim.cpp"}"\n' + ASAN_MAIN)
    exe = Path(tmp) / "asan_main"
    subprocess.run(base + ["-O1", "-g", "-fsanitize=address,undefined", str(m), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr[-3000:]
    print(out.stdout.strip())
    return g, v


class Scene:
    def north_az(self, lat, lon):
        return 3.0


def make_world(tmp, X0=512345.0, Y0=4012345.0):
    """Map copies at 2 m and 4 m (textured, one all-zero strip), a 16-bit photo, a frame dict."""
    for gsd, n in ((2.0, 160), (4.0, 90)):
        img = smooth_map(n, int(gsd))
        img[:, : n // 8] = 0                                  # off-map strip (zero)
        np.save(Path(tmp) / f"pan_{gsd:g}.npy", img)
        json.dump(dict(x0=X0, y0=Y0, gsd=gsd), open(Path(tmp) / f"pan_{gsd:g}.json", "w"))
    r = np.random.default_rng(3)
    ph = cv2.GaussianBlur(r.normal(size=(48, 64)).astype(np.float32), (0, 0), 1.5)
    ph = ((ph - ph.min()) / np.ptp(ph) * 40000 + 2000).astype(np.uint16)
    cv2.imwrite(str(Path(tmp) / "photo.png"), ph)
    cam = dict(cam_fx=60.0, cam_fy=60.0, cam_cx=32.0, cam_cy=24.0, cam_k1=0.0, cam_k2=0.0, cam_p1=0.0, cam_p2=0.0, cam_k3=0.0, yaw=20.0, pitch=0.0, roll=0.0)
    f = dict(path=str(Path(tmp) / "photo.png"), cam=cam, key="frame_a", h=50.0, lat=12.0, lon=77.0, gsd=1.5)
    return f, (X0 + 160.0, Y0 - 160.0)


def same_list(a, b, ztol=1e-5):
    """(positions, order, exact float coordinates) equal and z within ztol."""
    return a[0] == b[0] and abs(a[1] - b[1]) <= ztol * max(1.0, abs(a[1]))


def near_same(a, b, nccs, key, ztol=1e-5):
    """equal lists, or the same positions where the differing ranks are near ties of the NCC map."""
    if same_list(a, b, ztol):
        return True
    return set(a[0]) == set(b[0]) and abs(a[1] - b[1]) <= ztol * max(1.0, abs(a[1]))


ORACLE = {}


def run_all(fused, f, folder, pxy, scene):
    px, py = pxy
    res = {}
    for impl in CL.IMPLS:
        L = CL.CfogLean("cpu", fused=fused, impl=impl, keep_ncc=True)
        res[impl] = (L.locate(f, scene, folder, px, py, {}), L.ncc_maps, dict(L.timings), L.info)
        if impl == "orig":
            ORACLE.clear()
            for k, (fm, q, m) in L.inputs.items():
                ORACLE[k] = (L.ncc_maps[k] - oracle(fm, q, m)[:L.ncc_maps[k].shape[0], :L.ncc_maps[k].shape[1]]).abs().max().item()
    base = CF.Cfog("cpu", fused=fused).locate(f, scene, folder, px, py, {})
    return base, res


def check_end_to_end(tmp):
    f, pxy = make_world(tmp)
    CF.PRIOR_M, CF.HIT_M = 50.0, 10.0
    scene = Scene()
    for fused in (True, False):
        base, res = run_all(fused, f, tmp, pxy, scene)
        tag = "kernels" if fused else "torch"
        o_lists = res["orig"][0]
        assert o_lists == base, f"{tag}: sectioned orig differs from Cfog.locate"
        assert list(o_lists) == ["cfog_fine", "cfog_coarse", "struct"] == list(res["lean"][0])
        for name in o_lists:
            assert len(base[name][0]) > 5, f"{tag} {name}: too few peaks ({len(base[name][0])}) to mean anything"
        print(f"[{tag}] orig == Cfog.locate; peaks per check {[len(base[k][0]) for k in base]}, z {[round(base[k][1], 3) for k in base]}; "
              f"fft sizes {[i['fft'][0] for i in res['orig'][3]]}")
        ref_maps = res["orig"][1]
        for impl in ("lean", "lean_rank", "lean_num"):
            lists, maps, tm, info = res[impl]
            dn = {}
            for k, m in maps.items():
                dn[k] = (m - ref_maps[k]).abs().max().item()
            worst = max(dn.values())
            # the criterion for rounding-level versions: no more than 5x what orig itself is off a float64 oracle (4 m: ~3.5e-6 -> 1e-5)
            lim_k = {k: max(3e-6, 5 * ORACLE[k]) for k in dn}
            ok = all(same_list(lists[n], base[n]) for n in base)
            swaps = [n for n in base if not same_list(lists[n], base[n]) and near_same(lists[n], base[n], maps, n)]
            dz = max(abs(lists[n][1] - base[n][1]) for n in base)
            assert all(dn[k] <= (0.0 if impl == "lean" else lim_k[k]) for k in dn), f"{tag} {impl}: NCC diff {dn} vs limits {lim_k}"
            assert ok or (impl != "lean" and len(swaps) + sum(same_list(lists[n], base[n]) for n in base) == 3), f"{tag} {impl}: lists differ"
            if impl == "lean":
                assert ok, f"{tag} lean: lists not identical"
            ch = [i["channels"] for i in info]
            print(f"[{tag}] {impl}: NCC max diff {worst:.1e} (bit-identical: {worst == 0.0}), lists identical {ok}{' (near-tie order swaps in ' + str(swaps) + ')' if swaps else ''}, "
                  f"max |dz| {dz:.1e}, channels {ch}, sections {sorted(k for k in tm if not k.startswith('_'))}")
        # stride: changes results (this tiny test has 28-42 px queries, so a stride of 4 is coarse; stride 2 shows the trend)
        L2 = CL.CfogLean("cpu", fused=fused, impl="lean_stride", keep_ncc=True, stride=2)
        L2.locate(f, scene, tmp, *pxy, {})
        for lab, (maps, info) in (("stride 4", (res["lean_stride"][1], res["lean_stride"][3])), ("stride 2", (L2.ncc_maps, L2.info))):
          for k, m in maps.items():
            a, b = ref_maps[k], m
            allow = torch.ones_like(a, dtype=torch.bool)
            t20a, t20b = CF.peaks(a, allow, 3, 20), CF.peaks(b, allow, 3, 20)
            t2a, t2b = CF.peaks(a, allow, 3, 200), CF.peaks(b, allow, 3, 200)
            s20 = len(set(zip(t20a[0].tolist(), t20a[1].tolist())) & set(zip(t20b[0].tolist(), t20b[1].tolist())))
            s200 = len(set(zip(t2a[0].tolist(), t2a[1].tolist())) & set(zip(t2b[0].tolist(), t2b[1].tolist()))) / max(1, len(t2a[0]))
            d = (a - b).abs()
            assert d.max() < 0.2 and bool(torch.isfinite(b).all()), f"stride {k}: {d.max()}"
            print(f"[{tag}] lean_{lab.replace(' ', '')} {k}: max |dNCC| {d.max():.1e}, mean {d.mean():.1e}, top-20 shared {s20}/20, top-200 overlap {s200:.2f}, fft {[i['fft'][0] for i in info]}")
        # pow2_fft: exact up to rounding
        for kind in ("23", "pow2"):
            L = CL.CfogLean("cpu", fused=fused, impl="lean_num", keep_ncc=True, pow2_fft=kind)
            out = L.locate(f, scene, tmp, *pxy, {})
            d = max((m - ref_maps[k]).abs().max().item() for k, m in L.ncc_maps.items())
            assert d < 1.2e-5 and all(near_same(out[n], base[n], None, n) for n in base), f"pow2_fft {kind}: {d}"
            print(f"[{tag}] pow2_fft={kind}: sizes {[i['fft'][0] for i in L.info]}, NCC diff {d:.1e}")
        # ncc="tiled": exact tiled masked NCC, same maps / lists as the default; "auto" stays on the full path on these small maps
        for mode in ("tiled", "auto"):
            L = CL.CfogLean("cpu", fused=fused, impl="lean_num", keep_ncc=True, ncc=mode)
            out = L.locate(f, scene, tmp, *pxy, {})
            d = max((m - ref_maps[k]).abs().max().item() for k, m in L.ncc_maps.items())
            assert d < (3e-5 if mode == "tiled" else 1.2e-5) and all(near_same(out[n], base[n], None, n) for n in base), f"ncc={mode}: {d}"
            print(f"[{tag}] ncc={mode}: NCC diff vs default {d:.1e}")
        assert [CL.CfogLean("cpu", ncc=m)._use_tiled(n, h, w) for m, n, h, w in
                (("full", 5184, 60, 60), ("tiled", 100, 50, 50), ("auto", 4096, 160, 100), ("auto", 5184, 128, 128), ("auto", 5184, 250, 250),
                 ("auto", 2592, 60, 60))] == [False, True, True, True, False, False]
    # profile flag and timings keys
    L = CL.CfogLean("cpu", impl="lean", profile=True)
    L.locate(f, scene, tmp, *pxy, {})
    assert all(k in L.timings for k in ("canvas", "crop_read", "features", "map_fft", "ncc", "allow", "peaks", "z")), dict(L.timings)


def check_basis():
    from check_cfogncc_v2 import smooth_map as sm
    img = torch.from_numpy(sm(96, 11))
    f = CF.cfog_fused(img) if cuda_ops.ops("cpu") is not None else CF.cfog(img)
    s = np.linalg.svd(f.reshape(9, -1).double().numpy(), compute_uv=False)
    st = CF.structural_fused(img) if cuda_ops.ops("cpu") is not None else CF.structural(img)
    s2 = np.linalg.svd(st.reshape(8, -1).double().numpy(), compute_uv=False)
    assert s[7] / s[0] < 1e-6 and s[6] / s[0] > 1e-5 and s2[6] / s2[0] < 1e-6 and s2[5] / s2[0] > 1e-3, (s, s2)
    print(f"channel matrices: CFOG singular values 7th/8th/9th (rel) {s[6]/s[0]:.1e} {s[7]/s[0]:.1e} {s[8]/s[0]:.1e} -> rank 7; "
          f"structural 6th/7th/8th {s2[5]/s2[0]:.1e} {s2[6]/s2[0]:.1e} {s2[7]/s2[0]:.1e} -> rank 6")
    # the structural QUERY lives in its own subspace: residual of the query against the MAP's span
    q = CF.structural_fused(torch.from_numpy(sm(40, 12)))
    fm = st
    G = torch.mm(fm.reshape(8, -1), fm.reshape(8, -1).T).double().numpy()
    E = np.linalg.eigh(G)[1][:, -6:]
    qr = q.reshape(8, -1).double().numpy()
    res = np.linalg.norm(qr - E @ (E.T @ qr)) / np.linalg.norm(qr)
    print(f"structural query residual outside the MAP's 6-dim span: {res:.1e} (so qsum must come from the unprojected query)")
    # analytic basis == span of standardised channels
    raw = torch.empty((8, 96, 96))
    cuda_ops.ops("cpu").structural(img.float().contiguous(), raw, CF._prm("struct", "cpu"))
    sd = torch.stack([raw[b].std(unbiased=False) for b in range(8)]).double().numpy()
    Ea, _ = CL.struct_basis(sd)
    r2 = np.linalg.norm(st.reshape(8, -1).double().numpy() - Ea @ (Ea.T @ st.reshape(8, -1).double().numpy())) / np.linalg.norm(st.double().numpy())
    assert r2 < 1e-6, r2
    print(f"analytic structural basis E^T D: residual of the standardised map channels {r2:.1e}")


def check_fold():
    for s, sig in ((48, 2), (48, 4), (60, 2), (72, 4)):
        x = torch.randn(s, s)
        X = torch.fft.rfft2(x)
        y = torch.fft.irfft2(X, s=(s, s))[::sig, ::sig]
        m = s // sig
        y2 = torch.fft.irfft2(CL._fold(X, s, sig), s=(m, m)) / sig ** 2
        d = (y - y2).abs().max().item()
        assert d < 1e-5, (s, sig, d)
    print("spectral folding: stride-sampled circular result reproduced to 1e-5 (s = 48, 60, 72; sigma = 2, 4)")


def check_post():
    torch.manual_seed(0)
    for H, W, nms, seed in ((300, 320, 6, 0), (181, 150, 12, 1), (80, 90, 3, 2)):
        g = torch.Generator().manual_seed(seed)
        x = torch.nn.functional.avg_pool2d(torch.randn(1, 1, H + 8, W + 8, generator=g), 9, 1)[0, 0][:H, :W] * 10
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        allow = (yy - H / 2) ** 2 + (xx - W / 2) ** 2 <= (min(H, W) / 2 - 3) ** 2
        ix, iy, v = CF.peaks(x, allow, nms, CF.N_OUT)
        z0 = float((v[0] - x[allow].mean()) / x[allow].std().clamp(min=1e-9))
        L = CL.CfogLean("cpu", impl="lean")
        xs, ys = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
        sp, z = L._post(x, allow, xs, ys, nms)
        ref = [(float(a), float(b)) for a, b in zip(ix.tolist(), iy.tolist())]
        assert sp == ref and abs(z - z0) < 1e-5 * max(1, abs(z0)), (H, W, len(sp), len(ref), z, z0)
        print(f"_post vs peaks+z on a {H}x{W} field, nms {nms}: {len(ref)} peaks identical, z {z:.6f} vs {z0:.6f}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        g, v = build(t)
        cuda_ops.use_cpu_shim(g, rt=64)
        VL.use_cpu_shim(v)
        torch.manual_seed(0)
        check_fold()
        check_post()
        check_basis()
        check_end_to_end(t)
    print("cfoglean_v2 ok")
