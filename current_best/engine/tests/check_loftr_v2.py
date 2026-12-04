"""Checks nadirx/loftr_v2.py and cuda_ops/v2_loftr.cu on a CPU (kernels through cpu_shim.h), against the real LoFTR code vendored in tests/_ref_loftr/.

  python tests/check_loftr_v2.py        -> "loftr_v2 ok"   (a few minutes: the shim runs every GPU thread as a real thread)

1. AddressSanitizer + UBSan build of every kernel at awkward sizes and the real block sizes.
2. LinearAttention: fused vs the reference at the real shape (4800 tokens, 8 heads x 32), cross shapes, batch, fine-size (25 tokens, 16-d heads),
   strided q|k|v views; fp16-input variant (fp32 accumulation) against the fp32 reference on the same rounded inputs.
3. Whole LoFTREncoderLayer (self and cross), fp32.   4. FineMatching kernel.   5. FinePreprocess.
6. A whole reference LoFTR (random weights, 128 x 96 windows) with every impl: same coarse matches, mkpts1 deviation; fp16 autocast on the CPU if torch
   supports it (deviation reported only). Not checked here: NVRTC compilation, device code generation, speed, CUDA graphs, TensorRT.
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import cuda_ops.v2_loftr as V  # noqa: E402
import _ref_loftr  # noqa: E402
from _ref_loftr.loftr_module.linear_attention import LinearAttention  # noqa: E402
from _ref_loftr.loftr_module.transformer import LoFTREncoderLayer  # noqa: E402
from _ref_loftr.loftr_module.fine_preprocess import FinePreprocess  # noqa: E402
from _ref_loftr.utils.fine_matching import FineMatching  # noqa: E402
from nadirx import loftr_v2  # noqa: E402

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
    std::mt19937 rng(0);
    std::normal_distribution<float> N(0.f, 1.f);
    auto fill = [&](std::vector<float>& v) { for (auto& x : v) x = N(rng); };
    for (int D : {16, 32}) for (auto [B, L, S, H] : {std::tuple{1, 37, 53, 2}, std::tuple{2, 3, 5, 1}, std::tuple{1, 70, 70, 2}}) {
        const int ld = H * D + 8, NS = 3, QPB = 64;               // token stride a bit larger than H * D, as in a fused projection
        std::vector<float> q((size_t)B * L * ld), k((size_t)B * S * ld), v((size_t)B * S * ld), part((size_t)B * H * NS * (D * D + D)), out((size_t)B * L * H * D);
        fill(q); fill(k); fill(v);
        std::vector<unsigned short> qh(q.size()), kh(k.size()), vh(v.size()), oh(out.size());
        for (size_t i = 0; i < q.size(); ++i) qh[i] = 0x3c00;
        for (size_t i = 0; i < k.size(); ++i) kh[i] = vh[i] = 0x3c00;
        const float* qp = q.data(); const float* kp = k.data(); const float* vp = v.data();
        if (!run("la_kv_f32", dim3(NS, H, B), dim3(AT), kp, vp, ld, ld, S, H, D, NS, part.data())) return 1;
        if (!run("la_q_f32", dim3((L + QPB - 1) / QPB, H, B), dim3(AT), qp, ld, (const float*)part.data(), L, S, H, D, NS, QPB, 1e-6f, out.data())) return 1;
        if (!run("la_small_f32", dim3(H, B), dim3(AT), qp, kp, vp, ld, ld, ld, L, S, H, D, 1e-6f, out.data())) return 1;
        const unsigned short* a = qh.data(); const unsigned short* b = kh.data(); const unsigned short* c = vh.data();
        if (!run("la_kv_f16", dim3(NS, H, B), dim3(AT), b, c, ld, ld, S, H, D, NS, part.data())) return 1;
        if (!run("la_q_f16", dim3((L + QPB - 1) / QPB, H, B), dim3(AT), a, ld, (const float*)part.data(), L, S, H, D, NS, QPB, 1e-6f, oh.data())) return 1;
        if (!run("la_small_f16", dim3(H, B), dim3(AT), a, b, c, ld, ld, ld, L, S, H, D, 1e-6f, oh.data())) return 1;
    }
    for (auto [R, C] : {std::pair{5, 7}, std::pair{3, 256}, std::pair{4, 96}, std::pair{2, 1}}) {
        std::vector<float> x((size_t)R * C), m((size_t)R * C), w(C, 1.f), b(C, 0.f), o((size_t)R * 2 * C);
        fill(x); fill(m);
        std::vector<unsigned short> mh((size_t)R * C, 0x3c00), oh((size_t)R * 2 * C);
        if (!run("ln_cat_f32", dim3(R), dim3(LT), (const float*)x.data(), (const float*)m.data(), (const float*)w.data(), (const float*)b.data(), C, 1e-5f, o.data())) return 1;
        if (!run("ln_cat_f16", dim3(R), dim3(LT), (const float*)x.data(), (const unsigned short*)mh.data(), (const float*)w.data(), (const float*)b.data(), C, 1e-5f, oh.data())) return 1;
        if (!run("ln_add_f32", dim3(R), dim3(LT), (const float*)x.data(), (const float*)m.data(), (const float*)w.data(), (const float*)b.data(), C, 1e-5f, o.data())) return 1;
        if (!run("ln_add_f16", dim3(R), dim3(LT), (const float*)x.data(), (const unsigned short*)mh.data(), (const float*)w.data(), (const float*)b.data(), C, 1e-5f, o.data())) return 1;
    }
    for (auto [M, W, C] : {std::tuple{3, 5, 128}, std::tuple{1, 3, 8}, std::tuple{2, 8, 16}}) {
        std::vector<float> f0((size_t)M * W * W * C), f1(f0.size()), e(M * 3);
        fill(f0); fill(f1);
        if (!run("fine_match_f32", dim3(M), dim3(FT), (const float*)f0.data(), (const float*)f1.data(), W * W, W, C, 0.1f, e.data())) return 1;
    }
    {   // unfold_gather: image 9 x 11, stride 4, pad 2, windows on the edges
        const int C = 6, Hf = 9, Wf = 11, W = 5, Lw = 3;
        std::vector<float> f((size_t)C * Hf * Wf), o(4 * W * W * C);
        std::vector<unsigned short> fh(f.size(), 0x3c00), oh(o.size());
        fill(f);
        std::vector<int> ids = {0, 2, 3, 8};
        if (!run("unfold_gather_f32", dim3(4), dim3(FT), (const float*)f.data(), (const int*)ids.data(), C, Hf, Wf, W, 4, 2, Lw, o.data())) return 1;
        if (!run("unfold_gather_f16", dim3(4), dim3(FT), (const unsigned short*)fh.data(), (const int*)ids.data(), C, Hf, Wf, W, 4, 2, Lw, oh.data())) return 1;
    }
    std::puts("asan run clean");
    return 0;
}
"""


def asan(tmp):
    cxx = V.build_shim.__globals__["shutil"].which("clang++") or "c++"
    main = Path(tmp) / "asan_main.cpp"
    main.write_text(f'#include "{V.HERE / "v2_loftr_shim.cpp"}"\n#include <tuple>\n' + ASAN_MAIN)
    exe = Path(tmp) / "asan_main"
    subprocess.run([cxx, "-std=c++20", "-ffp-contract=off", f"-I{V.HERE}", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    "-DAT=256", "-DLT=128", "-DFT=256", str(main), "-o", str(exe)], check=True)
    out = subprocess.run([str(exe)], capture_output=True, text=True)
    assert out.returncode == 0, f"AddressSanitizer run failed:\n{out.stdout}\n{out.stderr[-4000:]}"
    print(out.stdout.strip())


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12)).item()


def check_attention(K):
    ref = LinearAttention()
    torch.manual_seed(0)
    worst = 0.0
    for B, L, S, H, D in ((1, 4800, 4800, 8, 32), (2, 37, 53, 8, 16), (3, 25, 25, 8, 16), (1, 100, 70, 8, 32), (1, 5, 3, 2, 32)):
        q, k, v = (torch.randn(B, n, H, D) for n in (L, S, S))
        r = ref(q, k, v).reshape(B, L, H * D)
        d = rel(K.attention(q, k, v), r)
        worst = max(worst, d)
        assert d < 2e-5, f"attention {B}x{L}x{S} H{H} D{D}: rel diff {d}"
        print(f"attention fp32 B{B} L{L} S{S} H{H} D{D}: max rel diff {d:.1e}")
    # strided views of one q|k|v projection
    B, L, H, D = 1, 90, 8, 32
    qkv = torch.randn(B, L, 3 * H * D)
    q, k, v = (qkv[..., i * H * D:(i + 1) * H * D].view(B, L, H, D) for i in range(3))
    d = rel(K.attention(q, k, v), ref(q.contiguous(), k.contiguous(), v.contiguous()).reshape(B, L, H * D))
    assert d < 2e-5, f"strided attention {d}"
    print(f"attention fp32 on slices of a fused q|k|v projection: max rel diff {d:.1e}")
    # fp16 inputs: kernel (fp32 accumulation, fp16 output) vs the fp32 reference on the same rounded inputs
    for B, L, S, H, D in ((1, 4800, 4800, 8, 32), (4, 25, 25, 8, 16)):
        q, k, v = (torch.randn(B, n, H, D).half() for n in (L, S, S))
        r = ref(q.float(), k.float(), v.float()).reshape(B, L, H * D)
        o = K.attention(q, k, v)
        assert o.dtype == torch.float16
        d = rel(o, r)
        msg = f"attention fp16 inputs B{B} L{L} D{D}: max rel diff to the fp32 reference {d:.1e} (fp16 output rounding is 4.9e-4)"
        try:                                   # the reference run in half on the CPU, as autocast would run it on a GPU
            rh = ref(q, k, v).reshape(B, L, H * D)
            msg += f"; the reference run in half on this CPU (half accumulation, not what a GPU does) is {rel(rh, r):.1e} off"
        except Exception as e:
            msg += f"; (reference in half not runnable on this CPU: {type(e).__name__})"
        assert d < 2e-3, msg
        print(msg)


def make_layer(attn_seed=0):
    torch.manual_seed(attn_seed)
    lay = LoFTREncoderLayer(256, 8, "linear").eval()
    for p in lay.parameters():
        if p.dim() > 1:
            torch.nn.init.xavier_uniform_(p)
    lay.norm1.weight.data.uniform_(0.5, 1.5)
    lay.norm1.bias.data.normal_(0, 0.1)
    lay.norm2.weight.data.uniform_(0.5, 1.5)
    lay.norm2.bias.data.normal_(0, 0.1)
    return lay


def check_layer():
    lay = make_layer()
    x, s = torch.randn(1, 120, 256), torch.randn(1, 90, 256)
    with torch.no_grad():
        for impl in ("fused_attn", "fused_layer"):
            for name, src in (("self", x), ("cross", s)):
                r = lay(x, src)
                h = loftr_v2.install(_Holder(lay), impl)
                o = lay(x, src)
                h.restore()
                assert h.fallbacks == 0
                d = rel(o, r)
                assert d < 3e-5, f"layer {impl} {name}: {d}"
                print(f"encoder layer {impl} {name}: max rel diff {d:.1e}")


class _Holder:
    """A stand-in model holding one layer, for loftr_v2.install on a single LoFTREncoderLayer."""

    def __init__(self, lay):
        self.loftr_coarse = type("T", (), {"layers": [lay]})()
        self.loftr_fine = type("T", (), {"layers": []})()


def check_fine_match(K):
    torch.manual_seed(1)
    worst = 0.0
    for W, C, M in ((5, 128, 37), (3, 16, 5), (7, 64, 9), (5, 128, 1)):
        f0, f1 = torch.randn(M, W * W, C), torch.randn(M, W * W, C)
        f1 += f0[:, W * W // 2:W * W // 2 + 1] * 0.5
        data = dict(hw0_i=(480, 640), hw0_f=(240, 320), mkpts0_c=torch.zeros(M, 2), mkpts1_c=torch.zeros(M, 2), mconf=torch.ones(M), b_ids=torch.zeros(M, dtype=torch.long))
        FineMatching().eval()(f0, f1, data)
        d = (K.fine_match(f0, f1, W, 1 / C ** .5) - data["expec_f"]).abs().max().item()
        worst = max(worst, d)
        assert d < 1e-5, f"fine match W{W}: {d}"
    print(f"fine matching kernel (W 5/3/7, M 1..37): max abs diff of (x, y, std) {worst:.1e}")


def check_preprocess():
    cfg = _ref_loftr.default_cfg()
    fp = FinePreprocess(cfg).eval()
    torch.manual_seed(2)
    Hf, Wf, hc, wc = 36, 44, 9, 11
    f0, f1, c0, c1 = torch.randn(1, 128, Hf, Wf), torch.randn(1, 128, Hf, Wf), torch.randn(1, hc * wc, 256), torch.randn(1, hc * wc, 256)
    n = 23
    ids = lambda: torch.randint(0, hc * wc, (n,))
    data = dict(hw0_f=(Hf, Wf), hw0_c=(hc, wc), hw1_c=(hc, wc), b_ids=torch.zeros(n, dtype=torch.long), i_ids=ids(), j_ids=ids())
    data["i_ids"][:3] = torch.tensor([0, hc * wc - 1, wc - 1])             # corners: zero padding
    with torch.no_grad():
        r0, r1 = fp(f0, f1, c0, c1, dict(data))
        h = loftr_v2.Handle(fp, "x")
        fp.forward = loftr_v2._pre_forward(fp, h)
        o0, o1 = fp(f0, f1, c0, c1, dict(data))
        del fp.forward
    assert h.fallbacks == 0
    d = max(rel(o0, r0), rel(o1, r1))
    assert d < 2e-5, f"fine preprocess: {d}"
    print(f"FinePreprocess (gather + split merge Linear): max rel diff {d:.1e}")


def run_model(m, a, b, autocast=False):
    d = dict(image0=a, image1=b)
    with torch.no_grad():
        if autocast:
            with torch.autocast("cpu", dtype=torch.float16):
                m(d)
        else:
            m(d)
    return d


def check_model():
    torch.manual_seed(0)
    m = _ref_loftr.LoFTR(_ref_loftr.default_cfg()).eval()
    m.pos_encoding.pe.mul_(10.0)          # random weights give near-constant coarse features; this makes the position term decide, so there are matches
    g = torch.Generator().manual_seed(1)
    a = torch.rand(1, 1, 96, 128, generator=g)
    b = a + 0.05 * torch.randn(1, 1, 96, 128, generator=g)
    d0 = run_model(m, a, b)
    n = len(d0["mkpts0_f"])
    assert n >= 15, f"only {n} reference matches"
    print(f"reference LoFTR 128x96, random weights: {n} matches")
    for impl in ("fused_attn", "fused_layer", "fused_fine", "all"):
        h = loftr_v2.install(m, impl)
        t = time.time()
        d = run_model(m, a, b)
        h.restore()
        same = (torch.equal(d["mkpts0_f"], d0["mkpts0_f"]) and torch.equal(d["mkpts0_c"], d0["mkpts0_c"]) and torch.equal(d["mkpts1_c"], d0["mkpts1_c"])
                and torch.allclose(d["mconf"], d0["mconf"], rtol=1e-3, atol=1e-3))
        dm = (d["mkpts1_f"] - d0["mkpts1_f"]).abs().max().item()
        assert h.fallbacks == 0 and same and dm < 1e-2, f"{impl}: fallbacks {h.fallbacks}, same coarse matches {same}, mkpts1 diff {dm}"
        print(f"model {impl}: same {n} coarse matches (mkpts0 identical), mkpts1 max abs diff {dm:.1e} px  [{time.time() - t:.0f}s]")
    try:
        d1 = run_model(m, a, b, autocast=True)
        h = loftr_v2.install(m, "all")
        d2 = run_model(m, a, b, autocast=True)
        h.restore()
        s0 = set(map(tuple, d1["mkpts0_c"].tolist()))
        s2 = set(map(tuple, d2["mkpts0_c"].tolist()))
        both = len(s0 & s2)
        dm = (d1["mkpts1_f"] - d2["mkpts1_f"]).abs().max().item() if len(d1["mkpts0_f"]) == len(d2["mkpts0_f"]) and s0 == s2 else float("nan")
        print(f"model all under fp16 autocast on the CPU: orig {len(s0)} matches, fused {len(s2)}, shared {both}, mkpts1 max abs diff {dm:.2e} px (report only)")
    except Exception as e:
        print(f"fp16 autocast on the CPU not runnable here ({type(e).__name__}: {str(e)[:80]}); fp16 checked at the attention level only")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        asan(t)
        V.use_cpu_shim(V.build_shim(t))
        K = V.ops("cpu")
        check_attention(K)
        check_layer()
        check_fine_match(K)
        check_preprocess()
        check_model()
    print("loftr_v2 ok")
