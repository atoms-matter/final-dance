"""CPU checks for the 5 Dec fine-stage speed-ups (runsandexps/runs/2026-12-05_fine-kernel-opportunities):

1. fine_cmatch_v2: cuda_ops/v2_cmatch.cu built with cpu_shim.h against a torch port of LoFTR's get_coarse_match (dual softmax, conf > thr,
   mask_border, mutual max) on float32 and float16 similarity matrices (the f16 reference rounds sim / T to half as autocast does), and against
   fused_match v1 (geoloc_kernels.cu). Match sets must be identical (ties excluded by construction).
2. fine_tr_query_cache: QueryCacheMinima._coarse_tr against pos encoding + LocalFeatureTransformer.forward (reference LoFTR copy, random
   weights), several crop windows on one query: bit-identical (torch.equal).
3. fine_bb_fold: the folded channels_last prefix against conv1 .. layer3_outconv of the reference ResNetFPN_8_2 with random BatchNorm statistics:
   float32 max relative error.

    python3 tests/check_fine_kernels_v2.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
OPS = ROOT / "cuda_ops"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or "c++"

import cuda_ops                                   # noqa: E402
from cuda_ops import v2_cmatch                    # noqa: E402
from nadirx import fused_match                    # noqa: E402
from nadirx.fine_speed import QueryCacheMinima    # noqa: E402


def build(tmp):
    libs = {}
    for nm, src, extra in (("geoloc", "shim_api.cpp", ["-DRT=64"]), ("v2cm", "v2_cmatch_shim.cpp", [])):
        out = Path(tmp) / f"lib{nm}_shim.so"
        subprocess.run([CXX, "-std=c++20", "-O1", "-ffp-contract=off", "-shared", "-fPIC", f"-I{OPS}", *extra, str(OPS / src), "-o", str(out)],
                       check=True)
        libs[nm] = out
    return libs


def ref_coarse(sim, thr, bd, h0, w0, h1, w1):
    """LoFTR get_coarse_match at inference on a float32 sim (already / T): -> sorted list of (i, j)."""
    conf = torch.softmax(sim, 0) * torch.softmax(sim, 1)
    mask = conf > thr
    if bd > 0:
        m = mask.view(h0, w0, h1, w1)
        m[:bd] = False; m[:, :bd] = False; m[:, :, :bd] = False; m[:, :, :, :bd] = False
        m[-bd:] = False; m[:, -bd:] = False; m[:, :, -bd:] = False; m[:, :, :, -bd:] = False
        mask = m.view(h0 * w0, h1 * w1)
    mask = mask & (conf == conf.max(1, keepdim=True)[0]) & (conf == conf.max(0, keepdim=True)[0])
    mv, j = mask.max(1)
    i = torch.nonzero(mv)[:, 0]
    return sorted(zip(i.tolist(), j[i].tolist())), conf


def check_cmatch():
    rng = np.random.default_rng(0)
    T = 0.1
    inv = v2_cmatch.inv_temperature(T)
    K1, K2 = cuda_ops.ops("cpu"), v2_cmatch.ops("cpu")
    n = same_ref = same_v1 = 0
    worst = 0.0
    for case in range(10):
        h0, w0 = int(rng.integers(5, 9)), int(rng.integers(6, 10))
        h1, w1 = int(rng.integers(5, 9)), int(rng.integers(6, 10))
        L, S, C = h0 * w0, h1 * w1, 32
        f0 = torch.tensor(rng.normal(size=(L, C)), dtype=torch.float32)
        f1 = torch.tensor(rng.normal(size=(S, C)), dtype=torch.float32)
        k = min(L, S) // 2                                  # plant true pairs so there are mutual matches
        f1[:k] = f0[:k] + 0.3 * torch.tensor(rng.normal(size=(k, C)), dtype=torch.float32)
        a, b = f0 / C ** .5, f1 / C ** .5
        for dt in (torch.float32, torch.float16):
            raw = (a @ b.t()).to(dt).contiguous()
            sim = (raw.float() * inv).to(dt).float() if dt == torch.float16 else raw * inv
            for thr, bd in ((0.0, 0), (0.0, 1), (0.05, 2)):
                ref, conf = ref_coarse(sim.clone(), thr, bd, h0, w0, h1, w1)
                valid, arg, best = K2.match(raw, inv, thr, bd, h0, w0, h1, w1)
                i = torch.nonzero(valid)[:, 0]
                got = sorted(zip(i.tolist(), arg[i].long().tolist()))
                data = dict(hw0_c=(h0, w0), hw1_c=(h1, w1), hw0_i=(8 * h0, 8 * w0))
                v1 = fused_match.match(K1, sim.to(dt).contiguous() if dt == torch.float16 else sim.contiguous(), thr, bd, data)
                v1p = sorted(zip(v1["i_ids"].tolist(), v1["j_ids"].tolist()))
                n += 1
                same_ref += got == ref
                same_v1 += got == v1p
                if got == ref and got:
                    gi = torch.tensor([g[0] for g in got]); gj = torch.tensor([g[1] for g in got])
                    worst = max(worst, float(((best[gi] - conf[gi, gj]).abs() / conf[gi, gj]).max()))
                if got != ref:
                    print("DIFF", case, dt, thr, bd, len(got), len(ref), set(got) ^ set(ref))
    print(f"cmatch v2: == reference {same_ref}/{n}, == fused v1 {same_v1}/{n}, conf max rel err {worst:.2e}")
    return same_ref == n


def check_tr_cache():
    from _ref_loftr.loftr_module.transformer import LocalFeatureTransformer
    from _ref_loftr.utils.position_encoding import PositionEncodingSine
    torch.manual_seed(0)
    tr = LocalFeatureTransformer(dict(d_model=64, nhead=8, layer_names=["self", "cross"] * 4, attention="linear")).eval()
    pe = PositionEncodingSine(64)
    q = QueryCacheMinima.__new__(QueryCacheMinima)
    q.torch, q.model, q._trkey, q._trval = torch, SimpleNamespace(pos_encoding=pe, loftr_coarse=tr), None, None
    ok = q._tr_cacheable()
    from einops import rearrange
    c0 = torch.randn(1, 64, 6, 8)
    for _ in range(4):
        c1 = torch.randn(1, 64, 6, 8)
        with torch.no_grad():
            a, b = q._coarse_tr(c0, c1)
            ra, rb = tr(rearrange(pe(c0), "n c h w -> n (h w) c"), rearrange(pe(c1), "n c h w -> n (h w) c"), None, None)
        ok = ok and torch.equal(a, ra) and torch.equal(b, rb)
    print(f"tr_query_cache: bit-identical on 4 windows: {ok}")
    return ok


def check_fold():
    from _ref_loftr.backbone.resnet_fpn import ResNetFPN_8_2
    torch.manual_seed(1)
    r = ResNetFPN_8_2(dict(initial_dim=32, block_dims=[32, 48, 64])).eval()
    for mod in r.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 2.0)
            mod.weight.data.uniform_(0.5, 1.5); mod.bias.data.uniform_(-0.2, 0.2)
    q = QueryCacheMinima.__new__(QueryCacheMinima)
    q.torch, q.fp16 = torch, False
    run = q._folded(r)
    x = torch.rand(1, 1, 96, 128)
    with torch.no_grad():
        y = r.relu(r.bn1(r.conv1(x)))
        ref = r.layer3_outconv(r.layer3(r.layer2(r.layer1(y))))
        got = run(x)
    err = float(((got - ref).abs().max() / ref.abs().max()))
    print(f"bb_fold: shape {tuple(got.shape)} contiguous {got.is_contiguous()} max rel err {err:.2e}")
    return run is not None and got.shape == ref.shape and err < 1e-5


def main():
    with tempfile.TemporaryDirectory() as tmp:
        libs = build(tmp)
        cuda_ops.use_cpu_shim(libs["geoloc"], rt=64)
        v2_cmatch.use_cpu_shim(libs["v2cm"])
        r = [check_cmatch(), check_tr_cache(), check_fold()]
    print("ALL OK" if all(r) else "FAILED")
    sys.exit(0 if all(r) else 1)


if __name__ == "__main__":
    main()
