"""Checks the result-changing CFOG versions (coarse/rankers/cfog_approx_v2.py) on synthetic maps, CPU, small sizes.

  python tests/check_cfogapprox_v2.py [--cases 32]   -> "cfogapprox_v2 ok"

Exact parts (asserted): batched features == cfog / structural; window NCC (fft and direct) == the baseline's NCC at the same offsets; FFT counts;
cascade_shared == cascade; cfog_coarse of the cascade == the baseline's. Result-changing parts (reported, not asserted): for >= 30 random cases (normal /
repetitive / low-contrast, plain and intensity-inverted queries) top-1 distance and agreement with the baseline, top-5 recall, and hits on the true offset.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.v2_cfogapprox import agreement, make_case, run_case, _dev, _allow  # noqa: E402
from coarse.rankers import cfog_approx_v2 as A  # noqa: E402
from coarse.rankers.cfog import cfog, structural  # noqa: E402

torch.set_num_threads(4)
TOL = 16


def exact_checks():
    c = make_case(7, n=600, h=112, kind="normal", invert=False)
    (fc, qf, mf), _ = _dev(c, "cpu")
    # 1. batched features
    g = torch.stack([fc[:130, :150].float(), fc[200:330, 100:250].float()])
    d = max(float((A.cfog_batch(g)[b] - cfog(g[b])).abs().max()) for b in range(2))
    mu, sd = A.struct_stats(fc, "exact")
    full = structural(fc)
    ds = max(float((A.struct_batch(g, mu, sd)[b] - ((A.struct_raw_batch(g[b][None])[0] - mu[:, None, None]) / (sd[:, None, None] + 1e-6))).abs().max()) for b in range(2))
    dexact = float((A.struct_batch(fc[None].float(), mu, sd)[0] - full).abs().max())
    print(f"cfog_batch vs cfog: {d:.2e}; struct_batch with exact stats vs structural(): {dexact:.2e}")
    assert d < 1e-5 and dexact < 2e-4, (d, dexact)
    # 2. window NCC == baseline NCC at those offsets, both methods, and region features equal the full crop's (margin 5)
    fm, q = cfog(fc), cfog(qf)
    ncc = A.score_orig(fm, q, mf)
    cen = torch.tensor([[100, 200], [20, 30], [460, 470], [250, 20]])   # interior: crop-edge regions differ (zero fill instead of reflect, within 5 px of the edge)
    r = 6
    for method in ("fft", "direct"):
        res = A.fine_windows(fc, qf, mf, cen, r, feats=("cfog",), allow=None, nms=0, n_out=10 ** 6, method=method)["cfog"]
        got = {tuple(a): float(v) for a, v in zip(res["ij"].tolist(), res["vals"])}
        err = max(abs(v - float(ncc[i, j])) for (i, j), v in got.items())
        print(f"window NCC ({method}) vs baseline at {len(got)} offsets: max abs diff {err:.2e}")
        assert err < 2e-4 and len(got) > 400, (err, len(got))
    # 3. FFT counts (9 channels)
    with A.count_ffts() as ct:
        A.score_orig(fm, q, mf)
    with A.count_ffts() as cs:
        A.score_ssd(fm, q, mf)
    with A.count_ffts() as cz:
        A.score_ssd(fm, q, mf, zm=True)
    print(f"FFT calls: orig {ct['n']}, ssd {cs['n']}, ssd_zm {cz['n']}")
    assert (ct["n"], cs["n"], cz["n"]) == (31, 22, 23)
    # 4. cascade_shared == cascade, cfog_coarse == baseline
    c = make_case(3, n=600, h=112, kind="normal", invert=True)
    a, b, o = (run_case(k, c) for k in ("cascade", "cascade_shared", "orig"))
    for k in a:
        assert torch.equal(a[k][0], b[k][0]) and abs(a[k][1] - b[k][1]) < 1e-9, k
    assert torch.equal(a["cfog_coarse"][0][:20], o["cfog_coarse"][0][:20])
    print("cascade_shared == cascade; cascade cfog_coarse == baseline")
    with A.count_ffts() as c1:
        run_case("cascade", c)
    with A.count_ffts() as c2:
        run_case("cascade_shared", c)
    with A.count_ffts() as c0:
        run_case("orig", c)
    print(f"FFT calls per locate: orig {c0['n']} (elems {c0['elems']/1e6:.0f} M), cascade {c1['n']} ({c1['elems']/1e6:.0f} M), cascade_shared {c2['n']} ({c2['elems']/1e6:.0f} M)")


def accuracy(ncases):
    plan = []
    for s in range(ncases):
        kind = ("repeat", "lowcontrast", "noisy", "normal")[s % 4] if s >= 8 else "normal"
        plan.append((100 + s, kind, s % 2 == 1))
    versions = [("orig", {}), ("ssd", {}), ("ssd_zm", {}), ("cascade", dict(K=32)), ("cascade_shared", dict(K=32)), ("cascade", dict(K=8)),
                ("cascade", dict(K=32, struct_mode="exact")), ("cascade", dict(K=32, struct_mode="pool")), ("cascade", dict(K=32, r=3))]
    names = [v + "".join(f" {k}={x}" for k, x in o.items() if k != "K") + (f" K={o['K']}" if "K" in o else "") for v, o in versions]
    acc = {(n, rk): [] for n in names for rk in ("cfog_fine", "cfog_coarse", "struct")}
    zs = {n: [] for n in names}
    cnt = {}
    t0 = time.time()
    for s, kind, inv in plan:
        c = make_case(s, n=800, h=168, kind=kind, invert=inv)
        tens = _dev(c, "cpu")
        res = {}
        for (v, o), n in zip(versions, names):
            res[n] = run_case(v, c, tensors=tens, **o)
            if v == "orig":
                with_orig = res[n]
        for n in names:
            for rk in ("cfog_fine", "cfog_coarse", "struct"):
                a = agreement(with_orig[rk][0], res[n][rk][0], c["truth"], TOL)
                a["kind"] = kind
                acc[(n, rk)].append(a)
            zs[n].append((res[n]["cfog_fine"][1], res[n]["struct"][1]))
    print(f"\n{ncases} synthetic cases in {time.time() - t0:.0f} s (800 px fine map, 168 px canvas, tolerance {TOL} px; 'agree' = top-1 within tol of the baseline's top-1;"
          f" 'rec5' = share of the baseline's top-5 spots found in the version's top-5; hit1/hit5 = true offset found)")
    for rk in ("cfog_fine", "struct", "cfog_coarse"):
        print(f"\n[{rk}]  {'version':34s} agree1  rec5  hit1  hit5   | hard cases only: agree1  rec5   hit1  hit5   | median d1 px")
        for n in names:
            L = acc[(n, rk)]
            hard = [a for a in L if a["kind"] != "normal"]
            m = lambda xs, k: np.mean([a[k] for a in xs]) if xs else float("nan")
            print(f"           {n:34s} {m(L, 'agree1'):.2f}   {m(L, 'recall5'):.2f}  {m(L, 'hit1'):.2f}  {m(L, 'hit5'):.2f}   |"
                  f"                      {m(hard, 'agree1'):.2f}   {m(hard, 'recall5'):.2f}  {m(hard, 'hit1'):.2f}  {m(hard, 'hit5'):.2f}   | "
                  f"{np.nanmedian([a['d1'] for a in L]):.1f}")
    print("\nz (fine cfog / struct), median over cases:")
    for n in names:
        z = np.array(zs[n])
        print(f"   {n:34s} {np.median(z[:, 0]):8.2f} {np.median(z[:, 1]):8.2f}")
    return acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=32)
    a = ap.parse_args()
    exact_checks()
    accuracy(a.cases)
    print("cfogapprox_v2 ok")
