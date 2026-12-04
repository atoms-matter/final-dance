"""Board bench of the 5 Dec fine-stage speed-ups (runsandexps/runs/2026-12-05_fine-kernel-opportunities), coarse-only matcher as the final arm runs it.

  python3 bench/fine_kernels.py --repo /opt/nadir/models/MINIMA --images /data/set/images --out /out/bench_fine_kernels

Variants, each a fresh QueryCacheMinima on the same loaded MINIMA (fp16 autocast, skip_fpn, NADIR_COARSE_ONLY):
  base  fused_match v1                      (= the_chosen_one_final)
  cm2   + fine_cmatch_v2                    (cuda_ops/v2_cmatch.cu)
  trc   + fine_tr_query_cache
  fold  + fine_bb_fold
  v2l   + v2_loftr fused_layer
  all   cm2 + trc + fold + v2l
Pairs: a real image of the set as the query canvas and a rotated (4 deg), shifted, noisy copy as the crop window, at 640 x 480 and at a larger fit
canvas (NADIR_FIT_DIRECT). Per variant: ms per window (one query, several windows, CUDA-synchronised wall time, median), per-part times
(backbone on a window, coarse transformer, coarse matching) and fidelity against base: matches, shared matches, RANSAC (8 px) inliers.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("NADIR_COARSE_ONLY", "1")
os.environ.setdefault("NADIR_FIT_DIRECT", "1")
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "fine_bs", ROOT / "fine_bs" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def load_gray(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        return None
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2GRAY)
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip(1 + 254 * (a - lo) / max(hi - lo, 1e-6), 1, 255).astype(np.uint8)


def pairs(images, n, sizes, rng):
    out = []
    files = sorted(p for p in Path(images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    for f in files[:: max(1, len(files) // n)][:n]:
        g = load_gray(f)
        if g is None:
            continue
        for (w, h) in sizes:
            big = cv2.resize(g, (int(w * 1.3), int(h * 1.3)), interpolation=cv2.INTER_AREA)
            cy, cx = big.shape[0] // 2, big.shape[1] // 2
            q = big[cy - h // 2: cy + h // 2, cx - w // 2: cx + w // 2].copy()
            wins = []
            for k in range(6):
                M = cv2.getRotationMatrix2D((cx, cy), 4.0 * (k - 2.5), 1.0)
                M[:, 2] += rng.uniform(-40, 40, 2)
                t = cv2.warpAffine(big, M, (big.shape[1], big.shape[0]), borderMode=cv2.BORDER_REFLECT)
                t = t[cy - h // 2: cy + h // 2, cx - w // 2: cx + w // 2].astype(np.float32) + rng.normal(0, 6, (h, w))
                wins.append(np.clip(t, 1, 255).astype(np.uint8))
            out.append((f.name, (w, h), q, wins))
    return out


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def med_ms(fn, reps):
    ts = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        ts.append(1000 * (time.perf_counter() - t))
    return statistics.median(ts)


def inliers(d):
    if len(d["mkpts0"]) < 4:
        return 0
    H, m = cv2.findHomography(d["mkpts0"].reshape(-1, 1, 2), d["mkpts1"].reshape(-1, 1, 2), cv2.RANSAC, 8.0)
    if H is None:
        return 0
    p = np.c_[d["mkpts0"], np.ones(len(d["mkpts0"]))] @ H.T
    return int(((((p[:, :2] / p[:, 2:3]) - d["mkpts1"]) ** 2).sum(1) <= 64).sum())


def key(d):
    return {(int(round(a)), int(round(b)), int(round(c)), int(round(e))) for (a, b), (c, e) in zip(d["mkpts0"], d["mkpts1"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/opt/nadir/models/MINIMA")
    ap.add_argument("--images", default="/data/set/images")
    ap.add_argument("--out", default="/out/bench_fine_kernels")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--ckpt", default=None, help="NADIR_MINIMA_CKPT: the matcher checkpoint the arm uses (s250 swap checkpoint)")
    ap.add_argument("--swap-base", default=None, help="NADIR_SWAP_BASE for a swap checkpoint")
    ap.add_argument("--sizes", default="640x480,832x640")
    a = ap.parse_args()
    if a.ckpt:
        os.environ["NADIR_MINIMA_CKPT"] = a.ckpt
    if a.swap_base:
        os.environ["NADIR_SWAP_BASE"] = a.swap_base
    sizes = [tuple(int(v) for v in z.split("x")) for z in a.sizes.split(",")]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    log = open(Path(a.out) / "bench.txt", "w")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    import match_minima as mm
    from nadirx import fused_match, loftr_v2
    from nadirx.fine_speed import QueryCacheMinima
    import cuda_ops
    from cuda_ops import v2_cmatch
    cwd = os.getcwd()
    try:
        match = mm.load_matcher(str(a.repo), "loftr", 0.2)
    finally:
        os.chdir(cwd)
    mm.autocast_fp16(match)
    model = match.__self__.model
    cm = model.coarse_matching
    dev = next(model.parameters()).device
    say(f"device {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}, torch {torch.__version__}, "
        f"kernels v1 {cuda_ops.ops(dev) is not None}, v2 {v2_cmatch.ops(dev) is not None}")
    rng = np.random.default_rng(0)
    P = pairs(a.images, a.n, sizes, rng)
    say(f"{len(P)} query canvases ({a.n} images x {len(sizes)} sizes), 6 windows each")

    variants = {"base": dict(), "cm2": dict(cm2=1), "trc": dict(trc=1), "fold": dict(fold=1), "v2l": dict(v2l=1),
                "all": dict(cm2=1, trc=1, fold=1, v2l=1)}
    res, outs = {}, {}
    for name, v in variants.items():
        cm.__dict__.pop("forward", None)
        fused_match.install(cm, "v2" if v.get("cm2") else "v1")
        h = loftr_v2.install(model, "fused_layer") if v.get("v2l") else None
        q = QueryCacheMinima(match, True, False, skip_fine_fpn=True, bb_fold=bool(v.get("fold")), tr_query_cache=bool(v.get("trc")))
        assert q._prefix is not None, "skip_fpn prefix not available"
        rows = []
        outs[name] = []
        with torch.no_grad():
            for fname, (w, h_), qc, wins in P:
                q.reset_query()
                for t in wins[:2]:                       # warm-up (kernel compile, cuDNN picks)
                    q(qc, t)
                ms_win = med_ms(lambda: [q(qc, t) for t in wins], max(2, a.reps // 2)) / len(wins)
                ds = [q(qc, t) for t in wins]
                outs[name].append(ds)
                # parts on the first window
                x = q._image(wins[0])
                with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    c0, _ = q._query(qc, q._prefix)
                    c1 = q._prefix(x)
                    ms_bb = med_ms(lambda: q._prefix(x), a.reps)
                    from einops import rearrange
                    if q.tr_query_cache:
                        ms_tr = med_ms(lambda: q._coarse_tr(c0, c1), a.reps)
                        A, B = q._coarse_tr(c0, c1)
                    else:
                        def tr():
                            return model.loftr_coarse(rearrange(model.pos_encoding(c0), "n c h w -> n (h w) c"),
                                                      rearrange(model.pos_encoding(c1), "n c h w -> n (h w) c"), None, None)
                        ms_tr = med_ms(tr, a.reps)
                        A, B = tr()
                    hw = x.shape[2:]
                    mk = lambda: dict(bs=1, hw0_i=hw, hw1_i=hw, hw0_c=c0.shape[2:], hw1_c=c1.shape[2:])
                    ms_cm = med_ms(lambda: cm(A, B, mk(), mask_c0=None, mask_c1=None), a.reps)
                rows.append(dict(img=fname, size=f"{w}x{h_}", ms_window=round(ms_win, 1), ms_backbone=round(ms_bb, 1), ms_transformer=round(ms_tr, 1),
                                 ms_cmatch=round(ms_cm, 1)))
        if h is not None:
            h.restore()
        res[name] = rows
        for size in [f"{w}x{h}" for w, h in sizes]:
            rs = [r for r in rows if r["size"] == size]
            say(f"{name:5s} {size}: window {statistics.median(r['ms_window'] for r in rs):6.1f} ms | backbone {statistics.median(r['ms_backbone'] for r in rs):6.1f} "
                f"| transformer {statistics.median(r['ms_transformer'] for r in rs):6.1f} | cmatch {statistics.median(r['ms_cmatch'] for r in rs):5.1f}")
    # fidelity against base
    say("fidelity vs base (all windows): matches base / variant, shared %, RANSAC inliers base / variant (median over windows), max |inlier diff|")
    fid = {}
    for name in variants:
        if name == "base":
            continue
        nb, nv, sh, ib, iv, dmax = [], [], [], [], [], 0
        for db_list, dv_list in zip(outs["base"], outs[name]):
            for db, dv in zip(db_list, dv_list):
                kb, kv = key(db), key(dv)
                nb.append(len(kb)); nv.append(len(kv)); sh.append(100.0 * len(kb & kv) / max(1, len(kb | kv)))
                a_, b_ = inliers(db), inliers(dv)
                ib.append(a_); iv.append(b_); dmax = max(dmax, abs(a_ - b_))
        fid[name] = dict(matches=(statistics.median(nb), statistics.median(nv)), shared_pct=round(statistics.median(sh), 2), min_shared_pct=round(min(sh), 2),
                         inliers=(statistics.median(ib), statistics.median(iv)), max_inlier_diff=dmax)
        say(f"{name:5s}: matches {fid[name]['matches']}, shared {fid[name]['shared_pct']} % (min {fid[name]['min_shared_pct']}), "
            f"inliers {fid[name]['inliers']}, max |diff| {dmax}")
    json.dump(dict(timing=res, fidelity=fid), open(Path(a.out) / "bench.json", "w"), indent=1)
    say("done")


if __name__ == "__main__":
    main()
