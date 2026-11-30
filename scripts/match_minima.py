"""MINIMA (https://github.com/LSXI7/MINIMA, Apache-2.0; RGB-infrared fine-tuned LoFTR) as a drop-in for match_edm.py --oracle --mode windows.

Same windows scheme, RANSAC fit and output format as match_edm.py (runs/match_<name>.json, read by evaluate.py unchanged); only the pair matcher differs.
MINIMA is cloned outside this repo: --minima-repo or $MINIMA_REPO, with weights/minima_loftr.ckpt (weights/download.sh there) and its
third_party submodule (git submodule update --init third_party/LoFTR_minima). Run with the 640x480 windows unresized.

  python scripts/match_minima.py --method loftr --oracle --queries benchmark_data/queries_ir_small.json --tiles data/tiles_ir/tiles.json
  python scripts/match_minima.py --method loftr --retrieval runs/retrieval_cfog_ir.json --topk 10 --queries ... --tiles ...  -> runs/match_minima_loftr__cfog_ir.json
"""
import argparse
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

import match_edm as me
from nadir import io as nio

np.float = float  # MINIMA's preprocessing still uses np.float (removed in numpy 1.24)
try:  # and kornia.utils.grid moved to kornia.geometry.grid
    import kornia.utils.grid  # noqa: F401
except ImportError:
    import kornia.geometry.grid as _g
    sys.modules["kornia.utils.grid"] = _g


def load_matcher(repo, method, thr):
    os.chdir(repo)  # MINIMA imports third_party/... and weights/ relative to its root
    sys.path.insert(0, repo)
    from load_model import load_model
    args = SimpleNamespace(ckpt=f"./weights/minima_{method}.ckpt", thr=thr, ckpt2="large")
    return load_model(method, args, use_path=False)


def autocast_fp16(match):
    """Run the matcher's forward pass under torch.autocast(float16) (MINIMA has no half-precision option of its own); RANSAC and everything after stay fp32."""
    import torch
    model = match.__self__.model
    fwd = model.forward

    def forward(*a, **k):
        with torch.autocast("cuda", dtype=torch.float16):
            return fwd(*a, **k)
    model.forward = forward


def gpu_temp():
    import subprocess
    return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def minima_pairs(match, qc, tc, method):
    """MINIMA on a 640x480 canvas pair (uint8 gray); returns mk0, mk1, conf in canvas pixels."""
    d = match(qc, tc)
    return d["mkpts0"].astype(np.float64), d["mkpts1"].astype(np.float64), np.asarray(d["mconf"])


def center_view(q, t):
    """One centred window (ported from Ideaforge overnight-2026-10-27 work/runtime/thermal_experiment.py, window_policy 'center_only'): the query pasted centred on the
    640x480 canvas, the tile window centred on the crop (a 1200 px crop has its grid windows at x = 0 and 560, so its centre lies only 40 px inside either and a
    window at 280 sees it without the seam). Returns the same tuple as match_edm.views."""
    qx, qy = (me.EDM_W - q.shape[1]) // 2, (me.EDM_H - q.shape[0]) // 2
    tx, ty = max(0, (t.shape[1] - me.EDM_W) // 2), max(0, (t.shape[0] - me.EDM_H) // 2)
    return (me.paste(q, me.EDM_H, me.EDM_W, qx, qy, int(np.median(q))), me.paste(t[ty:ty + me.EDM_H, tx:tx + me.EDM_W], me.EDM_H, me.EDM_W, 0, 0, int(np.median(t))),
            1, np.array([-qx, -qy]), 1, np.array([tx, ty]))


def match_candidate(match, method, qimg, timg, early_exit=0, policy="grid"):
    """The best RANSAC fit over the windows of one (query, crop) pair; policy "grid" = every 640x480 window (early exit at `early_exit` inliers), "center_only" = the single
    centred window. Returns (result dict, windows run)."""
    best, nwin = dict(me.NO_MATCH), 0
    views = [center_view(qimg, timg)] if policy == "center_only" else me.views(qimg, timg, "windows")
    for qc, tc, sq, oq, st, ot in views:
        if policy == "center_only":
            cv2.setRNGSeed(0)  # the RANSAC of the single window is repeatable
        mk0, mk1, conf = minima_pairs(match, qc, tc, method)
        res = me.fit(mk0 * sq + oq, mk1 * st + ot, conf, qimg.shape, timg.shape, 1.0, None)
        nwin += 1
        if res["inliers"] > best["inliers"]:
            best = res
        if early_exit and best["inliers"] >= early_exit:
            break
    return best, nwin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["loftr"], default="loftr")
    ap.add_argument("--minima-repo", default=os.environ.get("MINIMA_REPO"))
    ap.add_argument("--thr", type=float, default=0.2, help="loftr coarse match threshold")
    ap.add_argument("--oracle", action="store_true", help="match against the ground-truth tile instead of the retrieved ones")
    ap.add_argument("--retrieval", default="runs/retrieval_megaloc_vlad.json")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--queries", default="benchmark_data/queries.json")
    ap.add_argument("--tiles", default="data/tiles/tiles.json")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--fp16", action="store_true", help="forward pass under fp16 autocast (default fp32)")
    ap.add_argument("--early-exit", type=int, default=0, help="per candidate, stop trying windows once one reaches this many inliers (0 = all windows)")
    ap.add_argument("--window-policy", choices=["grid", "center_only"], default="grid", help="center_only: one centred 640x480 window per candidate (the centre fallback)")
    ap.add_argument("--only", help="json (list or dict) of query ids: only these queries")
    ap.add_argument("--seed", nargs="*", default=[], help="saved match runs of the SAME settings (fp16, crop size, early exit) whose (query, tile) pairs are copied instead of matched again")
    ap.add_argument("--resume", action="store_true", help="keep the queries already in the output file and match only the rest (a run killed by the GPU temperature limit)")
    ap.add_argument("--query-timeout", type=float, default=0, help="seconds per query (all its candidates); a query over it is saved as no match and the process exits 75 (0 = off)")
    ap.add_argument("--name", help="output is runs/match_minima_<method>__<name>.json (default name: oracle)")
    args = ap.parse_args()
    for a in ("queries", "tiles", "runs", "retrieval"):
        setattr(args, a, str(Path(getattr(args, a)).resolve()))
    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    if args.oracle:
        plan = {q: [me.oracle_tile(v, tiles)] for q, v in queries.items()}
        name = args.name or "oracle"
    else:
        retrieval = nio.load_retrieval(args.retrieval)
        only = set(nio.load_json(args.only)) if args.only else None
        plan = {q: [e["tile"] for e in sorted(r, key=lambda e: -e["score"])[: args.topk]] for q, r in retrieval.items() if q in queries and (only is None or q in only)}
        name = args.name or Path(args.retrieval).stem.removeprefix("retrieval_")
    cwd = os.getcwd()
    match = load_matcher(args.minima_repo, args.method, args.thr)
    os.chdir(cwd)
    if args.fp16:
        autocast_fp16(match)
    z = np.zeros((me.EDM_H, me.EDM_W), np.uint8)
    minima_pairs(match, z, z, args.method)  # warm-up
    dst = os.path.join(args.runs, f"match_minima_{args.method}__{name}.json")
    out = nio.load_json(dst) if args.resume and os.path.exists(dst) else {}
    cur = dict(q=None, t0=0.0)  # the query being matched, for the timeout watchdog

    def watchdog():
        """A query that takes longer than --query-timeout (a hang inside OpenCV / CUDA cannot be interrupted from Python): save it as no match and exit 75,
        so the caller's --resume loop (scripts/run_ir_pipeline.py) restarts with this query done and goes on with the next."""
        while True:
            time.sleep(1)
            q = cur["q"]
            if q is not None and time.perf_counter() - cur["t0"] > args.query_timeout:
                done = {k: v for k, v in list(out.items()) if k != q}
                done[q] = [dict(me.NO_MATCH, tile=plan[q][0], time_s=args.query_timeout, windows=0, timed_out=True)]
                me.save(done, dst)
                print(f"[timeout] {q} took > {args.query_timeout:g} s: saved as no match", flush=True)
                os._exit(75)
    if args.query_timeout:
        threading.Thread(target=watchdog, daemon=True).start()
    seed = {(q, e["tile"]): e for f in args.seed for q, es in nio.load_json(f).items() for e in es}
    for qi, (q, tids) in enumerate(plan.items()):
        if q in out:
            continue
        cur.update(q=q, t0=time.perf_counter())
        qimg = me.load_image_gray(queries[q]["image"])
        out[q] = []
        for tid in tids:
            if tid is None:
                continue
            if (q, tid) in seed:  # reused pair: same crop, same settings, the stored result and time
                out[q].append(seed[(q, tid)])
                continue
            t0 = time.perf_counter()
            timg = me.load_image_gray(tiles[tid]["image"])
            best, nwin = match_candidate(match, args.method, qimg, timg, args.early_exit, args.window_policy)
            out[q].append(dict(tile=tid, **best, time_s=time.perf_counter() - t0, windows=nwin, **({"window": "center"} if args.window_policy == "center_only" else {})))
            print(f"[{qi + 1}/{len(plan)}] {q} <- {tid} inliers={best['inliers']} {out[q][-1]['time_s']:.2f}s", flush=True)
        cur["q"] = None
        if (qi + 1) % me.SAVE_EVERY == 0:
            me.save(out, dst)
            import torch
            print(f"gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, {gpu_temp()} C", flush=True)
    me.save(out, dst)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
