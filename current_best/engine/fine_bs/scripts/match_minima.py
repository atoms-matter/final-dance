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
    ckpt = os.environ.get("NADIR_MINIMA_CKPT") if method == "loftr" else None  # fine-tuned MINIMA-LoFTR {'state_dict': ...} checkpoint; unset = the repo's own weights/minima_<method>.ckpt
    path = ckpt or f"./weights/minima_{method}.ckpt"
    import hashlib
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    print("MATCHER_CKPT", os.path.abspath(path), "sha256", h, flush=True)  # every run logs which checkpoint it loaded
    args = SimpleNamespace(ckpt=path, thr=thr, ckpt2="large")
    sw = None
    bna = None
    if ckpt:   # stage 6 swap checkpoint (ft_code/train_hif.py --swap): build s250, wrap the backbone with swap_bb.SwapBB, then load the trained weights
        import torch
        sd_ = torch.load(path, map_location="cpu", weights_only=False); sd_ = sd_.get("state_dict", sd_)
        if any(".bna_" in k for k in sd_):   # 22 Nov item 3: bottleneck adapters inside the coarse transformer: base architecture, add_bottleneck, then every weight from the checkpoint
            bna = sd_
            args = SimpleNamespace(ckpt=os.environ.get("NADIR_SWAP_BASE", "/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt"), thr=thr, ckpt2="large")
        if any(k.startswith("backbone.adapter.") for k in sd_):
            sw = (sd_, "dino" if sd_["backbone.adapter.proj.weight"].shape[1] == 768 else ("resnet" if "backbone.adapter.ctx.weight" in sd_ else "resnet1x1"))   # 22 Nov: a checkpoint without ctx weights = 1x1-only adapter
            args = SimpleNamespace(ckpt=os.environ.get("NADIR_SWAP_BASE", "/scratch/yashm.iitp/full_v/weights/minima_loftr_ft_s250.ckpt"), thr=thr, ckpt2="large")   # base architecture only: every weight is then loaded from the swap checkpoint
    m = load_model(method, args, use_path=False)
    if sw:
        import swap_bb   # vendored next to this file (fine-matcher ft_code, 21 Nov)
        model = m.__self__.model
        swap_bb.wrap(model, sw[1]); r_ = model.load_state_dict(sw[0], strict=False)
        print("SWAP_LOADED", sw[1], "missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys), flush=True)
    if bna is not None:
        import arch_mods   # vendored next to this file
        model = m.__self__.model
        arch_mods.add_bottleneck(model, arch_mods.bna_rank(bna)); r_ = model.load_state_dict(bna, strict=False)
        print("BNA_LOADED rank", arch_mods.bna_rank(bna), "missing", len(r_.missing_keys), "unexpected", len(r_.unexpected_keys), flush=True)
    attn = os.environ.get("NADIR_COARSE_ATTN", "linear")   # fine-matcher batch (17 Nov): exact softmax coarse attention for checkpoints trained with it; default linear = unchanged
    if attn != "linear":
        import arch_mods   # vendored next to this file
        arch_mods.set_coarse_attention(m.__self__.model, attn)
        print("COARSE_ATTN", attn, flush=True)
    return m


def autocast_fp16(match):
    """Run the matcher's forward pass under torch.autocast(float16) (MINIMA has no half-precision option of its own); RANSAC and everything after stay fp32."""
    import torch
    model = match.__self__.model
    fwd = model.forward

    def forward(*a, **k):
        with torch.autocast("cuda", dtype=torch.float16):
            return fwd(*a, **k)
    model.forward = forward


class FastMinima:
    """MINIMA-LoFTR with the speed options of the minima-speed branch, same call interface as the DataIOWrapper (matcher(qc, tc) -> dict(mkpts0, mkpts1, mconf) in canvas pixels).
    batch > 1: match_candidate runs the windows of a crop in chunks of `batch` pairs per forward pass (self.pairs). cudnn_benchmark / compile: runtime options. The uint8 canvases are
    uploaded as one pinned batch and normalised on the GPU; the model is the same MINIMA LoFTR under the same fp16 autocast, preprocessing is the wrapper's for 640x480 input (gray / 255, no resize)."""

    def __init__(self, match, fp16=True, batch=1, cudnn_benchmark=False, compile=False, trt_plan=None):
        import torch
        self.torch, self.batch, self.fp16 = torch, int(batch), fp16
        self.model = match.__self__.model.eval()
        if cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        if trt_plan:  # CNN backbone as a TensorRT engine (scripts/trt_backbone.py), the rest stays PyTorch
            from trt_backbone import TRTBackbone
            self.model.backbone = TRTBackbone(trt_plan)
        self._fwd = torch.compile(self.model) if compile else self.model

    def pairs(self, qcs, tcs):
        """one forward pass over len(qcs) canvas pairs; returns one dict(mkpts0, mkpts1, mconf) per pair."""
        torch = self.torch
        with torch.no_grad():
            q = torch.from_numpy(np.stack(qcs)).pin_memory().cuda(non_blocking=True)[:, None].float().div_(255.0)
            t = torch.from_numpy(np.stack(tcs)).pin_memory().cuda(non_blocking=True)[:, None].float().div_(255.0)
            b = {"image0": q, "image1": t}
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                self._fwd(b)
            k0, k1, cf, bi = b["mkpts0_f"].float().cpu().numpy(), b["mkpts1_f"].float().cpu().numpy(), b["mconf"].float().cpu().numpy(), b["b_ids"].cpu().numpy()
        return [dict(mkpts0=k0[bi == i], mkpts1=k1[bi == i], mconf=cf[bi == i]) for i in range(len(qcs))]

    def __call__(self, qc, tc):
        return self.pairs([qc], [tc])[0]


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


WHOLE_MAP = False  # hif_fine_v1 W1 (cfg map_side "whole", default off): the grid policy matches the query canvas against the WHOLE crop in one call (image1 = crop padded to x32) instead of query-sized windows


def whole_view(q, t):
    """W1: one view, the query pasted centred on the EDM_W x EDM_H canvas (canvas fit sets it to hold the whole query), the whole crop as image 1 (LoFTR takes different
    image sizes; padded with the crop median to multiples of 32). Same tuple as match_edm.views."""
    qx, qy = (me.EDM_W - q.shape[1]) // 2, (me.EDM_H - q.shape[0]) // 2
    th, tw = t.shape
    H, W = -(-th // 32) * 32, -(-tw // 32) * 32
    return [(me.paste(q, me.EDM_H, me.EDM_W, qx, qy, int(np.median(q))), me.paste(t, H, W, 0, 0, int(np.median(t))), 1, np.array([-qx, -qy]), 1, np.array([0, 0]))]


FILL_MASK = False  # hif_fine_v1 Stage 3 (cfg fill_mask, default off): matches on the query's rotation fill are dropped before every window's RANSAC
FILL_STATS = [0, 0]  # [matches, matches on the fill] since last reset (counted when FILL_MASK or LOG_WINDOWS; read by nadirx.fine.exhaustive)
LOG_POOL = False  # Stage 1 exhaustive log only (set by nadirx.fine.exhaustive): with LOG_WINDOWS, also fit and log the pooled RANSAC (result unchanged)
LOG_WINDOWS = False  # logging only (abstention layer, set by nadirx.fine; default off): the result also carries "wins" = [window index, inliers, H] of every
# window, "mk" = the best window's matches (query px, crop px) and "nwin" = windows run (also for candidates without a homography), for
# window agreement, MAGSAC support and the time replay. Never changes a result.
DUMP = None  # research only: a list the engine sets to collect every raw match of every window of the candidate in progress (cfg match_dump)


def match_candidate(match, method, qimg, timg, early_exit=0, policy="grid", pool=None):
    """The best RANSAC fit over the windows of one (query, crop) pair; policy "grid" = every 640x480 window (early exit at `early_exit` inliers), "center_only" = the single
    centred window. Returns (result dict, windows run)."""
    best, nwin = dict(me.NO_MATCH), 0
    views = [center_view(qimg, timg)] if policy == "center_only" else (whole_view(qimg, timg) if WHOLE_MAP else me.views(qimg, timg, "windows"))
    bs = getattr(match, "batch", 1)
    if bs > 1:
        views = list(views)  # chunks need look-ahead
    wins, best_mk = [], None
    cache = {}  # window index -> raw matches of its chunk (batch > 1); the windows after an early exit in a chunk are computed but never used
    qm = (cv2.erode((qimg > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if (FILL_MASK or LOG_WINDOWS) else None  # the query's valid (non-fill) pixels
    all_mk = [] if (LOG_WINDOWS and LOG_POOL and not pool) else None  # Stage 1 exhaustive log: every window's matches for the logged pooled fit
    pooled = [] if pool else None  # pool = minimum pooled inliers (cfg pool_ransac): the matches of every window, in query / crop pixels, for ONE RANSAC after the windows
    for wi, (qc, tc, sq, oq, st, ot) in enumerate(views):
        if policy == "center_only":
            cv2.setRNGSeed(0)  # the RANSAC of the single window is repeatable
        if bs > 1:
            if wi not in cache:
                chunk = views[wi:wi + bs]
                for j, d in enumerate(match.pairs([v[0] for v in chunk], [v[1] for v in chunk])):
                    cache[wi + j] = d
            d = cache.pop(wi)
            mk0, mk1, conf = d["mkpts0"].astype(np.float64), d["mkpts1"].astype(np.float64), np.asarray(d["mconf"])
        else:
            mk0, mk1, conf = minima_pairs(match, qc, tc, method)
        if qm is not None and len(mk0):     # matches whose query point is on the rotation fill (query == 0): counted; dropped before the fit with FILL_MASK
            pq = np.clip((mk0 * sq + oq).astype(int), 0, [qimg.shape[1] - 1, qimg.shape[0] - 1])
            FILL_STATS[0] += len(pq); FILL_STATS[1] += int((~qm[pq[:, 1], pq[:, 0]]).sum())
        res = me.fit(mk0 * sq + oq, mk1 * st + ot, conf, qimg.shape, timg.shape, 1.0, qm if FILL_MASK else None)
        if LOG_WINDOWS:
            wins.append([wi, int(res["inliers"]), res.get("H"), time.perf_counter()])  # 4th: when the window finished (Stage 1 exhaustive log: per-window seconds)
        if pooled is not None:
            pooled.append((mk0 * sq + oq, mk1 * st + ot, np.asarray(conf, np.float64)))
        if all_mk is not None:
            all_mk.append((mk0 * sq + oq, mk1 * st + ot, np.asarray(conf, np.float64)))
        nwin += 1
        if DUMP is not None:
            DUMP.append((nwin, mk0 * sq + oq, mk1 * st + ot, conf, res["inliers"]))
        if res["inliers"] > best["inliers"]:
            best = res
            if LOG_WINDOWS:
                best_mk = (mk0 * sq + oq, mk1 * st + ot)
        if early_exit and best["inliers"] >= early_exit:
            break
    if pooled and len(pooled) > 1 and not (early_exit and best["inliers"] >= early_exit):
        # one RANSAC over the matches of ALL windows, duplicates removed (the same match seen by two overlapping windows: query and crop points within 2 px, the more confident one kept). The pooled fit replaces the best
        # window only if it has at least `pool` inliers and more than that window: a weak candidate whose evidence is split over windows can now reach the accept threshold.
        q0, t0, c0 = (np.concatenate(z) for z in zip(*pooled))
        order = np.argsort(-c0)
        key = np.round(np.hstack([q0, t0]) / 2.0).astype(np.int64)
        _, first = np.unique(key[order], axis=0, return_index=True)
        keep = order[np.sort(first)]
        if len(keep) >= 4:
            cv2.setRNGSeed(0)
            res = me.fit(q0[keep], t0[keep], c0[keep], qimg.shape, timg.shape, 1.0, None)
            pi = int(res["inliers"])
            if pi >= pool and pi > best["inliers"]:
                res["pooled"] = True
                best = res
            best["pooled_inl"] = pi  # logged on the candidate (also when the pooled fit was not used)
    if LOG_WINDOWS and LOG_POOL and pooled is None and len(wins) > 1 and all_mk:
        # Stage 1 exhaustive log only (LOG_POOL): the pooled RANSAC the cfg pool_ransac path would fit (all windows' matches, duplicates
        # within 2 px removed, same dedup and seed), logged as (inliers, H); never replaces the result
        q0, t0, c0 = (np.concatenate(z) for z in zip(*all_mk))
        order = np.argsort(-c0)
        key = np.round(np.hstack([q0, t0]) / 2.0).astype(np.int64)
        _, first = np.unique(key[order], axis=0, return_index=True)
        keep = order[np.sort(first)]
        if len(keep) >= 4:
            cv2.setRNGSeed(0)
            pr = me.fit(q0[keep], t0[keep], c0[keep], qimg.shape, timg.shape, 1.0, None)
            best = dict(best, pool_fit=(int(pr["inliers"]), pr.get("H")))
    if LOG_WINDOWS:
        best = dict(best, wins=wins, mk=best_mk, nwin=nwin)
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
