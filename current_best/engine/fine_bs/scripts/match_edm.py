"""Feature matching stage (EDM): match each query against the top-K tiles of the coarse retrieval, or against its
ground-truth tile (--oracle).

Retrieved mode: reads runs/retrieval_<retriever>.json (query id -> [{tile, score}, ...], best first), matches the first
--topk tiles of every query that is also in --queries, writes runs/match_edm__<retriever>.json.
Oracle mode: no retrieval file; every query in --queries is matched against the one tile that contains its ground-truth
centre (nearest tile centre if several), writes runs/match_edm__oracle.json. An upper bound for the matcher.

Default --mode is windows (native-resolution 640x480 windows over the tile, best by inliers, --mask off); see --help.

Output: query id -> [{tile, inliers, inlier_ratio, H, time_s, mconf_mean, mconf_median}], tiles in retrieval order.
H is a 3x3 list-of-lists (query pixels -> tile pixels) or null, pixel convention in nadir/geo.py. mconf_* = mean / median
EDM match confidence over the RANSAC inliers (0 when there is no H). time_s excludes model loading (a warm-up run is done
first). The file is rewritten every SAVE_EVERY queries, so a crash keeps the finished queries.

The model is an exported EDM ONNX with a fixed input [1, 2, 480, 640] (query, tile); it is not in the repo (weights/ is
gitignored), pass --weights or put it at weights/edm_w640_h480_topk1680.onnx. --mode full instead runs the PyTorch EDM
(https://github.com/chicleee/EDM, cloned outside this repo: --edm-repo or $EDM_REPO) with the official outdoor checkpoint
(--ckpt, default weights/edm_outdoor.ckpt) on 1024x1024 canvases without resizing.

  python scripts/match_edm.py --retrieval runs/retrieval_megaloc_vlad.json     -> runs/match_edm__megaloc_vlad.json
  python scripts/match_edm.py --oracle                                         -> runs/match_edm__oracle.json
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image

from nadir import io as nio
from nadir.geo import haversine_m

ROOT = Path(__file__).resolve().parents[1]

EDM_W, EDM_H = 640, 480
NATIVE = 1024  # --mode full: canvas side at native resolution (the tiles are 1024 x 1024)
FULL = 1024  # --mode full: network input side (--full-size); below NATIVE the canvases are resized down
DEFAULT_WEIGHTS = "weights/edm_w640_h480_topk1680.onnx"
DEFAULT_CKPT = "weights/edm_outdoor.ckpt"
SAVE_EVERY = 2
NO_MATCH = dict(H=None, inliers=0, inlier_ratio=0.0, mconf_mean=0.0, mconf_median=0.0)


def load_session(path):
    if not os.path.exists(path):
        sys.exit(f"EDM weights not found: {path}\n  put the .onnx there or pass --weights <file>")
    import onnxruntime as ort
    ort.preload_dlls()  # lets ORT find the CUDA 12 libraries that the torch wheels ship; without it it falls back to CPU
    sess =ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print(f"onnxruntime {ort.__version__}, active providers: {sess.get_providers()}", flush=True)
    sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 2, EDM_H, EDM_W), np.float32)})  # warm-up, not timed
    return sess


def load_torch_model(repo, ckpt, config="indoor"):
    """Official PyTorch EDM (not vendored: cloned outside this repo) with the outdoor checkpoint on FULL x FULL inputs.
    config indoor = the authors' ONNX export / demo setup: indoor config file on top of the defaults, MCONF_THR 0.2,
    BORDER_RM 2, TOPK = 0.35 x coarse grid. config outdoor = their outdoor config file as it is (MCONF_THR 0.05,
    BORDER_RM 0, TOPK 7257). Either way NPE (RoPE position scaling) is trained-at-832 over the test size."""
    if not repo or not os.path.isdir(repo):
        sys.exit(f"--mode full needs the EDM source (https://github.com/chicleee/EDM): pass --edm-repo <dir> or set EDM_REPO (got {repo!r})")
    if not os.path.exists(ckpt):
        sys.exit(f"EDM checkpoint not found: {ckpt}\n  put edm_outdoor.ckpt there or pass --ckpt <file>")
    import torch
    sys.path.insert(0, repo)
    from src.config.default import get_cfg_defaults
    from src.edm.edm import EDM
    from src.utils.misc import lower_config
    cfg = get_cfg_defaults()
    cfg.merge_from_file(os.path.join(repo, f"configs/edm/{config}/edm_base.py"))
    if config == "indoor":
        cfg.EDM.COARSE.MCONF_THR = 0.2
        cfg.EDM.COARSE.BORDER_RM = 2
        cfg.EDM.COARSE.TOPK = int(FULL / 8 * FULL / 8 * 0.35)
    cfg.EDM.NECK.NPE = [832, 832, FULL, FULL]  # [train H, W, test H, W] of the RoPE position scaling; trained at 832, test = input size
    model = EDM(config=lower_config(cfg)["edm"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])
    model = model.eval().cuda()
    print(f"PyTorch EDM {ckpt} on {torch.cuda.get_device_name(0)}: {config} config, input {FULL}x{FULL}, mconf_thr={cfg.EDM.COARSE.MCONF_THR}, "
          f"border_rm={cfg.EDM.COARSE.BORDER_RM}, topk={cfg.EDM.COARSE.TOPK}", flush=True)
    with torch.no_grad():  # warm-up, not timed
        model({"image0": torch.zeros(1, 1, FULL, FULL).cuda(), "image1": torch.zeros(1, 1, FULL, FULL).cuda()})
    return model


def load_image_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def edm_match(sess, query_path, tile_path, mode="windows", qscale=1.0, mask=False, invert=False, clahe=False):
    """Match one query against one tile. Returns (result dict with H, inliers, inlier_ratio, mconf_*, seconds).
    invert: query = 255 - query. clahe: CLAHE (clip 2, 8x8 grid) on both the query and the tile."""
    t0 = time.perf_counter()
    q, t = load_image_gray(query_path), load_image_gray(tile_path)
    if invert:
        q = 255 - q
    if clahe:
        c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        q, t = c.apply(q), c.apply(t)
    res = run_edm(sess, q, t, mode, qscale, mask)
    return res, time.perf_counter() - t0


def paste(img, h, w, x, y, fill):
    """h x w canvas of `fill` with img pasted at (x, y); parts outside the canvas are cropped."""
    c = np.full((h, w), fill, np.uint8)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + img.shape[1], w), min(y + img.shape[0], h)
    if x1 > x0 and y1 > y0:
        c[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]
    return c


def valid_mask(q, erode_px=8):
    """Bool mask of the query pixels that are real image: not the black fill left by the north-up rotation (pure-black
    pixels connected to the image border), eroded by erode_px so matches on the fill edge are dropped too."""
    zero = (q == 0).astype(np.uint8)
    _, lab = cv2.connectedComponents(zero, connectivity=4)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    valid = ~(np.isin(lab, border[border > 0]) & (zero > 0))
    k = 2 * erode_px + 1
    return cv2.erode(valid.astype(np.uint8), np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE).astype(bool)


STARTS_DENSITY = 1.0  # > 1: more windows per axis (overlap grows); the engine's "dense" stage sets it for one candidate pass and puts it back


def starts(n, win):
    """Window offsets along an axis of length n: the fewest equally spaced windows of size win that cover it (x STARTS_DENSITY windows with the dense stage)."""
    if n <= win:
        return [0]
    k = int(np.ceil(n / win)) if STARTS_DENSITY == 1.0 else int(np.ceil((n / win - 1) * STARTS_DENSITY)) + 1
    return np.linspace(0, n - win, k).astype(int)


def views(q, t, mode):
    """Yield (query image, tile image, sq, oq, st, ot) with both images EDM_H x EDM_W uint8; an EDM coordinate (x, y) is
    query pixel (x, y) * sq + oq and tile pixel (x, y) * st + ot (sq, oq, st, ot are 2-vectors).
    squash: both ground-extent canvases (query centred on a tile-sized canvas) are resized to 640x480, aspect not kept.
    uniform: the same canvases resized by one factor to fit 640x480, padded (no distortion).
    full: native resolution on 1024x1024 canvases (PyTorch EDM, see load_torch_model).
    windows: native resolution; the tile is cut into 640x480 windows covering it, the query is pasted centred on a
      640x480 canvas (cropped if larger) for each window. All windows are yielded; nothing here knows the true position."""
    (qh, qw), (th, tw) = q.shape, t.shape
    qmed, tmed = int(np.median(q)), int(np.median(t))
    if mode == "windows":
        qx, qy = (EDM_W - qw) // 2, (EDM_H - qh) // 2
        qc = paste(q, EDM_H, EDM_W, qx, qy, qmed)
        for y0 in starts(th, EDM_H):
            for x0 in starts(tw, EDM_W):
                yield qc, paste(t[y0:y0 + EDM_H, x0:x0 + EDM_W], EDM_H, EDM_W, 0, 0, tmed), 1, np.array([-qx, -qy]), 1, np.array([x0, y0])
        return
    if mode == "full":  # NATIVE x NATIVE canvases, query centred, tile top-left; resized to FULL x FULL only if FULL < NATIVE
        if max(th, tw, qh, qw) > NATIVE:
            raise ValueError(f"--mode full needs tile and query within {NATIVE} px, got tile {tw}x{th}, query {qw}x{qh}")
        qx, qy = (NATIVE - qw) // 2, (NATIVE - qh) // 2
        qc, tc = paste(q, NATIVE, NATIVE, qx, qy, qmed), paste(t, NATIVE, NATIVE, 0, 0, tmed)
        if FULL != NATIVE:
            qc, tc = (cv2.resize(c, (FULL, FULL), interpolation=cv2.INTER_AREA) for c in (qc, tc))
        yield qc, tc, NATIVE / FULL, np.array([-qx, -qy]), NATIVE / FULL, 0
        return
    ch, cw = max(th, qh), max(tw, qw)
    qx, qy = (cw - qw) // 2, (ch - qh) // 2
    qcan, tcan = paste(q, ch, cw, qx, qy, qmed), paste(t, ch, cw, 0, 0, tmed)
    if mode == "squash":
        sc = np.array([cw / EDM_W, ch / EDM_H])
        qc, tc = (cv2.resize(c, (EDM_W, EDM_H), interpolation=cv2.INTER_LINEAR) for c in (qcan, tcan))
    else:  # uniform
        f = min(EDM_W / cw, EDM_H / ch)
        rw, rh = round(cw * f), round(ch * f)
        sc = np.array([cw / rw, ch / rh])
        qc, tc = (paste(cv2.resize(c, (rw, rh), interpolation=cv2.INTER_LINEAR), EDM_H, EDM_W, 0, 0, m) for c, m in ((qcan, qmed), (tcan, tmed)))
    yield qc, tc, sc, -np.array([qx, qy]), sc, 0


def edm_pairs(sess, qc, tc, mconf_thr=0.2, res=8.0):
    """Run EDM on a query/tile pair of EDM_H x EDM_W uint8 images; returns kept matches (mk0 query, mk1 tile, conf) in
    EDM pixel coordinates.

    Model input: [1, 2, H, W] (channel 0 = image0/query, channel 1 = image1/tile), output [K, 11]:
    0:2 kpts0_c, 2:4 kpts1_c, 4:6 offset01, 6:8 offset10, 8 score01, 9 score10, 10 mconf.
    Post-processing follows the official deploy/run_onnx.py."""
    x = np.stack([qc, tc], axis=0).astype(np.float32)[None] / 255.0  # [1, 2, H, W]
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    out = out.reshape(-1, out.shape[-1])

    kpts0 = out[:, 0:2].astype(np.float64)      # query canvas, coarse
    kpts1 = out[:, 2:4].astype(np.float64)      # tile, coarse
    off01 = out[:, 4:6] * res                   # query -> tile fine offset
    off10 = out[:, 6:8] * res                   # tile -> query fine offset
    s01, s10 = out[:, 8], out[:, 9]
    mconf = out[:, 10]

    # Bi-directional pairs (official post-processing).
    mk0 = np.concatenate([kpts0, kpts0 + off10])
    mk1 = np.concatenate([kpts1 + off01, kpts1])
    score = np.concatenate([s01, s10])
    conf = np.concatenate([mconf, mconf])

    b = 16  # border_rm = local_resolution * 2
    keep = (
        (conf > mconf_thr)
        & (mk0[:, 0] >= b) & (mk0[:, 0] <= EDM_W - b)
        & (mk0[:, 1] >= b) & (mk0[:, 1] <= EDM_H - b)
        & (mk1[:, 0] >= b) & (mk1[:, 0] <= EDM_W - b)
        & (mk1[:, 1] >= b) & (mk1[:, 1] <= EDM_H - b)
    )
    pick = np.concatenate([s01 > s10, ~(s01 > s10)]) & (score > 1e-6)
    keep &= pick
    return mk0[keep], mk1[keep], conf[keep]


def torch_pairs(model, qc, tc):
    """PyTorch EDM on a query/tile pair of FULL x FULL uint8 images; returns the model's final matches (confidence
    threshold and border removal are done inside, as configured in load_torch_model) in canvas pixels."""
    import torch
    batch = {"image0": torch.from_numpy(qc)[None, None].cuda().float() / 255, "image1": torch.from_numpy(tc)[None, None].cuda().float() / 255}
    with torch.no_grad():
        model(batch)
    return batch["mkpts0_f"].cpu().numpy().astype(np.float64), batch["mkpts1_f"].cpu().numpy().astype(np.float64), batch["mconf"].cpu().numpy()


def fit(mk0, mk1, conf, qshape, tshape, qscale, mask=None):
    """RANSAC homography query px -> tile px. mk0 are pixels of the (rescaled) query of shape qshape, mk1 tile pixels;
    qscale = (x, y) factors from the original query to that rescaled one, undone before the fit. mask (original query
    shape, bool) drops matches whose query point is on the rotation fill."""
    (qh, qw), (th, tw) = qshape, tshape
    inside = (
        (mk0[:, 0] >= 0) & (mk0[:, 0] < qw) & (mk0[:, 1] >= 0) & (mk0[:, 1] < qh)
        & (mk1[:, 0] >= 0) & (mk1[:, 0] < tw) & (mk1[:, 1] >= 0) & (mk1[:, 1] < th)
    )
    mk0, mk1, conf = mk0[inside] / qscale, mk1[inside], conf[inside]
    if mask is not None and len(mk0):
        ix = np.clip(mk0.astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        mk0, mk1, conf = mk0[mask[ix[:, 1], ix[:, 0]]], mk1[mask[ix[:, 1], ix[:, 0]]], conf[mask[ix[:, 1], ix[:, 0]]]
    if len(mk0) < 4:
        return dict(NO_MATCH)

    if os.environ.get("NADIR_SEED_RANSAC"):  # audit 19 Nov (default off): RANSAC seeded from the matches themselves, so identical inputs give identical fits
        cv2.setRNGSeed(int(abs(float(mk0.sum()) * 1000.0 + float(mk1.sum()) * 7.0 + len(mk0))) % 2147483647)
    H, mask = cv2.findHomography(
        mk0.reshape(-1, 1, 2), mk1.reshape(-1, 1, 2),
        method=cv2.RANSAC, ransacReprojThreshold=float(os.environ.get("NADIR_RANSAC_PX", 3.0)),      # NADIR_RANSAC_PX: hif_fine_v1 benchmark copy (8 = one coarse cell, for coarse-only matches)
    )
    if H is None or mask is None:
        return dict(NO_MATCH)

    inl = mask.ravel().astype(bool)
    if os.environ.get("NADIR_RANSAC_RECOUNT"):  # 3 Dec (default off): OpenCV 4.x returns the inlier mask of the best RANSAC sample, from before its final
        # refinement of H; OpenCV 5 recounts against the refined H. Same H, but 4.x counts ~7 % fewer inliers (0.933 median on 600 synthetic match sets;
        # 0.931 on 502 identical board windows: the Orin image has OpenCV 4.10, PARAM's 0.947 run 5.0), so every accept bar tuned on PARAM is ~7 % harder
        # on the board. Recounting here (squared reprojection error <= thr^2) gives 5.0's mask exactly (600/600 sets); a no-op on OpenCV 5.
        thr = float(os.environ.get("NADIR_RANSAC_PX", 3.0))
        p = np.c_[mk0, np.ones(len(mk0))] @ np.asarray(H, np.float64).T
        inl = (((p[:, :2] / p[:, 2:3]) - mk1) ** 2).sum(1) <= thr * thr
    if inl.sum() < 4:  # degenerate homography; treat as no match
        return dict(NO_MATCH, inliers=int(inl.sum()), inlier_ratio=float(inl.mean()))
    fp = os.environ.get("NADIR_FIT_POS", "")
    if fp in ("sim", "simacc"):
        # research (hif_fine_v1 stage 3): RANSAC 4-DOF similarity of the same matches, at the same tolerance as the homography (NADIR_RANSAC_PX; was a fixed 3 px).
        # sim: accept on the homography inliers as before, placement (H) from the similarity. simacc: inliers, H and inlier points all from the similarity.
        A, sm = cv2.estimateAffinePartial2D(mk0.reshape(-1, 1, 2), mk1.reshape(-1, 1, 2), method=cv2.RANSAC,
                                            ransacReprojThreshold=float(os.environ.get("NADIR_RANSAC_PX", 3.0)), maxIters=2000, confidence=0.999)
        if A is not None:
            H = np.vstack([A, [0.0, 0.0, 1.0]])
            if fp == "simacc" and sm is not None:
                inl = sm.ravel().astype(bool)
                if inl.sum() < 4:
                    return dict(NO_MATCH, inliers=int(inl.sum()), inlier_ratio=float(inl.mean()))
        elif fp == "simacc":
            return dict(NO_MATCH)
    # inlier_pts: [x_query, y_query, x_tile, y_tile] of every RANSAC inlier (original query px, tile px; 1 decimal), for spread / coverage features
    return dict(H=H.tolist(), inliers=int(inl.sum()), inlier_ratio=float(inl.mean()),
                mconf_mean=float(conf[inl].mean()), mconf_median=float(np.median(conf[inl])),
                inlier_pts=np.round(np.hstack([mk0[inl], mk1[inl]]), 1).tolist())


def run_edm(sess, q, t, mode="windows", qscale=1.0, mask=False):
    """Match query q and tile t (uint8 gray). Both are already 1 m/px, so EDM sees a consistent scale (qscale rescales
    only the query, as a scale test; matches are mapped back to ORIGINAL query pixels). In windows mode the window with
    the most inliers wins."""
    qs = q if qscale == 1.0 else cv2.resize(q, None, fx=qscale, fy=qscale, interpolation=cv2.INTER_AREA if qscale < 1 else cv2.INTER_LINEAR)
    f = np.array([qs.shape[1] / q.shape[1], qs.shape[0] / q.shape[0]])
    qmask = valid_mask(q) if mask else None
    best = dict(NO_MATCH)
    for qc, tc, sq, oq, st, ot in views(qs, t, mode):
        mk0, mk1, conf = (torch_pairs if mode == "full" else edm_pairs)(sess, qc, tc)
        res = fit(mk0 * sq + oq, mk1 * st + ot, conf, qs.shape, t.shape, f, qmask)
        if res["inliers"] > best["inliers"]:
            best = res
    return best


def oracle_tile(v, tiles):
    """Tile of the query's region that contains its ground-truth centre; nearest tile centre if several, None if none.
    Ground truth is read ONLY here, to pick the tile for --oracle. Matching itself never sees it."""
    best, best_d = None, np.inf
    for tid, t in tiles.items():
        if t["region"] != v["region"]:
            continue
        if not (t["lat_min"] <= v["gt_lat"] <= t["lat_max"] and t["lon_min"] <= v["gt_lon"] <= t["lon_max"]):
            continue
        d = haversine_m(v["gt_lat"], v["gt_lon"], (t["lat_min"] + t["lat_max"]) / 2, (t["lon_min"] + t["lon_max"]) / 2)
        if d < best_d:
            best, best_d = tid, d
    return best


def save(out, dst):
    nio.save_json(out, dst + ".tmp")
    os.replace(dst + ".tmp", dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval", default="runs/retrieval_megaloc_vlad.json")
    ap.add_argument("--oracle", action="store_true", help="match against the ground-truth tile instead of the retrieved ones")
    ap.add_argument("--queries", default="benchmark_data/queries.json")
    ap.add_argument("--tiles", default="data/tiles/tiles.json")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--weights", default=str(ROOT / DEFAULT_WEIGHTS))
    ap.add_argument("--mode", choices=["squash", "uniform", "windows", "full"], default="windows",
                    help="how the pair is fed to EDM (see views()). DEFAULT windows: the 1024 tile is cut into overlapping 640x480 windows at native "
                         "resolution and the best window by inliers wins (about 4x slower than squash, far more accurate; measured on queries_small, "
                         "oracle LORO score 1348 vs squash 892 vs full 1088-1116). squash/uniform: one resized pair; full: PyTorch EDM at 1024")
    ap.add_argument("--edm-repo", default=os.environ.get("EDM_REPO"), help="--mode full: directory with the EDM source (default $EDM_REPO)")
    ap.add_argument("--edm-config", choices=["indoor", "outdoor"], default="indoor", help="--mode full: which EDM config file (see load_torch_model)")
    ap.add_argument("--full-size", type=int, default=1024, help="--mode full: network input side, a multiple of 32; below 1024 the 1024 canvases are resized down")
    ap.add_argument("--ckpt", default=str(ROOT / DEFAULT_CKPT), help="--mode full: EDM PyTorch checkpoint (outdoor)")
    ap.add_argument("--mask", action=argparse.BooleanOptionalAction, default=False,
                    help="drop matches on the query's black rotation fill (default off: it gave no measurable gain)")
    ap.add_argument("--query-scale", type=float, default=1.0, help="rescale only the query by this factor before matching (scale test)")
    ap.add_argument("--invert", action="store_true", help="invert the query (255 - pixel) before matching")
    ap.add_argument("--clahe", action="store_true", help="CLAHE on the query and the tile before matching")
    ap.add_argument("--resume", action="store_true", help="keep the queries already in the output file and match only the rest (a run killed by the GPU temperature limit)")
    ap.add_argument("--name", help="output is runs/match_edm__<name>.json (default: oracle / the retriever's name)")
    args = ap.parse_args()

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    plan = {}  # query id -> tile ids to match
    if args.oracle:
        name = "oracle"
        for q, v in queries.items():
            tid = oracle_tile(v, tiles)  # the only ground-truth access
            if tid is None:
                print(f"{q}: no tile contains the ground-truth centre, skipped")
            else:
                plan[q] = [tid]
    else:
        retrieval = nio.load_retrieval(args.retrieval)
        name = Path(args.retrieval).stem.removeprefix("retrieval_")
        plan = {q: [e["tile"] for e in sorted(r, key=lambda e: -e["score"])[: args.topk]] for q, r in retrieval.items() if q in queries}
        if len(plan) < len(retrieval):
            print(f"{len(retrieval) - len(plan)} retrieval queries are not in {args.queries}, skipped")

    name = args.name or name
    mask = args.mask
    print(f"mode={args.mode} mask={mask} query-scale={args.query_scale} topk={'1 (oracle)' if args.oracle else args.topk}", flush=True)
    global FULL
    FULL = args.full_size
    sess = load_torch_model(args.edm_repo, args.ckpt, args.edm_config) if args.mode == "full" else load_session(args.weights)
    dst = os.path.join(args.runs, f"match_edm__{name}.json")
    out = nio.load_json(dst) if args.resume and os.path.exists(dst) else {}
    for qi, (q, tids) in enumerate(plan.items()):
        if q in out:
            continue
        out[q] = []
        for tid in tids:
            res, dt = edm_match(sess, queries[q]["image"], tiles[tid]["image"], args.mode, args.query_scale, mask, args.invert, args.clahe)
            out[q].append(dict(tile=tid, **res, time_s=dt))
            print(f"[{qi + 1}/{len(plan)}] {q} <- {tid} inliers={res['inliers']} ratio={res['inlier_ratio']:.3f} {dt:.2f}s", flush=True)
        if (qi + 1) % SAVE_EVERY == 0:
            save(out, dst)
    save(out, dst)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
