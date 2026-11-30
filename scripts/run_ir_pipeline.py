"""The default IR pipeline from a retrieval json: crops -> MINIMA-LoFTR on the top-5 -> adaptive fallback (nadir/ir_default.py holds every setting).
One GPU job at a time: each matching step waits for the GPU to cool below --cool-c and is restarted with --resume after the watchdog (scripts/watchdog.sh) kills it or a query passes --query-timeout (saved as no match, exit 75).

  python scripts/run_ir_pipeline.py --tag shared_small_prior --queries data/ir_gsd0p5/queries.json --retrieval runs/retrieval_shared_small_prior.json \
      --seed runs/match_minima_loftr__small_crop600_fp16_ee.json ...
Writes runs/match_minima_loftr__<tag>_s1.json (top-5), <tag>_s2.json (fallback candidates of the triggered queries) and <tag>_adaptive.json (merged: evaluate.py
takes the best candidate; its time is the sum). --seed: runs of the same settings and crops whose (query, tile) pairs are copied instead of matched again.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadir import ir_default as D

PY = sys.executable


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kw)


def gpu_temp():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)


def matcher(args, name, log, extra):
    dst = f"runs/match_minima_loftr__{name}.json"
    for attempt in range(80):
        while gpu_temp() >= args.cool_c:
            time.sleep(20)
        cmd = ["systemd-run", "--user", "--scope", "-p", "MemoryMax=9G", "-p", "MemorySwapMax=0", PY, "scripts/match_minima.py", "--method", "loftr", "--name", name,
               "--queries", args.queries, "--early-exit", str(args.early_exit),
               "--query-timeout", str(args.query_timeout)] + (["--fp16"] if args.fp16 else []) + extra
        if attempt or os.path.exists(dst):
            cmd.append("--resume")
        with open(log, "a") as f:
            if sh(cmd, stdout=f, stderr=subprocess.STDOUT).returncode == 0:
                return
        with open("runs/logs/pipeline_restarts.log", "a") as f:
            f.write(f"{time.strftime('%T')} {name} stopped (attempt {attempt + 1}), cooling\n")
    sys.exit(f"{name}: too many restarts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--queries", required=True, help="queries at CROP_GSD m/px (data/ir_gsd0p5/queries.json or data/ir_heldout_gsd0p5/queries.json)")
    ap.add_argument("--retrieval", required=True, help="retrieval json over the 256 m tiles (top 20)")
    ap.add_argument("--tiles256", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--pool", default="data/ir_crop600_pool")
    ap.add_argument("--seed", nargs="*", default=[])
    ap.add_argument("--topk", type=int, default=D.TOPK)
    ap.add_argument("--crop-m", type=float, default=D.CROP_M)
    ap.add_argument("--early-exit", type=int, default=D.EARLY_EXIT)
    ap.add_argument("--trigger-thr", type=float, default=D.FALLBACK_TRIGGER_THR)
    ap.add_argument("--fallback-ranks", type=int, nargs=2, default=D.FALLBACK_RANKS)
    ap.add_argument("--fallback-accept-thr", type=float, default=D.FALLBACK_ACCEPT_THR)
    ap.add_argument("--centre-fallback", action=argparse.BooleanOptionalAction, default=D.CENTRE_FALLBACK)
    ap.add_argument("--centre-only", action="store_true", help="only the centre stage, on an existing <tag>_s1 / _s2 (the grid passes are not rerun)")
    ap.add_argument("--accept-thr", type=float, default=D.ACCEPT_THR)
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=D.FP16)
    ap.add_argument("--query-timeout", type=float, default=D.QUERY_TIMEOUT_S, help="seconds per query and stage; over it the query is a no match (0 = off)")
    ap.add_argument("--cool-c", type=int, default=60)
    args = ap.parse_args()
    os.environ.setdefault("MINIMA_REPO", str(Path.home() / "MINIMA"))
    os.makedirs("runs/logs", exist_ok=True)
    t, c1, c2 = args.tag, f"data/ir_{args.tag}", f"data/ir_{args.tag}_extra"
    if not args.centre_only:
        grid_stages(args, t, c1, c2)
    if args.centre_fallback:
        centre_stage(args, t, c1, c2)


def grid_stages(args, t, c1, c2):
    sh([PY, "scripts/build_ir_crops.py", "--retrieval", args.retrieval, "--tiles", args.tiles256, "--size-m", str(args.crop_m), "--gsd", str(D.CROP_GSD),
        "--topk", str(args.topk), "--pool", args.pool, "--out-dir", c1], check=True)
    seed = ["--seed"] + args.seed if args.seed else []
    matcher(args, f"{t}_s1", f"runs/logs/pipe_{t}_s1.log", ["--tiles", f"{c1}/tiles.json", "--retrieval", f"{c1}/retrieval.json", "--topk", str(args.topk)] + seed)
    sel = f"runs/adaptive_{t}_queries.json"
    sh([PY, "scripts/adaptive_candidates.py", "select", f"runs/match_minima_loftr__{t}_s1.json", "--queries", args.queries, "--tiles", f"{c1}/tiles.json",
        "--thr", str(args.trigger_thr), "--out", sel], check=True)
    lo, hi = args.fallback_ranks
    sh([PY, "scripts/build_ir_crops.py", "--retrieval", args.retrieval, "--tiles", args.tiles256, "--size-m", str(args.crop_m), "--gsd", str(D.CROP_GSD),
        "--skip", str(lo - 1), "--topk", str(hi), "--only", sel, "--pool", args.pool, "--out-dir", c2], check=True)
    matcher(args, f"{t}_s2", f"runs/logs/pipe_{t}_s2.log", ["--tiles", f"{c2}/tiles.json", "--retrieval", f"{c2}/retrieval.json", "--topk", str(hi - lo + 1)] + seed)
    sh([PY, "scripts/adaptive_candidates.py", "merge", f"runs/match_minima_loftr__{t}_s1.json", f"runs/match_minima_loftr__{t}_s2.json",
        "--accept-thr", str(args.fallback_accept_thr), "--out", f"runs/match_minima_loftr__{t}_adaptive.json"], check=True)


def centre_stage(args, t, c1, c2):
    """Queries still unanswered after the grid passes (no valid candidate with >= --accept-thr inliers in <tag>_s1 + _s2): ranks CENTRE_RANKS matched with one centred window each
    (<tag>_s3); <tag>_final.json = s1 + s2 + s3 (an answered query keeps exactly its grid candidates)."""
    s1, s2, s3 = (f"runs/match_minima_loftr__{t}_{k}.json" for k in ("s1", "s2", "s3"))
    base = f"runs/match_minima_loftr__{t}_grid.json"  # s1 + s2 with the fallback accept threshold, the baseline
    sh([PY, "scripts/adaptive_candidates.py", "merge", s1, s2, "--accept-thr", str(args.fallback_accept_thr), "--out", base], check=True)
    tiles = f"{c1}/tiles.json"
    sel, c3 = f"runs/centre_{t}_queries.json", f"data/ir_{t}_centre"
    sh([PY, "scripts/adaptive_candidates.py", "select", base, "--queries", args.queries, "--tiles", tiles, f"{c2}/tiles.json", "--thr", str(args.accept_thr), "--out", sel], check=True)
    lo, hi = D.CENTRE_RANKS
    sh([PY, "scripts/build_ir_crops.py", "--retrieval", args.retrieval, "--tiles", args.tiles256, "--size-m", str(args.crop_m), "--gsd", str(D.CROP_GSD), "--skip", str(lo - 1),
        "--topk", str(hi), "--only", sel, "--pool", args.pool, "--out-dir", c3], check=True)
    matcher(args, f"{t}_s3", f"runs/logs/pipe_{t}_s3.log", ["--tiles", f"{c3}/tiles.json", "--retrieval", f"{c3}/retrieval.json", "--topk", str(hi - lo + 1), "--window-policy", "center_only"])
    sh([PY, "scripts/adaptive_candidates.py", "merge", s1, s2, s3, "--accept-thr", str(args.fallback_accept_thr), "--out", f"runs/match_minima_loftr__{t}_final.json"], check=True)


if __name__ == "__main__":
    main()
