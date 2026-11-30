"""The IR default end to end for a query file, from images to matches (settings: nadir/ir_default.py):
  CFOG 4 m, CFOG 2 m, structural 2 m scores -> G flat retrieval (top-20) -> crops, MINIMA-LoFTR on the top-5, fallback on ranks 6-20 (scripts/run_ir_pipeline.py)
Needs the offline map index: data/tiles_ir_256 and the fp32 descriptor cache runs/emb_cache/megaloc_sharedvlad_fp32_* (scripts/retrieve_shared_vlad.py), and the queries twice:
benchmark format (--queries, retrieval) and at 0.5 m/px (--queries05, matching; data/ir_gsd0p5/queries.json). Writes runs/match_minima_loftr__<tag>_adaptive.json.
One GPU job at a time; every step waits for the GPU to cool (run_ir_pipeline.py) and the scoring is scripts/score_official.py.

  python scripts/run_ir_default.py --tag smoke --queries Q.json --queries05 Q05.json [--no-prior] [--out-dir runs/smoke] [--seed runs/match_x.json ...]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--queries05", required=True)
    ap.add_argument("--no-prior", action="store_true", help="every tile of the map is a candidate (no 5 km prior)")
    ap.add_argument("--out-dir", default="runs/default")
    ap.add_argument("--seed", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=9G", "-p", "MemorySwapMax=0"]
    base = ["--root", "data/raw/thermal_uav", "--tiles", "data/tiles_ir_256/tiles.json", "--queries", a.queries, "--tag", a.tag, "--runs", a.out_dir]
    radius = ["--radius-m", "1000000", "--whole-map"] if a.no_prior else []  # whole-map: one FFT of the map for all queries
    sh(cap + [PY, "scripts/cfog_rank.py", *base, *radius, "--gsd", "4"])
    sh(cap + [PY, "scripts/cfog_rank.py", *base, *radius, "--gsd", "2"])
    sh(cap + [PY, "scripts/structural_rank.py", *base, *radius, "--gsd", "2"])
    ret = f"{a.out_dir}/retrieval_{a.tag}.json"
    sh(cap + [PY, "scripts/retrieve_g_flat.py", "--queries", a.queries, "--radius-m", "1e9" if a.no_prior else "5000", "--out", ret,
              "--cfog4", f"{a.out_dir}/scores_cfog_4m_{a.tag}.npz", "--cfog2", f"{a.out_dir}/scores_cfog_2m_{a.tag}.npz", "--struct", f"{a.out_dir}/scores_structural_2mzscore_{a.tag}.npz"])
    sh([PY, "scripts/run_ir_pipeline.py", "--tag", a.tag, "--queries", a.queries05, "--retrieval", ret] + (["--seed", *a.seed] if a.seed else []))


if __name__ == "__main__":
    main()
