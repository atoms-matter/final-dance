"""Rebuild queries_ir_small.json at another gsd, plus only the tiles those queries need, cut from ref.tif at the same gsd: the oracle tile of
every query and, with --retrieval, its top --topk retrieved tiles. The 1 m/px files are not touched. Same recipe as build_queries_thermal.py
(preprocess) and build_tiles.cut (tile bounds = the 1 m tile's bounds). Existing outputs are kept: tiles.json is merged, PNGs are cut once, named
after the 1 m tile image (tiles of different regions share their PNGs).

  python scripts/build_ir_small_gsd.py --gsd 0.5                                     -> data/ir_gsd0p5/{queries.json, queries/, tiles.json, tiles/}
  python scripts/build_ir_small_gsd.py --gsd 0.5 --retrieval runs/retrieval_cfog_ir.json --topk 5   (adds the retrieved tiles)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from build_queries_visloc import preprocess
from match_edm import oracle_tile
from nadir import io as nio
from nadir import thermal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_uav")
    ap.add_argument("--gsd", type=float, default=0.5)
    ap.add_argument("--queries", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--tiles", default="data/tiles_ir/tiles.json")
    ap.add_argument("--retrieval", help="retrieval json: also cut the top --topk tiles of every query")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    out = args.out_dir or f"data/ir_gsd{str(args.gsd).replace('.', 'p')}"
    os.makedirs(f"{out}/queries", exist_ok=True)
    os.makedirs(f"{out}/tiles", exist_ok=True)

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    sat = thermal.ThermalMap(args.root)
    recs = {(round(r["lat"], 9), round(r["lon"], 9)): r for r in thermal.load_test(args.root)}
    nq = {}
    for q, v in queries.items():
        r = recs[(round(v["gt_lat"], 9), round(v["gt_lon"], 9))]
        path = f"{out}/queries/{q}.png"
        if not os.path.exists(path):
            cv2.imwrite(path, preprocess(cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE), r["rel_height"], r["yaw"], args.gsd, r["fov"]))
        nq[q] = dict(v, image=path, gsd_m=args.gsd)
    need = {oracle_tile(v, tiles) for v in queries.values()}
    if args.retrieval:
        ret = nio.load_retrieval(args.retrieval)
        need |= {e["tile"] for q in queries if q in ret for e in sorted(ret[q], key=lambda e: -e["score"])[:args.topk]}
    tj = f"{out}/tiles.json"
    nt = nio.load_tiles(tj) if os.path.exists(tj) else {}
    cut = 0
    for tid in sorted(need - {None}):
        t = tiles[tid]
        tp = f"{out}/tiles/{Path(t['image']).stem}.png"
        if not os.path.exists(tp):
            lat, lon = (t["lat_min"] + t["lat_max"]) / 2, (t["lon_min"] + t["lon_max"]) / 2
            cv2.imwrite(tp, cv2.cvtColor(sat.crop(lat, lon, t["size_m"], t["size_m"], args.gsd), cv2.COLOR_RGB2BGR))
            cut += 1
        nt[tid] = dict(t, image=tp)
    nio.save_json(nq, f"{out}/queries.json")
    nio.save_json(nt, tj)
    print(f"{len(nq)} queries, {len(nt)} tile entries ({cut} PNGs cut now) -> {out}")


if __name__ == "__main__":
    main()
