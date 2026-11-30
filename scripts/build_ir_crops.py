"""Candidate crops for the fine matcher: for the top --topk tiles of a retrieval json, cut a --size-m square around the tile centre from ref.tif at
--gsd m/px (default 800 m at 0.5 m/px = 1600 px: holds the ground truth whenever the retrieved centre is within 300 m). Each PNG is cut once
(tiles that share an image, e.g. the two regions, share the crop); existing PNGs are kept. Writes <out-dir>/tiles.json (ids c_<tile id>, bounds of the
crop, size_m) and <out-dir>/retrieval.json (the retrieval json restricted to the top-k, tile ids renamed), for match_edm.py / match_minima.py
--tiles/--retrieval. The queries at the same gsd are data/ir_gsd0p5/queries.json (scripts/build_ir_small_gsd.py).

  python scripts/build_ir_crops.py --retrieval runs/retrieval_fuse_rrf_t256.json --tiles data/tiles_ir_256/tiles.json --out-dir data/ir_crop800
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2

from nadir import io as nio
from nadir import thermal
from nadir.geo import offset_latlon


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval", required=True)
    ap.add_argument("--tiles", default="data/tiles_ir_256/tiles.json")
    ap.add_argument("--root", default="data/raw/thermal_uav")
    ap.add_argument("--topk", type=int, default=5, help="crops up to this rank (1-based, inclusive)")
    ap.add_argument("--skip", type=int, default=0, help="first rank NOT skipped minus 1: --skip 5 --topk 20 = ranks 6-20")
    ap.add_argument("--only", help="json (list or dict) of query ids: only these queries")
    ap.add_argument("--size-m", type=float, default=800)
    ap.add_argument("--gsd", type=float, default=0.5)
    ap.add_argument("--out-dir", default="data/ir_crop800")
    ap.add_argument("--pool", help="directory whose tiles/ holds the PNGs (default <out-dir>): several runs share one pool, each crop is cut once")
    args = ap.parse_args()
    tiles, ret = nio.load_tiles(args.tiles), nio.load_json(args.retrieval)
    pool = args.pool or args.out_dir
    os.makedirs(os.path.join(pool, "tiles"), exist_ok=True)
    m = thermal.ThermalMap(args.root)
    new_tiles, new_ret, done = {}, {}, {}
    only = set(nio.load_json(args.only)) if args.only else None
    for q, cands in ret.items():
        if only is not None and q not in only:
            continue
        new_ret[q] = []
        for c in cands[args.skip:args.topk]:
            t = tiles[c["tile"]]
            path = os.path.join(pool, "tiles", f"{Path(t['image']).stem}.png")
            lat, lon = (t["lat_min"] + t["lat_max"]) / 2, (t["lon_min"] + t["lon_max"]) / 2
            if path not in done:
                done[path] = True
                if not os.path.exists(path):
                    cv2.imwrite(path, cv2.cvtColor(m.crop(lat, lon, args.size_m, args.size_m, args.gsd), cv2.COLOR_RGB2BGR))
                if len(done) % 100 == 0:
                    print(f"{len(done)} crops", flush=True)
            la0, lo0 = offset_latlon(lat, lon, -args.size_m / 2, -args.size_m / 2)
            la1, lo1 = offset_latlon(lat, lon, args.size_m / 2, args.size_m / 2)
            new_tiles[f"c_{c['tile']}"] = dict(image=path, region=t["region"], lat_min=float(la0), lat_max=float(la1),
                                               lon_min=float(lo0), lon_max=float(lo1), size_m=args.size_m)
            new_ret[q].append(dict(c, tile=f"c_{c['tile']}"))
    nio.save_json(new_tiles, os.path.join(args.out_dir, "tiles.json"))
    nio.save_json(new_ret, os.path.join(args.out_dir, "retrieval.json"))
    print(f"{len(done)} crops, {len(new_tiles)} tile entries, {len(new_ret)} queries in {args.out_dir}")


if __name__ == "__main__":
    main()
