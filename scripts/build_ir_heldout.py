"""Held-out IR query set: 200 queries from queries_ir.json (the whole Thermal-UAV test split, 1 m/px) that are NOT in queries_ir_small.json and whose
prior point lies on the reference map. (A 5 km DISC around the prior never fits: the map is 12.4 x 8.5 km, so no query, small set included, qualifies.)
Same sampling as the small set (equal quota per region, equal-width altitude bins round-robin, make_small) with another seed.
Writes benchmark_data/queries_ir_heldout.json; the images are the ones in benchmark_data/queries_ir/ already.

  python scripts/build_ir_heldout.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from build_queries_visloc import make_small
from nadir import io as nio
from nadir import thermal


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/thermal_uav")
    ap.add_argument("--all", default="benchmark_data/queries_ir.json")
    ap.add_argument("--small", default="benchmark_data/queries_ir_small.json")
    ap.add_argument("--out", default="benchmark_data/queries_ir_heldout.json")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    m = thermal.ThermalMap(args.root)
    allq, small = nio.load_queries(args.all), nio.load_queries(args.small)
    pool = {q: v for q, v in allq.items() if q not in small and m.lat_min <= v["prior_lat"] <= m.lat_max and m.lon_min <= v["prior_lon"] <= m.lon_max}
    held = make_small(pool, args.n, np.random.default_rng(args.seed))
    assert not set(held) & set(small)
    nio.save_json(held, args.out)
    for r in sorted({v["region"] for v in held.values()}):
        print(r, "pool", sum(v["region"] == r for v in pool.values()), "held-out", sum(v["region"] == r for v in held.values()))
    print(f"{len(held)} queries -> {args.out}")


if __name__ == "__main__":
    main()
