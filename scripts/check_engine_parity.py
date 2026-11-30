"""The engine's retrieval against the batch pipeline's saved G-flat top-20 lists (same queries, same tiles compared by image stem, since the two regions of the dev set number
their tiles differently), and its preprocessed queries against the saved PNGs.
  python scripts/check_engine_parity.py --reference data/ir_reference --input data/ir_e2e --mode prior [--n 12]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from nadir import io as nio
from nadir.ir_engine import Engine
from nadir.run import read_manifest

SAVED = {"small": "data/ir_gsd0p5/queries.json", "heldout": "data/ir_heldout_gsd0p5/queries.json"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--mode", choices=["prior", "noprior"], required=True)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    rows = read_manifest(a.input)
    gt = nio.load_json(Path(a.input) / "gt.json")
    eng = Engine(a.reference, {"whole_map": a.mode == "noprior"})
    print(f"startup {eng.startup_s:.1f} s")
    tiles256 = nio.load_tiles("data/tiles_ir_256/tiles.json")
    stem = lambda tid: Path(tiles256[tid]["image"]).stem
    rows = rows[: a.n // 2] + rows[len(rows) // 2: len(rows) // 2 + a.n // 2]  # both query files
    res = []
    for r in rows:
        src = gt[r["name"]]["source"].removeprefix("queries_ir_")
        saved = nio.load_json(f"runs/retrieval_gflat_{src}_{a.mode}.json")[r["name"]]
        want = [stem(e["tile"]) for e in saved]
        q1, q05 = eng.query_images(r)
        ref1 = cv2.imread(nio.load_queries(f"benchmark_data/queries_ir_{src}.json")[r["name"]]["image"], cv2.IMREAD_GRAYSCALE)
        ref05 = cv2.imread(nio.load_queries(SAVED[src])[r["name"]]["image"], cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter()
        top, _ = eng.retrieve(q1, r)
        dt = time.perf_counter() - t0
        got = [eng.T.stem.values[i] for i in top]
        res.append(dict(name=r["name"], img1_equal=bool(ref1.shape == q1.shape and (ref1 == q1).all()), img05_equal=bool(ref05.shape == q05.shape and (ref05 == q05).all()),
                        top20_same_list=got == want, top20_same_set=set(got) == set(want), top5_same_set=set(got[:5]) == set(want[:5]), top1_same=got[0] == want[0], retrieval_s=dt))
        print({k: v for k, v in res[-1].items()}, flush=True)
    n = len(res)
    print({k: f"{sum(x[k] for x in res)}/{n}" for k in ("img1_equal", "img05_equal", "top20_same_list", "top20_same_set", "top5_same_set", "top1_same")},
          f"retrieval mean {np.mean([x['retrieval_s'] for x in res]):.2f} s")


if __name__ == "__main__":
    main()
