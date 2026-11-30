"""Adaptive candidates: a query whose best top-5 candidate has fewer inliers than the threshold also gets RRF ranks 6-20 matched.
  select  run.json -> list of the triggered queries (best valid-homography inliers over the saved candidates < --thr; the scorer's own validity check)
  merge   run.json extra.json -> run with the extra candidates appended per triggered query (evaluate.py then takes the best overall; its time is the sum)
Nothing here looks at anything but the matcher's own inlier counts.

  python scripts/adaptive_candidates.py select runs/match_x.json --queries Q --tiles T --thr 30 --out runs/adaptive_x_queries.json
  python scripts/adaptive_candidates.py merge runs/match_x.json runs/match_x_extra.json --out runs/match_x_adaptive.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from nadir import io as nio
from nadir.geo import homography_ok


def best_inliers(entries, qimg, tiles):
    w, h = ev.size(qimg)
    v = [e["inliers"] for e in entries if e["H"] is not None and homography_ok(e["H"], w, h, *ev.size(tiles[e["tile"]]["image"]))]
    return max(v) if v else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("run")
    s.add_argument("--queries", required=True)
    s.add_argument("--tiles", required=True, nargs="+", help="tiles.json of the crops (several: the union)")
    s.add_argument("--thr", type=float, default=30)
    s.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("run")
    m.add_argument("extra", nargs="+", help="extra match runs (fallback ranks 6-20, centre fallback): their candidates are appended in this order")
    m.add_argument("--out", required=True)
    m.add_argument("--accept-thr", type=float, default=0, help="a fallback candidate with fewer inliers is kept for its time but cannot win (H = None, rejected = true)")
    a = ap.parse_args()
    if a.cmd == "select":
        run, queries = nio.load_json(a.run), nio.load_queries(a.queries)
        tiles = {k: v for f in a.tiles for k, v in nio.load_tiles(f).items()}
        trig = [q for q, e in run.items() if best_inliers(e, queries[q]["image"], tiles) < a.thr]
        nio.save_json(trig, a.out)
        print(f"{len(trig)} of {len(run)} queries triggered (best inliers < {a.thr:g}) -> {a.out}")
    else:
        run, extras = nio.load_json(a.run), [nio.load_json(f) for f in a.extra]
        rej = lambda e: dict(e, H=None, rejected=True) if e["inliers"] < a.accept_thr else e
        out = {q: e + [rej(x) for ex in extras for x in ex.get(q, [])] for q, e in run.items()}
        nio.save_json(out, a.out)
        print(f"{[len(ex) for ex in extras]} queries extended -> {a.out}")


if __name__ == "__main__":
    main()
