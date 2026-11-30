"""Check tiles.json / retrieval_*.json / match_*.json (and queries.json) against the formats in nadir/io.py.

  python scripts/validate_outputs.py data/tiles/tiles.json
  python scripts/validate_outputs.py runs/retrieval_dinov2.json --tiles data/tiles/tiles.json --queries benchmark_data/queries.json
  python scripts/validate_outputs.py runs/match_lightglue__dinov2.json --tiles ... --queries ... [--retrieval runs/retrieval_dinov2.json]

IR works the same way (modality-agnostic format). When --queries holds only IR queries (e.g. benchmark_data/queries_ir_small.json) the file
must cover exactly those ids: missing or extra ids are errors (--allow-partial turns missing ids back into a warning).
Kind is guessed from the file name (tiles / queries / retrieval_ / match_) or given with --kind.
Checks: required keys & types, top-k length and best-first ordering, H is 3x3 finite or null, tile/query ids exist,
retrieved tiles are in the query's region (when --queries given), image files exist. Exit code 1 if any error.
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nadir import io as nio

errs, warns = [], []
num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def E(msg):
    errs.append(msg)


def check_tiles(tiles):
    for k, t in tiles.items():
        miss = [x for x in nio.T_KEYS if x not in t]
        if miss:
            E(f"tile {k}: missing {miss}"); continue
        if not isinstance(t["image"], str) or not isinstance(t["region"], str):
            E(f"tile {k}: image/region must be str")
        for x in ("lat_min", "lat_max", "lon_min", "lon_max"):
            if not num(t[x]): E(f"tile {k}: {x} must be a finite number")
        if num(t["lat_min"]) and num(t["lat_max"]) and t["lat_min"] >= t["lat_max"]: E(f"tile {k}: lat_min >= lat_max")
        if num(t["lon_min"]) and num(t["lon_max"]) and t["lon_min"] >= t["lon_max"]: E(f"tile {k}: lon_min >= lon_max")
        if isinstance(t["image"], str) and not os.path.exists(t["image"]): E(f"tile {k}: image file not found: {t['image']}")


def check_queries(q):
    for k, v in q.items():
        miss = [x for x in nio.Q_KEYS if x not in v]
        if miss: E(f"query {k}: missing {miss}"); continue
        if v["modality"] not in ("EO", "IR"): E(f"query {k}: modality {v['modality']!r}")
        for x in ("gt_lat", "gt_lon", "prior_lat", "prior_lon", "altitude_m", "gsd_m"):
            if not num(v[x]): E(f"query {k}: {x} must be a finite number")
        if v["heading_deg"] is not None and not num(v["heading_deg"]): E(f"query {k}: heading_deg must be number or null")
        if not os.path.exists(v["image"]): E(f"query {k}: image file not found: {v['image']}")


def check_ids(run, tiles, queries, what, exact=False):
    for q, lst in run.items():
        if queries is not None and q not in queries: E(f"{what} {q}: unknown query id")
        if not isinstance(lst, list): E(f"{what} {q}: value must be a list"); continue
        for e in lst:
            if not isinstance(e, dict) or "tile" not in e: continue
            if tiles is not None and e["tile"] not in tiles: E(f"{what} {q}: tile {e['tile']} not in tiles.json")
            elif tiles is not None and queries is not None and q in queries and tiles[e["tile"]]["region"] != queries[q]["region"]:
                E(f"{what} {q}: tile {e['tile']} is in region {tiles[e['tile']]['region']}, query is in {queries[q]['region']}")
    if queries is not None:
        miss = [q for q in queries if q not in run]
        if miss and exact: E(f"{what}: {len(miss)} of {len(queries)} query ids have no entry (e.g. {miss[:3]})")
        elif miss: warns.append(f"{len(miss)} of {len(queries)} queries have no entry (e.g. {miss[:3]}) - fine for partial/oracle runs")


def check_retrieval(r, topk):
    for q, lst in r.items():
        if not isinstance(lst, list): E(f"retrieval {q}: not a list"); continue
        if len(lst) > topk: E(f"retrieval {q}: {len(lst)} entries > top-k {topk}")
        tl = [e.get("tile") for e in lst]
        if len(set(tl)) != len(tl): E(f"retrieval {q}: duplicate tiles")
        sc = []
        for e in lst:
            if set(e) < {"tile", "score"} or not isinstance(e.get("tile"), str) or not num(e.get("score")):
                E(f"retrieval {q}: entries need str 'tile' and numeric 'score', got {e}"); break
            sc.append(e["score"])
        if sc != sorted(sc, reverse=True): E(f"retrieval {q}: not sorted best (highest score) first")


def check_match(m, ret):
    for q, lst in m.items():
        if not isinstance(lst, list): E(f"match {q}: not a list"); continue
        for e in lst:
            miss = [k for k in ("tile", "inliers", "inlier_ratio", "H", "time_s") if k not in e]
            if miss: E(f"match {q}: entry missing {miss}"); continue
            if not isinstance(e["inliers"], int) or isinstance(e["inliers"], bool) or e["inliers"] < 0: E(f"match {q}/{e['tile']}: inliers must be int >= 0")
            if not num(e["inlier_ratio"]) or not 0 <= e["inlier_ratio"] <= 1.0000001: E(f"match {q}/{e['tile']}: inlier_ratio must be in [0,1]")
            if not num(e["time_s"]) or e["time_s"] < 0: E(f"match {q}/{e['tile']}: time_s must be a number >= 0")
            for k in ("mconf_mean", "mconf_median"):  # optional extras (match_edm.py)
                if k in e and not num(e[k]): E(f"match {q}/{e['tile']}: {k} must be a finite number")
            H = e["H"]
            if H is not None and not (isinstance(H, list) and len(H) == 3 and all(isinstance(r, list) and len(r) == 3 and all(num(x) for x in r) for r in H)):
                E(f"match {q}/{e['tile']}: H must be 3x3 finite numbers or null")
        if ret is not None and q in ret:
            want, got = [e["tile"] for e in ret[q]], [e.get("tile") for e in lst]
            if got != want[:len(got)] and sorted(want) != sorted(got): E(f"match {q}: tiles {got} differ from retrieved {want}")  # top-k of the retrieval is fine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--kind", choices=["tiles", "queries", "retrieval", "match"])
    ap.add_argument("--tiles"); ap.add_argument("--queries")
    ap.add_argument("--retrieval", help="(match files) retrieval json the matches should cover, one entry per retrieved tile")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--allow-partial", action="store_true", help="IR queries: do not require every query id to be present")
    a = ap.parse_args()
    b = os.path.basename(a.file)
    kind = a.kind or ("tiles" if "tiles" in b else "queries" if "queries" in b else "retrieval" if b.startswith("retrieval_") else "match" if b.startswith("match_") else None)
    if kind is None: sys.exit("cannot guess kind from file name; pass --kind")
    data = nio.load_json(a.file)
    if not isinstance(data, dict): sys.exit("top level must be a JSON object")
    tiles = nio.load_json(a.tiles) if a.tiles else None
    queries = nio.load_json(a.queries) if a.queries else None
    if kind == "tiles": check_tiles(data)
    elif kind == "queries": check_queries(data)
    else:
        if tiles is None: warns.append("no --tiles given: tile ids not checked")
        if queries is None: warns.append("no --queries given: query ids / regions not checked")
        ir_only = queries is not None and bool(queries) and all(v.get("modality") == "IR" for v in queries.values())
        if ir_only: print(f"IR queries ({len(queries)}): {'partial runs allowed' if a.allow_partial else 'run must cover exactly these ids'}")
        check_ids(data, tiles, queries, kind, exact=ir_only and not a.allow_partial)
        if kind == "retrieval": check_retrieval(data, a.topk)
        else: check_match(data, nio.load_json(a.retrieval) if a.retrieval else None)
    for w in warns: print("WARN ", w)
    for e in errs[:50]: print("ERROR", e)
    if len(errs) > 50: print(f"... and {len(errs) - 50} more errors")
    print(f"{'FAIL' if errs else 'OK'}: {a.file} ({kind}, {len(data)} entries, {len(errs)} errors, {len(warns)} warnings)")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
