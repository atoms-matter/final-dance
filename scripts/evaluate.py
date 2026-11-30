"""Merge runs/match_<matcher>__<retriever>.json -> results/final_table.csv (+ final_table_thr0.csv).

For each query: take the retrieved tile with the most inliers (among Hs passing nadir.geo.homography_ok), push the query centre through H into tile pixels,
convert to lat/lon with the tile bounds, error = WGS84 geodesic to ground truth. Confidence = inliers.
Scoring: the official sigma bands of nadir/scoring.py (IR; accuracy = points / (10 x queries)), --legacy for the old <100 m / 250 / 500 bands (EO queries always use them: no focal length).
Answer only if inliers >= threshold; the threshold maximising the PS score is picked separately for EO and IR.
final_table_thr0.csv is the same with threshold 0 (always answer).
--split spatial: queries are grouped into 500 m x 500 m cells by ground-truth position (per region); whole cells are drawn at
random (fixed seed, separately for EO and IR) until ~30% of the queries are in a calibration set, the rest are the test set.
The threshold is chosen on the calibration set only and the scores are reported on the test set (final_table_spatial*.csv).
--ir-split loro: IR queries ignore --split and are scored leave-one-region-out instead (two folds: thermal_city1 / thermal_village1, threshold
from the other place; final_table_irloro.csv). EO is unchanged.
IR day/night breakdown (written when IR queries are present and --ir-meta exists; <out>_irtod.csv): each IR query is scored with the threshold its
protocol gives it (--ir-split loro: from the other place; --split spatial: from the calib cells, test cells only; otherwise in-sample), then
grouped by day/night (from the scene folder name in the Thermal-UAV metadata, matched on the ground-truth lat/lon) and by region.
pct_lt* = % of all queries answered with error below the limit; availability = fraction answered;
mean_time_s = matching seconds per query (retrieval time not included). No valid H = no answer.
"""
import argparse
import glob
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pandas as pd
from PIL import Image

from nadir import io as nio
from nadir import scoring
from nadir.geo import geodesic_m, homography_ok, meters_per_deg, px_to_latlon

COLS = ["matcher", "retriever", "modality", "n_queries", "best_threshold", "ps_score", "ps_score_per_query", "accuracy",
        "pct_lt100", "pct_lt250", "pct_lt500", "availability", "median_error_m", "mean_time_s"]
COLS_SPATIAL = COLS + ["n_calib", "calib_ps_score_per_query"]  # n_queries = test queries; threshold was picked on the calib ones


def spatial_split(queries, cell_m=500.0, calib_frac=0.3, seed=0):
    """{query id: 'calib' | 'test'}. Cells of cell_m x cell_m (per region, equirectangular around the region's mean latitude)
    are shuffled with a fixed seed and added to calib until it holds >= calib_frac of that modality's queries."""
    rng = np.random.default_rng(seed)
    lat0 = {}
    for v in queries.values():
        lat0.setdefault(v["region"], []).append(v["gt_lat"])
    lat0 = {r: float(np.mean(x)) for r, x in lat0.items()}
    cells = {}  # (modality, region, ix, iy) -> [ids]
    for q, v in queries.items():
        m_lat, m_lon = meters_per_deg(lat0[v["region"]])
        key = (v["modality"], v["region"], int(np.floor(v["gt_lon"] * m_lon / cell_m)), int(np.floor(v["gt_lat"] * m_lat / cell_m)))
        cells.setdefault(key, []).append(q)
    split = {}
    for mod in sorted({k[0] for k in cells}):
        keys = [k for k in sorted(cells) if k[0] == mod]
        n_mod, n_cal = sum(len(cells[k]) for k in keys), 0
        for i in rng.permutation(len(keys)):
            part = "calib" if n_cal < calib_frac * n_mod else "test"
            n_cal += len(cells[keys[i]]) * (part == "calib")
            split.update({q: part for q in cells[keys[i]]})
    return split


def size(path):
    with Image.open(path) as im:
        return im.size


def ir_daynight(queries, meta_path):
    """{IR query id: 'day' | 'night'} from the Thermal-UAV metadata json (image path '..._ortho_day/' or '..._ortho_night/'), matched on GT lat/lon.
    Empty if the file is missing."""
    if not os.path.exists(meta_path):
        return {}
    tod = {(round(r["lat"], 9), round(r["lon"], 9)): "night" if "_night/" in r["name"] else "day" for r in nio.load_json(meta_path)}
    return {q: tod[k] for q, v in queries.items() if v["modality"] == "IR" and (k := (round(v["gt_lat"], 9), round(v["gt_lon"], 9))) in tod}


def per_query(run, queries, tiles, split=None, conf_key="inliers", tod=None):
    rows = []
    for q, entries in run.items():
        if q not in queries:
            continue
        v = queries[q]
        err, conf = np.nan, -1
        w, h = size(v["image"])
        # H must pass the sanity check (nadir.geo.homography_ok) before it can win the max-inliers pick
        valid = [e for e in entries if e["H"] is not None and homography_ok(e["H"], w, h, *size(tiles[e["tile"]]["image"]))]
        if valid:
            e = max(valid, key=lambda e: e["inliers"])
            t = tiles[e["tile"]]
            tw, th = size(t["image"])
            x, y = cv2.perspectiveTransform(np.array([[[w / 2, h / 2]]], np.float64), np.array(e["H"], np.float64))[0, 0]
            lat, lon = px_to_latlon(x, y, t, tw, th)
            err, conf = float(geodesic_m(lat, lon, v["gt_lat"], v["gt_lon"])), float(e[conf_key])
            if not np.isfinite(err):
                err, conf = np.nan, -1
        rows.append(dict(modality=v["modality"], region=v["region"], err=err, conf=conf,
                         sigma=scoring.query_sigma(v) if v["modality"] == "IR" and not scoring.LEGACY else np.nan, time=sum(e["time_s"] for e in entries),
                         split=split[q] if split else None, tod=tod.get(q) if tod else None))
    return pd.DataFrame(rows)


def table_rows(matcher, retriever, df, always_answer, spatial=False, mods=("EO", "IR")):
    rows = []
    for mod in mods:
        d = df[df.modality == mod]
        if d.empty:
            continue
        if spatial:  # threshold from the calib queries, scores on the test queries
            cal, d = d[d.split == "calib"], d[d.split == "test"]
            if d.empty:
                continue
            thr = 0.0 if always_answer else scoring.sweep(cal.err.values, cal.conf.values, cal.sigma.values)[0]
            rows.append(dict(matcher=matcher, retriever=retriever, modality=mod, best_threshold=thr, mean_time_s=d.time.mean(),
                             n_calib=len(cal), calib_ps_score_per_query=scoring.summarize(cal.err.values, cal.conf.values, thr, sigma=cal.sigma.values)["ps_score_per_query"],
                             **scoring.summarize(d.err.values, d.conf.values, thr, sigma=d.sigma.values)))
            continue
        thr = 0.0 if always_answer else scoring.sweep(d.err.values, d.conf.values, d.sigma.values)[0]
        rows.append(dict(matcher=matcher, retriever=retriever, modality=mod, best_threshold=thr,
                         mean_time_s=d.time.mean(), **scoring.summarize(d.err.values, d.conf.values, thr, sigma=d.sigma.values)))
    return rows


def loro_rows(matcher, retriever, df, mods=("EO", "IR")):
    """Leave-one-region-out: for each region, pick the threshold on the queries of all OTHER regions and score this region
    with it. Adds a 'mean' row (plain mean over regions) and a 'pooled' row (all held-out queries together)."""
    rows = []
    for mod in mods:
        d = df[df.modality == mod]
        if d.empty:
            continue
        part = []
        for r in sorted(d.region.unique()):
            train, test = d[d.region != r], d[d.region == r]
            thr = scoring.sweep(train.err.values, train.conf.values, train.sigma.values)[0] if len(train) else 0.0
            part.append(dict(matcher=matcher, retriever=retriever, modality=mod, heldout=r, best_threshold=thr,
                             mean_time_s=test.time.mean(), **scoring.summarize(test.err.values, test.conf.values, thr, sigma=test.sigma.values)))
        t = pd.DataFrame(part)
        num = t.drop(columns=["matcher", "retriever", "modality", "heldout"])
        mean = dict(matcher=matcher, retriever=retriever, modality=mod, heldout="mean", **num.mean().to_dict())
        n = t.n_queries.sum()
        pooled = dict(mean, heldout="pooled", n_queries=n, ps_score=t.ps_score.sum(), ps_score_per_query=t.ps_score.sum() / n,
                      **{c: (t[c] * t.n_queries).sum() / n for c in ("pct_lt100", "pct_lt250", "pct_lt500", "availability", "mean_time_s")})
        rows += part + [mean, pooled]
    return rows


def tod_rows(matcher, retriever, df, protocol):
    """IR day/night breakdown. protocol: 'loro' | 'spatial' | 'insample' (see module docstring). Every IR query gets the threshold of its
    protocol; rows = (region or 'all') x (day / night / all). Queries without a day/night label are left out."""
    d = df[(df.modality == "IR") & df.tod.notna()].copy()
    if d.empty:
        return []
    d["thr"] = 0.0
    if protocol == "loro":
        for r in d.region.unique():
            tr = d[d.region != r]
            d.loc[d.region == r, "thr"] = scoring.sweep(tr.err.values, tr.conf.values, tr.sigma.values)[0] if len(tr) else 0.0
    elif protocol == "spatial":
        cal = d[d.split == "calib"]
        d["thr"] = scoring.sweep(cal.err.values, cal.conf.values, cal.sigma.values)[0]
        d = d[d.split == "test"]
    else:
        d["thr"] = scoring.sweep(d.err.values, d.conf.values, d.sigma.values)[0]
    rows = []
    for reg in ["all"] + sorted(d.region.unique()):
        dr = d if reg == "all" else d[d.region == reg]
        for t in ("day", "night", "all"):
            x = dr if t == "all" else dr[dr.tod == t]
            if len(x):  # conf - thr >= 0 <=> conf >= thr, so per-query thresholds go through summarize unchanged
                rows.append(dict(matcher=matcher, retriever=retriever, protocol=protocol, region=reg, tod=t,
                                 **scoring.summarize(x.err.values, x.conf.values - x.thr.values, 0.0, sigma=x.sigma.values)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--queries", default="benchmark_data/queries.json")
    ap.add_argument("--tiles", default="data/tiles/tiles.json")
    ap.add_argument("--out", default="results/final_table.csv")
    ap.add_argument("--split", choices=["none", "spatial", "loro"], default="none",
                    help="spatial: threshold on calib cells, scores on test cells; loro: also leave-one-region-out (threshold from the other regions)")
    ap.add_argument("--ir-split", choices=["same", "loro"], default="same",
                    help="loro: IR queries are scored leave-one-region-out (thermal_city1 / thermal_village1: threshold from the other place) "
                         "instead of following --split; EO is not affected. Written to <out>_irloro.csv")
    ap.add_argument("--ir-meta", default="data/raw/thermal_uav/metadata/test_Thermal.json",
                    help="Thermal-UAV metadata json, for the IR day/night breakdown (skipped if missing)")
    ap.add_argument("--conf", choices=["inliers", "inlier_ratio", "mconf_mean"], default="inliers",
                    help="accept score the threshold is applied to (the tile with most inliers is still the one used)")
    ap.add_argument("--legacy", action="store_true", help="the old bands (<100 m +8, <=250 +4, <=500 +2, > 500 -4) instead of the official sigma bands (nadir/scoring.py)")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--calib-frac", type=float, default=0.3)
    ap.add_argument("--cell-m", type=float, default=500.0)
    args = ap.parse_args()
    scoring.LEGACY = args.legacy

    queries, tiles = nio.load_queries(args.queries), nio.load_tiles(args.tiles)
    files = sorted(glob.glob(os.path.join(args.runs, "match_*__*.json")))
    if not files:
        sys.exit(f"no match_<matcher>__<retriever>.json files in {args.runs}")
    spatial = args.split == "spatial"
    ir_loro = args.ir_split == "loro"
    eo_ir = ("EO",) if ir_loro else ("EO", "IR")  # modalities that follow --split
    split = spatial_split(queries, args.cell_m, args.calib_frac, args.split_seed) if spatial else None
    if spatial:
        for mod in eo_ir:
            ids = [q for q, v in queries.items() if v["modality"] == mod]
            if ids:
                n_cal = sum(split[q] == "calib" for q in ids)
                print(f"spatial split {mod}: {n_cal} calib / {len(ids) - n_cal} test queries")
    cols = COLS_SPATIAL if spatial else COLS
    best, thr0, loro, irloro, irtod = [], [], [], [], []
    tod = ir_daynight(queries, args.ir_meta)
    if not tod and any(v["modality"] == "IR" for v in queries.values()):
        print(f"note: no day/night breakdown ({args.ir_meta} not found)")
    protocol = "loro" if ir_loro else "spatial" if spatial else "insample"
    for f in files:
        matcher, retriever = re.match(r"match_(.+?)__(.+)\.json$", os.path.basename(f)).groups()
        df = per_query(nio.load_match(f), queries, tiles, split, args.conf, tod)
        if df.empty:
            print(f"skipped {f}: no queries in common with queries.json")
            continue
        best += table_rows(matcher, retriever, df, False, spatial, eo_ir)
        thr0 += table_rows(matcher, retriever, df, True, spatial, eo_ir)
        if args.split == "loro":
            loro += loro_rows(matcher, retriever, df, eo_ir)
        if tod:
            irtod += tod_rows(matcher, retriever, df, protocol)
        if ir_loro:
            irloro += loro_rows(matcher, retriever, df, ("IR",))
            thr0 += table_rows(matcher, retriever, df, True, False, ("IR",))  # no threshold, so nothing to leak: in-sample is fine

    out = args.out.replace(".csv", "_spatial.csv") if spatial else args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    out0 = out.replace(".csv", "_thr0.csv")
    pd.DataFrame(best, columns=cols).to_csv(out, index=False)
    pd.DataFrame(thr0, columns=cols).to_csv(out0, index=False)
    pd.options.display.float_format = "{:.3f}".format
    pd.options.display.width = 250
    where = "TEST cells, threshold from CALIB cells" if spatial else "IN-SAMPLE: threshold tuned on the same queries it is scored on"
    print(f"== best threshold ({where}) ==\n" + pd.DataFrame(best, columns=cols).to_string(index=False))
    print("\n== threshold 0 (always answer) ==\n" + pd.DataFrame(thr0, columns=cols).to_string(index=False))
    cols_l = ["matcher", "retriever", "modality", "heldout", "n_queries", "best_threshold", "ps_score", "ps_score_per_query", "accuracy",
              "pct_lt100", "pct_lt250", "pct_lt500", "availability", "median_error_m", "mean_time_s"]
    for rows, suffix, what in ((loro, "_loro", "LEAVE-ONE-REGION-OUT"), (irloro, "_irloro", "IR LEAVE-ONE-REGION-OUT (city1 / village1)")):
        if rows:
            out_l = out.replace(".csv", suffix + ".csv")
            pd.DataFrame(rows)[cols_l].to_csv(out_l, index=False)
            print(f"\n== {what} (threshold from the other regions; accept score = {args.conf}) ==\n" + pd.DataFrame(rows)[cols_l].to_string(index=False))
            print(f"wrote {out_l}")
    if irtod:
        out_t = out.replace(".csv", "_irtod.csv")
        pd.DataFrame(irtod).to_csv(out_t, index=False)
        print(f"\n== IR DAY / NIGHT (protocol: {protocol}; accept score = {args.conf}) ==\n" + pd.DataFrame(irtod).drop(columns=["matcher", "retriever"]).to_string(index=False))
        print(f"wrote {out_t}")
    print(f"\naccept score = {args.conf}\nwrote {out} and {out0}")


if __name__ == "__main__":
    main()
