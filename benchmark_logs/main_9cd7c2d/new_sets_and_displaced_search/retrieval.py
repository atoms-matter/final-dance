"""Coarse retrieval of main 9cd7c2d from the serve logs (per-frame debug line): rank of the first candidate near the truth."""
import json, re, glob, csv, os, math, collections
import numpy as np
from pyproj import Transformer, Geod
G = Geod(ellps="WGS84")
RUNS = [("/scratch/yashm.iitp/audit_1121/main_9cd7c2d_full19", "", None), ("/scratch/yashm.iitp/audit_1121/bench_main_1206", "pos__main__", None)]
pat = re.compile(r"^\S+ (\S+?\.png): \{\"coarse\": (.*)$")
ARR = r"(\[\[[^\]]*\](?:, \[[^\]]*\])*\])"
def field(txt, name):
    m = re.search('"%s": ' % name + (ARR if name != "r1_ll" else r"(\[[^\]]*\])"), txt)
    return json.loads(m.group(1)) if m else None
TR = {}
def tr(epsg):
    if epsg not in TR: TR[epsg] = Transformer.from_crs(4326, epsg, always_xy=True)
    return TR[epsg]
out = []
for root, pref, _ in RUNS:
    for cdir in sorted(glob.glob(f"{root}/cases/{pref}*")):
        case = os.path.basename(cdir)[len(pref):]
        if case in ("tuav_test",) and False: pass
        meta = {r["filename"]: r for r in csv.DictReader(open(json.load(open(cdir + "/case.json"))["metadata"]))}
        recs = {}
        for f in glob.glob(f"{root}/results/{os.path.basename(cdir)}/*.log"):
            for l in open(f):
                m = pat.match(l)
                if not m: continue
                k = m.group(1)
                if k not in meta: continue
                c = {n: field(m.group(2), n) for n in ("r1_ll", "sweep", "q1")}
                if c["r1_ll"] and c["sweep"]: recs[k] = c
        if not recs: print("no logs", case); continue
        epsg = None; votes = collections.Counter()
        for k, c in list(recs.items())[:40]:
            t = meta[k]; lat, lon = float(t["lat_gtruth"]), float(t["lon_gtruth"]); z = int((lon + 180) // 6) + 1; b = 32700 if lat < 0 else 32600
            for e in (b + z, b + z - 1, b + z + 1, b + z - 2, b + z + 2):
                x, y = tr(e).transform(c["r1_ll"][1], c["r1_ll"][0])
                if min(math.hypot(x - p[0], y - p[1]) for p in c["sweep"] + (c["q1"] or [])) < 50: votes[e] += 1
        if not votes: print("no zone", case); continue
        epsg = votes.most_common(1)[0][0]; rows = []
        for k, c in recs.items():
            t = meta[k]; lat, lon = float(t["lat_gtruth"]), float(t["lon_gtruth"])
            tx, ty = tr(epsg).transform(lon, lat)
            alt = float(t.get("alt_true") or t["alt"]); fx = float(t["cam_fx"]); W, H = 2 * float(t["cam_cx"]), 2 * float(t["cam_cy"])
            half = 0.5 * alt * min(W, H) / fx            # half the shorter side of the ground footprint
            ranked = c.get("sweep") or []
            d = [math.hypot(px - tx, py - ty) for px, py in ranked]
            q1 = c.get("q1") or []
            dq = [math.hypot(px - tx, py - ty) for px, py in q1]
            hit = next((i + 1 for i, v in enumerate(d) if v <= half), None)
            rows.append(dict(r1=d[0] if d else 1e9, rank=hit, q1=(min(dq) <= half) if dq else False, alt=alt, half=half))
        if not rows: continue
        n = len(rows); f = lambda k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n
        out.append((case, n, f(1), f(5), f(10), f(20), sum(r["q1"] for r in rows) / n, float(np.median([r["r1"] for r in rows])), float(np.median([r["half"] for r in rows]))))
print("| Case | Frames | R@1 | R@5 | R@10 | R@20 | Truth among fine-stage candidates | Median rank-1 error (m) | Median half footprint (m) |")
for o in out: print("| %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.0f | %.0f |" % o)
json.dump(out, open("/scratch/yashm.iitp/audit_1121/bench_main_1206/retrieval.json", "w"))
