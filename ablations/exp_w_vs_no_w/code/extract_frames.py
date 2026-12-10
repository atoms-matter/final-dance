# Builds results/per_frame_{d1,dev2}.csv from the serve logs in logs/ and the sets' metadata (ground truth, not in this repo).
# Usage: python3 code/extract_frames.py <dir with meta_d1raw.csv and meta_dev2.csv>
#   (the metadata.csv of full_v/eval/sets/d1raw and .../dev2 on PARAM, renamed)
import csv, gzip, json, math, random, re, statistics as st, sys
from collections import Counter
from pathlib import Path


X = Path(__file__).resolve().parent.parent
LOGS, DATA, RES, FIG = X / "logs", Path(sys.argv[1]), X / "results", X / "figures"
SETS = (("d1", "d1raw"), ("dev2", "dev2")); ARMS = ("W", "noW")


def hav(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def pts(e, alt, fx):
    s = math.hypot(8.0, 3.0 * max(alt, 100.0) / fx)
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if e <= k * s:
            return p
    return -20


def boot(d, f=sum, n=5000):
    rng = random.Random(0); m = len(d)
    b = sorted(f([d[rng.randrange(m)] for _ in range(m)]) for _ in range(n))
    return b[int(.025 * n)], b[int(.975 * n) - 1]


def read_arm(arm, s):
    res, tot, co, r1 = {}, {}, {}, {}
    for h in (0, 1):
        for l in gzip.open(LOGS / f"serve_{arm}_{s}_{h}.stdout.gz", "rt"):
            if l.startswith("RESULT,"):
                r = l.strip().split(","); res[r[1]] = r
        for l in gzip.open(LOGS / f"serve_{arm}_{s}_{h}.stderr.gz", "rt"):
            m = re.match(r"\S+ (\S+\.png): completed in ([\d.]+) s", l)
            if m:
                tot[m.group(1)] = float(m.group(2)); continue
            m = re.match(r"\S+ (\S+\.png): \{\"coarse\": \{\"r1_ll\": \[([-\d.]+), ([-\d.]+)\].*?\"t\": \{[^}]*\"total\": ([\d.]+)", l)
            if m:
                r1[m.group(1)] = (float(m.group(2)), float(m.group(3))); co[m.group(1)] = float(m.group(4))
    return res, tot, co, r1


rows = {}
for s, d in SETS:
    meta = {r["filename"]: r for r in csv.DictReader(open(DATA / f"meta_{d}.csv"))}
    arm = {a: read_arm(a, s) for a in ARMS}
    out = []
    for k, m in meta.items():
        alt = float(m["alt_true"]) if m.get("alt_true") else float(m["alt"])
        gt = (float(m["lat_gtruth"]), float(m["lon_gtruth"]))
        row = dict(frame=k, alt_m=round(alt, 1))
        for a in ARMS:
            res, tot, co, r1 = arm[a]
            r = res[k]; p, e = 0, ""
            if r[2] == "match":
                e = hav(float(r[3]), float(r[4]), *gt); p = pts(e, alt, float(m["cam_fx"])); e = round(e, 2)
            row.update({f"{a}_status": r[2], f"{a}_err_m": e, f"{a}_pts": p, f"{a}_time_s": tot.get(k, ""),
                        f"{a}_coarse_s": co.get(k, ""), f"{a}_r1_err_m": round(hav(*r1[k], *gt), 1) if k in r1 else ""})
        out.append(row)
    rows[s] = out
    with open(RES / f"per_frame_{s}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)

print("wrote", ", ".join(f"per_frame_{s}.csv" for s, _ in SETS))
