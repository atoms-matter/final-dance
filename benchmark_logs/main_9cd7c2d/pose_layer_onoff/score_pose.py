import json, glob, os, csv, math, collections
import numpy as np
R = "/scratch/yashm.iitp/audit_1121/pose_ablation_1206"
def load(name):
    rows = {}
    for f in glob.glob(f"{R}/results/{name}/*.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[r["key"]] = r
    return rows
cases = sorted({d.split("__", 1)[1] for d in os.listdir(R + "/cases")})
fam = lambda c: "P4" if c == "P4" else "Thermal-UAV" if c == "tuav_test" else "HyTES"
meta = {}
for c in cases:
    m = json.load(open(f"{R}/cases/full__{c}/case.json"))["metadata"]
    meta[c] = {r["filename"]: r for r in csv.DictReader(open(m))}
def block(c, r):
    lat, lon = float(r["lat_gtruth"]), float(r["lon_gtruth"]); n = math.floor(lat * 111.2)
    return (c, n, math.floor(lon * 111.2 * math.cos(math.radians((n + .5) / 111.2))))
out = []
for arm, label in (("nodem", "DEM"), ("imu", "image-tilt blend"), ("band4", "pooled tilt weight")):
    for f in ("HyTES", "P4", "Thermal-UAV"):
        d = []; g = []; wr = [0, 0]; n = 0; miss = 0; sites = collections.Counter()
        for c in [c for c in cases if fam(c) == f]:
            if not os.path.isdir(f"{R}/cases/{arm}__{c}"): continue
            F, A = load(f"full__{c}"), load(f"{arm}__{c}")
            keys = open(f"{R}/cases/full__{c}/keys").read().split()
            for k in keys:
                if k not in F or k not in A: miss += 1; continue
                d.append(F[k]["points"] - A[k]["points"]); g.append(block(c, meta[c][k]))
                wr[0] += A[k]["points"] == -20; wr[1] += F[k]["points"] == -20
                sites[c] += F[k]["points"] - A[k]["points"]
        if not d: continue
        d = np.array(d); bl = collections.defaultdict(list)
        for x, k in zip(d, g): bl[k].append(x)
        t = np.array([sum(v) for v in bl.values()]); cn = np.array([len(v) for v in bl.values()])
        s = np.random.default_rng(1206).integers(len(t), size=(5000, len(t)))
        lo, hi = np.quantile(t[s].sum(1) / cn[s].sum(1) / 10, [.025, .975])
        print("%-20s %-12s n %4d (missing %d) gain %+.4f [%+.4f, %+.4f] %d blocks | better %d worse %d | wrong without %d -> with %d | sites up/down %d/%d" % (
            label, f, len(d), miss, d.mean() / 10, lo, hi, len(t), (d > 0).sum(), (d < 0).sum(), wr[0], wr[1], sum(v > 0 for v in sites.values()), sum(v < 0 for v in sites.values())))
        out.append(dict(part=label, set=f, n=len(d), gain=d.mean() / 10, lo=lo, hi=hi, wrong_without=wr[0], wrong_with=wr[1], missing=miss))
json.dump(out, open(R + "/pose_gains.json", "w"), indent=1)
for c in cases:
    F = load(f"full__{c}")
    if F: print("  full %-50s n %4d score %.4f" % (c[:50], len(F), sum(r["points"] for r in F.values()) / 10 / len(F)))
