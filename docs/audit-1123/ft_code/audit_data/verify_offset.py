"""Verify the dev2 / d1 answer offset: per spatial fold, in the world frame vs the camera frame (rotated by yaw), vs height; and how many of the
arms' changed frames sit near the 1-sigma edge (|err/sigma - 1| < 0.3 in base or arm)."""
import json, math, csv, sys, numpy as np
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data")
from pyproj import Transformer
import importlib.util
spec = importlib.util.spec_from_file_location("L", "/scratch/yashm.iitp/hif_fine_v1/ft_code/audit_data/loss_d12.py")
A = "/scratch/yashm.iitp/audit_1121/"
exec(open("/scratch/yashm.iitp/audit_1121/score.py").read().split("def summary")[0].replace("META = ", "META0 = "), globals()) if False else None
import hashlib
def fold(lat, lon):
    cell = (int(lat * 111.32), int(lon * 111.32 * math.cos(math.radians(27.1))))
    return int(hashlib.sha256(repr(cell).encode()).hexdigest(), 16) % 5
for s, meta, zone in (("dev2", A + "dev2/sets/metadata.csv", 42), ("d1", "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv", 43)):
    M = {r["filename"]: r for r in csv.DictReader(open(meta))}
    R = {json.loads(l)["filename"]: json.loads(l) for l in open(A + "runs/%s_gate20/rows.jsonl" % s)}
    tr = Transformer.from_crs("EPSG:4326", "EPSG:326%d" % zone, always_xy=True)
    W, C, F, H = [], [], [], []
    for f, x in R.items():
        a = ((x.get("debug") or {}).get("fine") or {}).get("answer")
        if x["status"] != "match" or not isinstance(a, dict) or not a.get("ray"):
            continue
        m = M[f]; ax, ay = tr.transform(a["ray"]["lon"], a["ray"]["lat"]); tx, ty = tr.transform(float(m["lon_gtruth"]), float(m["lat_gtruth"]))
        de, dn = ax - tx, ay - ty; th = math.radians(float(m["yaw"]))
        fwd = de * math.sin(th) + dn * math.cos(th); right = de * math.cos(th) - dn * math.sin(th)   # along / across heading
        W.append((de, dn)); C.append((fwd, right)); F.append(fold(float(m["lat_gtruth"]), float(m["lon_gtruth"]))); H.append(float(m["alt"]))
    W, C, F, H = map(np.array, (W, C, F, H))
    lo = H < 1000
    print("## %s answered %d (below 1 km %d)" % (s, len(W), lo.sum()))
    print("   world  frame below 1 km: mean dE %+.1f dN %+.1f | sd %.1f %.1f" % (W[lo, 0].mean(), W[lo, 1].mean(), W[lo, 0].std(), W[lo, 1].std()))
    print("   camera frame below 1 km: mean fwd %+.1f right %+.1f | sd %.1f %.1f" % (C[lo, 0].mean(), C[lo, 1].mean(), C[lo, 0].std(), C[lo, 1].std()))
    for k in range(5):
        sel = lo & (F == k)
        if sel.sum() > 5:
            print("   fold %d n %3d  world dE %+.1f dN %+.1f | camera fwd %+.1f right %+.1f" % (k, sel.sum(), W[sel, 0].mean(), W[sel, 1].mean(), C[sel, 0].mean(), C[sel, 1].mean()))
    for a_, b_ in ((100, 200), (200, 350), (350, 700), (700, 1000), (1000, 1500), (1500, 2100)):
        sel = (H >= a_) & (H < b_)
        if sel.sum() > 5:
            print("   alt %4d-%4d n %3d world dE %+.1f dN %+.1f | camera fwd %+.1f right %+.1f" % (a_, b_, sel.sum(), W[sel, 0].mean(), W[sel, 1].mean(), C[sel, 0].mean(), C[sel, 1].mean()))
    # what removing a constant offset would give (diagnostic only; not allowed under the per-frame rule)
    def sig(m): return math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
    tot0 = tot1 = 0; mu = W[lo].mean(0)
    for f, x in R.items():
        m = M[f]
        if x["status"] != "match" or x.get("err_m") is None:
            continue
        a = x["debug"]["fine"]["answer"]
        if not isinstance(a, dict) or not a.get("ray"):
            continue
        ax, ay = tr.transform(a["ray"]["lon"], a["ray"]["lat"]); tx, ty = tr.transform(float(m["lon_gtruth"]), float(m["lat_gtruth"]))
        e0 = math.hypot(ax - tx, ay - ty); e1 = math.hypot(ax - tx - mu[0], ay - ty - mu[1]) if float(m["alt"]) < 1000 else e0
        p = lambda e: 10 if e <= sig(m) else 6 if e <= 2 * sig(m) else 3 if e <= 4 * sig(m) else 0 if e <= 8 * sig(m) else -20
        tot0 += p(e0); tot1 += p(e1)
    print("   (diagnostic) points from ray answers %d -> %d with the below-1-km mean offset removed: %+.4f accuracy" % (tot0, tot1, (tot1 - tot0) / 5000.0))
