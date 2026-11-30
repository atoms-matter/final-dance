"""Step 2 scoring (24 Nov): every regime run (runs_regime/rg_*), per regime x arm x level: score and the step-1 loss classes; position split (sg, theta,
bias) on answered frames; site-cluster bootstrap CI of the score (sites = sets). Scoring: sigma from alt_true (the noise-free height above take-off)."""
import csv, glob, json, math, os, re, sys, collections
import numpy as np, rasterio
from pyproj import Transformer
RG = "/scratch/yashm.iitp/hif_fine_v1/regime_1124/"; RR = "/scratch/yashm.iitp/audit_1121/runs_regime/"
info = {s: json.load(open(RG + s + "/info.json")) for s in os.listdir(RG) if os.path.isdir(RG + s)}
meta = {s: {r["filename"]: r for r in csv.DictReader(open(RG + s + "/metadata_L0.csv"))} for s in info}
crs = {}
for s, i in info.items():
    cfg = json.load(open("/scratch/yashm.iitp/full_v/eval/maps/%s/config.json" % i["map"]))
    crs[s] = rasterio.open(cfg["map"]).crs
def sig(m): return math.hypot(8.0, 3.0 * max(float(m["alt_true"]), 100.0) / float(m["cam_fx"]))
def pts(e, s): return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def classify(x, m, tr):
    s = sig(m)
    if x.get("status") == "match" and x.get("err_m") is not None:
        p = pts(float(x["err_m"]), s)
        return p, ("ok" if p == 10 else "position" if p in (6, 3, 0) else "wrong")
    q1 = (x.get("debug", {}).get("coarse") or {}).get("q1") or []
    tx, ty = tr.transform(float(m["lon_gtruth"]), float(m["lat_gtruth"]))
    hit = any(math.hypot(q[0] - tx, q[1] - ty) <= max(2 * s, 160) for q in q1)
    return 0, ("fine/accept miss" if hit else "coarse miss")
runs = collections.defaultdict(dict)
for d in sorted(glob.glob(RR + "rg_*")):
    if "_p" in os.path.basename(d)[-3:] or not os.path.exists(d + "/rows.jsonl"): continue
    m_ = re.match(r"rg_(.+)_(gate20|g20_tiltsel)_(L0|LA|LB)(_clean|_demmm)?$", os.path.basename(d))
    if not m_: continue
    s = next((k for k in info if k[:40] == m_.group(1)), None)
    if s is None: continue
    rows = {}
    for l in open(d + "/rows.jsonl"):
        try: x = json.loads(l); rows[x["filename"]] = x
        except Exception: pass
    skipped = [l.strip() for l in open(d + "/skipped.txt") if l.strip()] if os.path.exists(d + "/skipped.txt") else []
    runs[(m_.group(2), m_.group(3), (m_.group(4) or "").strip("_") or "deg")][s] = (rows, skipped)
REG = ["2-3km hilly", "2-3km flat", "1-2km hilly", "1-2km flat", "<1km flat"]
CL = ["ok", "position", "wrong", "fine/accept miss", "coarse miss"]
print("regime | arm level variant | sites frames | score [site-bootstrap 95 %%] | loss per frame by class: %s | median |err| m answered | skipped (map level missing)" % " / ".join(CL[1:]))
rng = np.random.default_rng(0)
res = {}
for key in sorted(runs):
    for reg in REG:
        per_site = {}; cls = collections.Counter(); loss = collections.Counter(); errs = []; n = 0; skipped = 0
        for s, (rows, sk) in runs[key].items():
            if info[s]["regime"] != reg: continue
            tr = Transformer.from_crs("EPSG:4326", crs[s], always_xy=True); P = []
            for f, x in rows.items():
                m = meta[s].get(f)
                if m is None: continue
                if x.get("status") == "skipped_map": skipped += 1; continue
                p, c = classify(x, m, tr); P.append(p); cls[c] += 1; loss[c] += 10 - p; n += 1
                if x.get("status") == "match" and x.get("err_m") is not None: errs.append(float(x["err_m"]))
            if P: per_site[s] = (sum(P), len(P))
        if not per_site: continue
        tot = sum(a for a, _ in per_site.values()) / (10.0 * sum(b for _, b in per_site.values()))
        ks = list(per_site); bs = []
        for _ in range(2000):
            pick = [ks[i] for i in rng.integers(len(ks), size=len(ks))]
            bs.append(sum(per_site[k][0] for k in pick) / (10.0 * sum(per_site[k][1] for k in pick)))
        res[(reg,) + key] = (tot, {k: v for k, v in per_site.items()})
        print("%-12s | %-11s %s %-5s | %d %4d | %.3f [%.3f, %.3f] | %s | %5.1f | %d" % (reg, key[0], key[1], key[2], len(per_site), n, tot, np.percentile(bs, 2.5), np.percentile(bs, 97.5),
              " / ".join("%.3f" % (loss[c] / (10.0 * n)) for c in CL[1:]), np.median(errs) if errs else float("nan"), skipped))
# paired tiltsel vs gate20 at LA / LB (descriptive), and per-site scores at L0 (deg)
print("\nper site, g20_tiltsel L0 deg (map | score | answered):")
for s in sorted(info, key=lambda k: REG.index(info[k]["regime"])):
    r = runs.get(("g20_tiltsel", "L0", "deg"), {}).get(s)
    if not r: continue
    tr = Transformer.from_crs("EPSG:4326", crs[s], always_xy=True)
    P = [classify(x, meta[s][f], tr)[0] for f, x in r[0].items() if f in meta[s] and x.get("status") != "skipped_map"]
    if not P: continue
    cfg = json.load(open("/scratch/yashm.iitp/full_v/eval/maps/%s/config.json" % info[s]["map"])); mp = rasterio.open(cfg["map"])
    print("   %-12s %-52s map %4.1f m | %.3f | answered %d/%d" % (info[s]["regime"], s[:52], mp.res[0], sum(P) / (10.0 * len(P)), sum(1 for x in r[0].values() if x.get("status") == "match"), len(P)) + " | skipped (map level) %d" % sum(1 for x in r[0].values() if x.get("status") == "skipped_map"))
