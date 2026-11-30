"""ONLY VALID FOR THE SAME AIRFRAME AND CAMERA INSTALLATION AS THE TEST (organiser question; a constant fitted on d1 cost -0.135 on dev2).
Fits the engine fine_over boresight_deg on a DEV set run (rows.jsonl with truth), with 5-fold spatial CV; put all_fit into the arm.
Mount-angle (boresight) spatial CV on a run's rows (replay). The engine's boresight_deg [along, cross] (ps convention: az = yaw + 180):
da = -h tan(a), dc = -h tan(c), dE = da sin az + dc cos az, dN = da cos az - dc sin az. Fit on 4 of 5 spatial folds by grid search (points),
score the 5th. yaw includes the WMM declination when the run used it (DECL=1). Usage: python bs_cv.py rows.jsonl [DECL]"""
import json, math, csv, hashlib, sys, os  # noqa
M = {r["filename"]: r for r in csv.DictReader(open(os.environ.get("DEV_META", "/home/obliviontrek/Desktop/newdev_2026-11-18/meta/metadata.csv")))}
DECL = len(sys.argv) > 2 and sys.argv[2] == "1"
if DECL:
    from pygeomag import GeoMag
    g = GeoMag(coefficients_file=os.path.join("wmm", "WMM_2025.COF"))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def fold(f):
    m = M[f]; c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1)))); return int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5
R = [json.loads(l) for l in open(sys.argv[1])]
X = []
for r in R:
    f = r["filename"]; m = M[f]; s = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
    fd = r["debug"].get("fine") or {}; a = fd.get("answer") if isinstance(fd.get("answer"), dict) else None
    yaw = float(m["yaw"]) + (g.calculate(glat=float(m["lat_sc"]), glon=float(m["lon_sc"]), alt=0.2, time=2025.0, allow_date_outside_lifespan=True).d if DECL else 0.0)
    ll = (r.get("lat"), r.get("lon")) if r.get("lat") is not None else ((a["ray"]["lat"], a["ray"]["lon"]) if a and "ray" in a else None)
    X.append(dict(f=f, k=fold(f), p0=r["points"], ok=r["status"] == "match" and a is not None and "ray" in a, h=float(m["alt"]), az=math.radians((yaw + 180) % 360),
                  la=a["ray"]["lat"] if a and "ray" in a else 0, lo=a["ray"]["lon"] if a and "ray" in a else 0, tl=float(m["lat_gtruth"]), tn=float(m["lon_gtruth"]), s=s))
def score(x, b):
    if not x["ok"]: return x["p0"]
    da, dc = -x["h"] * math.tan(math.radians(b[0])), -x["h"] * math.tan(math.radians(b[1]))
    dE = da * math.sin(x["az"]) + dc * math.cos(x["az"]); dN = da * math.cos(x["az"]) - dc * math.sin(x["az"])
    la = x["la"] + dN / 111320; lo = x["lo"] + dE / (111320 * math.cos(math.radians(x["la"])))
    return pts(math.hypot((la - x["tl"]) * 111320, (lo - x["tn"]) * 111320 * math.cos(math.radians(x["tl"]))), x["s"])
grid = [(a / 100, c / 100) for a in range(-120, 41, 5) for c in range(-120, 41, 5)]
tot0 = sum(score(x, (0, 0)) for x in X); totcv = 0; fits = []
for k in range(5):
    tr = [x for x in X if x["k"] != k]; te = [x for x in X if x["k"] == k]
    b = max(grid, key=lambda b: sum(score(x, b) for x in tr)); fits.append(b)
    totcv += sum(score(x, b) for x in te)
ball = max(grid, key=lambda b: sum(score(x, b) for x in X))
print(json.dumps(dict(rows=sys.argv[1], decl=DECL, base=tot0 / 5000, cv=totcv / 5000, cv_gain=(totcv - tot0) / 5000, fold_fits=fits, all_fit=ball, all_fit_acc=sum(score(x, ball) for x in X) / 5000)))
