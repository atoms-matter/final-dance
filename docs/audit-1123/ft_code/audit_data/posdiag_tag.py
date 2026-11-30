"""Plan item 1 (23 Nov): where does the current best's POSITION loss come from? CPU replay of the logged answers (no rerun, nothing tuned).
Answer = ray position = G + O: G = where the image centre lands on the map (from the match / homography), O = the camera-to-ground-centre offset
(height x tan(tilt), in the tilt direction; the tilt comes from metadata attitude refined by the image-tilt layer).
Per answered frame (truth T):
  err = P - T;  needed offset O* = T - G;  offset error dO = O - O* = err.
  along / across: err projected on O's direction (height or tilt-magnitude error -> along; heading / tilt-direction error -> across).
  implied attitude error (deg) = atan(|err| / h): what the error would be if all of it came from the attitude.
Decomposition over frames: E|err - bias|^2 = sg^2 + (theta h)^2, a least-squares fit of the squared error on h^2.
  sg is the part independent of height (map / homography / label), theta the part that grows with height (attitude). The constant bias vector per band
  is reported separately.
Counterfactual scores (DIAGNOSTIC ONLY, not adoptable; a per-frame-legal version needs its own test):
  (a) ray_given: no height-match term;  (b) pnp: the PnP position;  (c) bias removed per band (cross-frame: forbidden for the product);
  (d) attitude oracle: O replaced by O* scaled to the logged |O| ... (= G only error) is not identifiable; instead (d) 'centre': P = G (no offset at all);
  (e) 'theta removed': err shrunk by the fitted height-proportional part (upper bound of a perfect-attitude fix).
Score: points from err / sigma (10 / 6 / 3 / 0 within 1 / 2 / 4 / 8 sigma, -20 beyond), as score.py."""
import csv, json, math, sys, collections
import numpy as np
from pyproj import Transformer
A = "/scratch/yashm.iitp/audit_1121/"
META = {"d1": "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv", "dev2": A + "dev2/sets/metadata.csv"}
ZONE = {"d1": 32643, "dev2": 32642}
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]


def band(h):
    for a, b in BANDS:
        if a <= h < b:
            return "%d-%d" % (a, b)


def sig(m):
    return math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))


def pts(e, s):
    return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20


for S in sys.argv[1:]:
    M = {r["filename"]: r for r in csv.DictReader(open(META[S]))}
    R = [json.loads(l) for l in open(A + "runs/%s_%s/rows.jsonl" % (S, __import__("os").environ.get("TAG", "gate20")))]
    tr = Transformer.from_crs("EPSG:4326", "EPSG:%d" % ZONE[S], always_xy=True)
    xy = lambda lat, lon: np.array(tr.transform(lon, lat))
    F = []
    for r in R:
        m = M.get(r["filename"])
        a = (r.get("debug", {}).get("fine") or {}).get("answer")
        if r["status"] != "match" or not isinstance(a, dict) or not a.get("ray"):
            F.append(dict(f=r["filename"], h=float(m["alt"]), s=sig(m), ans=False)); continue
        T = xy(float(m["lat_gtruth"]), float(m["lon_gtruth"])); P = xy(a["ray"]["lat"], a["ray"]["lon"]); G = xy(a["ray"]["ground_lat"], a["ray"]["ground_lon"])
        O = P - G; err = P - T
        u = O / (np.linalg.norm(O) + 1e-9)
        x = dict(f=r["filename"], h=float(m["alt"]), s=sig(m), ans=True, err=err, O=O, along=float(err @ u), across=float(err[0] * -u[1] + err[1] * u[0]),
                 tilt=a.get("tilt_deg"), meta_tilt=math.degrees(math.acos(max(-1, min(1, math.cos(math.radians(float(m["pitch"]))) * math.cos(math.radians(float(m["roll"]))))))),
                 itilt=(a.get("height_notes") or {}).get("image_tilt_used"), hm=a.get("height_match") or {})
        x["P_given"] = xy(x["hm"]["ray_given"]["lat"], x["hm"]["ray_given"]["lon"]) - T if x["hm"].get("ray_given") else None
        x["P_pnp"] = xy(a["pnp"]["lat"], a["pnp"]["lon"]) - T if isinstance(a.get("pnp"), dict) and a["pnp"].get("lat") else None
        x["P_G"] = G - T
        F.append(x)
    print("\n================ %s: %d frames, %d answered" % (S, len(F), sum(f["ans"] for f in F)))
    print("%-10s %4s | |err| med | |offset| med | along med | across med | tilt used / meta (deg, med) | implied attitude err (deg, med)" % ("band", "n"))
    fit = {}
    for b in ["%d-%d" % x for x in BANDS] + ["ALL"]:
        X = [f for f in F if f["ans"] and (b == "ALL" or band(f["h"]) == b)]
        if not X:
            continue
        e = np.array([np.linalg.norm(f["err"]) for f in X]); o = np.array([np.linalg.norm(f["O"]) for f in X]); h = np.array([f["h"] for f in X])
        print("%-10s %4d | %8.1f | %12.1f | %9.1f | %10.1f | %5.1f / %5.1f | %6.2f" % (b, len(X), np.median(e), np.median(o), np.median(np.abs([f["along"] for f in X])),
              np.median(np.abs([f["across"] for f in X])), np.median([f["tilt"] for f in X if f["tilt"] is not None]), np.median([f["meta_tilt"] for f in X]),
              np.median(np.degrees(np.arctan(e / h)))))
    # height-independent vs height-proportional parts (bias removed per band first)
    X = [f for f in F if f["ans"]]
    bias = {}
    for b in ["%d-%d" % x for x in BANDS]:
        V = np.array([f["err"] for f in X if band(f["h"]) == b])
        if len(V):
            bias[b] = V.mean(0)
    e2 = np.array([np.sum((f["err"] - bias[band(f["h"])]) ** 2) for f in X]); h2 = np.array([f["h"] ** 2 for f in X])
    Am = np.c_[np.ones_like(h2), h2]; (c0, c1), *_ = np.linalg.lstsq(Am, e2, rcond=None)
    c0, c1 = max(c0, 0), max(c1, 0)
    print("fit E|err - band bias|^2 = sg^2 + (theta h)^2: sg = %.1f m (height-independent: map / homography / label), theta = %.3f deg (grows with height: attitude)"
          % (math.sqrt(c0), math.degrees(math.sqrt(c1))))
    for b, v in bias.items():
        print("   band bias %-10s dE %+6.1f dN %+6.1f m (|%.1f|)" % (b, v[0], v[1], np.linalg.norm(v)))

    def score(get):
        tot = 0; byb = collections.Counter(); nb = collections.Counter()
        for f in F:
            p = 0 if not f["ans"] else (lambda v: 0 if v is None else pts(float(np.linalg.norm(v)), f["s"]))(get(f))
            tot += p; byb[band(f["h"])] += p; nb[band(f["h"])] += 1
        return tot / (10.0 * len(F)), {b: round(byb[b] / (10.0 * nb[b]), 3) for b in nb}
    base, bb = score(lambda f: f["err"])
    print("counterfactual scores (diagnostic): base %.4f %s" % (base, bb))
    for name, g in (("ray with given height (no height match)", lambda f: f["P_given"] if f["P_given"] is not None else f["err"]),
                    ("PnP position", lambda f: f["P_pnp"] if f["P_pnp"] is not None else f["err"]),
                    ("image-centre ground point only (no offset)", lambda f: f["P_G"]),
                    ("band bias removed (cross-frame, NOT allowed)", lambda f: f["err"] - bias[band(f["h"])]),
                    ("height-proportional part removed (perfect attitude, upper bound)", lambda f: (f["err"] - bias[band(f["h"])]) * (math.sqrt(c0) / max(math.sqrt(c0 + c1 * f["h"] ** 2), 1e-6)) + bias[band(f["h"])]),
                    ("perfect attitude AND no bias (upper bound)", lambda f: (f["err"] - bias[band(f["h"])]) * (math.sqrt(c0) / max(math.sqrt(c0 + c1 * f["h"] ** 2), 1e-6)))):
        s, sb = score(g)
        print("   %-62s %.4f (%+.4f) %s" % (name, s, s - base, sb))
    # image-tilt used vs not
    for flag in (True, False):
        Y = [f for f in X if f["itilt"] is flag]
        if Y:
            print("image tilt used=%s: n %d, |err|/sigma median %.2f" % (flag, len(Y), np.median([np.linalg.norm(f["err"]) / f["s"] for f in Y])))

# body-frame view: error / height rotated into the heading frame (yaw). A constant mean here = a fixed camera-mount (boresight) offset (cross-frame, NOT allowed
# as a fix under the per-frame rule; reported to size it). Random scatter = per-frame attitude noise.
    yaw = {r["filename"]: float(r["yaw"]) for r in csv.DictReader(open(META[S]))}
    B = []
    for f in X:
        if f["h"] < 350:
            continue
        a = math.radians(yaw[f["f"]]); e = f["err"] / f["h"]
        fwd = np.array([math.sin(a), math.cos(a)]); right = np.array([math.cos(a), -math.sin(a)])
        B.append((float(e @ fwd), float(e @ right)))
    B = np.degrees(np.arctan(np.array(B)))
    if len(B):
        print("body frame, frames >= 350 m (n %d): mean along-heading %+.2f deg, right %+.2f deg | sd %.2f / %.2f deg | share of attitude error variance that is a constant offset: %.0f %%" % (
            len(B), B[:, 0].mean(), B[:, 1].mean(), B[:, 0].std(), B[:, 1].std(), 100 * (B.mean(0) ** 2).sum() / max((B ** 2).mean(0).sum(), 1e-9)))
