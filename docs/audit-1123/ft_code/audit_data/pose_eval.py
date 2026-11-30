"""Round 3 evaluator (23 Nov): pr_<SET>_rec.json from pose_replay.py. Tilt error per estimate and band; scores of the pose chains on the answered
dumped frames; new wrong answers against the shipped planar w = 0.25. The per-frame weight's calibration (per band: measured image error^2 / median PnP
variance) is taken from dev2 and applied unchanged to d1 (fixed before d1 results)."""
import json, math, sys, collections
import cv2, numpy as np
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
S_T = {"0-350": 1.70, "350-1000": 0.77, "1000-1500": 0.75, "1500-3100": 0.89}
def rotc(dx, dy): return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err(r, d, hs=1.0):
    v = (np.array(r["R"]) @ rotc(*d))[:, 2]; ne = r["h"] * hs * v[:2] / v[2]
    lat = r["glat"] - ne[0] / 111320.0; lon = r["glon"] - ne[1] / (111320.0 * math.cos(math.radians(r["glat"])))
    return math.hypot((lat - r["tl"]) * 111320.0, (lon - r["tn"]) * 111320.0 * math.cos(math.radians(r["tl"])))
D = {s: json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pr_%s_rec.json" % s)) for s in sys.argv[1:]}
# per-frame weight calibration from dev2
cal = {}
if "dev2" in D:
    for b in S_T:
        Sb = [r for r in D["dev2"] if band(r["h"]) == b and np.isfinite(r["var3"])]
        E = np.array([np.array(r["est"]["dem3d"]) - r["T"] for r in Sb]); meas = math.sqrt((rsd(E[:, 0]) ** 2 + rsd(E[:, 1]) ** 2) / 2)
        cal[b] = meas ** 2 / np.median([r["var3"] for r in Sb])
    json.dump(cal, open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pf_cal_dev2.json", "w"))
else:
    cal = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/pf_cal_dev2.json"))
gate = lambda d: np.hypot(*d) <= 3.0
CH = {
    "shipped (planar, w 0.25)": lambda r: (0.25 * np.array(r["est"]["planar"]) if gate(r["est"]["planar"]) else np.zeros(2), 1.0),
    "planar, band weight 0.5/0.25": lambda r: ((0.5 if r["h"] >= 350 else 0.25) * np.array(r["est"]["planar"]) if gate(r["est"]["planar"]) else np.zeros(2), 1.0),
    "3D no gate, band weight": lambda r: ((0.5 if r["h"] >= 350 else 0.25) * np.array(r["est"]["dem3d"]) if gate(r["est"]["dem3d"]) else np.zeros(2), 1.0),
    "3D no gate, per-frame weight": lambda r: ((S_T[band(r["h"])] ** 2 / (S_T[band(r["h"])] ** 2 + cal[band(r["h"])] * r["var3"])) * np.array(r["est"]["dem3d"]) if (gate(r["est"]["dem3d"]) and np.isfinite(r["var3"])) else np.zeros(2), 1.0),
    "5a MAP (tilt)": lambda r: (np.array(r["est"]["map"]) if gate(r["est"]["map"]) else np.zeros(2), 1.0),
    "5a MAP (tilt + height)": lambda r: (np.array(r["est"]["map"]) if gate(r["est"]["map"]) else np.zeros(2), r["hmap"] / r["h"]),
}
for s, R in D.items():
    print("\n================ %s: %d answered frames with dumps" % (s, len(R)))
    for b in ["%d-%d" % x for x in BANDS] + [">=350"]:
        Sb = [r for r in R if (b == ">=350" and r["h"] >= 350) or (b != ">=350" and band(r["h"]) == b)]
        if len(Sb) < 10: continue
        line = "  tilt error %-10s n %3d" % (b, len(Sb))
        for k in ("planar", "dem3d", "map"):
            E = np.array([np.array(r["est"][k]) - r["T"] for r in Sb]); line += " | %-6s %.2f / %.2f" % (k, rsd(E[:, 0]), rsd(E[:, 1]))
        line += " | relief median %.1f m | PnP height / given %.3f" % (np.median([r["relief"] for r in Sb]), np.median([r["hratio_pnp"] for r in Sb]))
        print(line)
    base = {}
    for nm, f in CH.items():
        P = {}; byb = collections.Counter(); nb = collections.Counter()
        for r in R:
            d, hs = f(r); p = pts(err(r, d, hs), r["s"]); P[r["name"]] = p; byb[band(r["h"])] += p; nb[band(r["h"])] += 1
        if not base: base = P
        acc = sum(P.values()) / (10.0 * len(P)); nw = sum(1 for k in P if P[k] == -20 and base[k] != -20)
        print("  %-30s acc %.4f (%+.4f) | %s | new wrong %d | better %d worse %d" % (nm, acc, acc - sum(base.values()) / (10.0 * len(base)), {b: round(byb[b] / (10.0 * nb[b]), 3) for b in sorted(nb)},
              nw, sum(P[k] > base[k] for k in P), sum(P[k] < base[k] for k in P)))
