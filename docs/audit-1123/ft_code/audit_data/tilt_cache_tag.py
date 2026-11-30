"""Tilt fusion replay from the run LOGS (no dumps needed), so d1 can be checked the same way as dev2 (23 Nov, CPU).
Per answered frame with a logged image tilt I (debug.fine.answer.height_notes.image_tilt_deg) and the ray answer:
  R = camera->NED from the frame's metadata attitude (engine: nadir.position.camera_to_ned, PS convention, + the WMM declination the engine adds to yaw:
      declination solved per set so that the logged fused offset direction matches; reported);
  logged fused answer P = G - k * ne(R rotc(w0 * I)), w0 = 0.25 (gate: |I| <= 3 deg) -> k from |G - P|; check: the direction of G - P vs ne(...) (degrees).
  dtruth = the camera-axes correction (0.1-deg grid, +-3 deg) that puts G - k ne(R rotc(d)) nearest the truth.
Reports, per set and band: image-tilt error vs dtruth (robust SD), the least-squares fusion weight (with and without constants), and the score of the
answers for w in 0..1 (5-fold spatial CV choice), and the aligned-camera simulation (constant removed first)."""
import csv, json, math, sys, hashlib, collections
import cv2, numpy as np
ENG = "/scratch/yashm.iitp/audit_1121/engine_g1"; sys.path[:0] = [ENG, ENG + "/fine_bs"]
from nadir import position as PP
A = "/scratch/yashm.iitp/audit_1121/"
import os
TAG = os.environ.get("TAG", "gate20")
CFG = {"dev2": (A + "runs/dev2_%s/rows.jsonl" % TAG, A + "dev2/sets/metadata.csv"), "d1": (A + "runs/d1_%s/rows.jsonl" % TAG, "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv")}
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]
band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20


def rotc(dx, dy):
    return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]


def ne_of(R, h, d):
    v = (R @ rotc(*d))[:, 2]; return h * v[:2] / v[2]


def ll2ne(lat, lon, lat0, lon0):
    return np.array([(lat - lat0) * 111320.0, (lon - lon0) * 111320.0 * math.cos(math.radians(lat0))])


for S in sys.argv[1:]:
    rows, metap = CFG[S]
    M = {r["filename"]: r for r in csv.DictReader(open(metap))}
    X = []
    for l in open(rows):
        x = json.loads(l); m = M.get(x["filename"])
        a = (x.get("debug", {}).get("fine") or {}).get("answer")
        if x["status"] != "match" or not isinstance(a, dict) or not a.get("ray"): continue
        hn = a.get("height_notes") or {}
        I = hn.get("image_tilt_deg"); used = hn.get("image_tilt_used")
        h = float((a.get("height_match") or {}).get("h_given") or m["alt"])
        G = (a["ray"]["ground_lat"], a["ray"]["ground_lon"]); P = (a["ray"]["lat"], a["ray"]["lon"])
        c = (int(float(m["lat_gtruth"]) * 111.32), int(float(m["lon_gtruth"]) * 111.32 * math.cos(math.radians(27.1 if S == "dev2" else 19.1))))
        X.append(dict(f=x["filename"], h=h, I=None if I is None else np.array(I, float), used=bool(used), nref=hn.get("tilt_refined"), inl=a.get("inliers"), w=float(hn.get("image_tilt_w", 0.25)), rej=bool(hn.get("tilt_dem_rejected")), G=G, P=P, T=(float(m["lat_gtruth"]), float(m["lon_gtruth"])),
                      att=(float(m["yaw"]), float(m["pitch"]), float(m["roll"])), s=math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"])),
                      k=int(hashlib.sha256(repr(c).encode()).hexdigest(), 16) % 5))
    # declination: the yaw offset that best aligns the logged offsets (frames with the image tilt used)
    U = [x for x in X if x["used"] and x["I"] is not None]
    def misalign(dec):
        a_ = []
        for x in U:
            R = PP.camera_to_ned(x["att"][0] + dec, x["att"][1], x["att"][2]); v = ne_of(R, x["h"], x["w"] * x["I"])
            gp = ll2ne(x["G"][0], x["G"][1], x["P"][0], x["P"][1])          # G - P in metres (north, east)
            if np.linalg.norm(gp) > 5 and np.linalg.norm(v) > 5:
                a_.append(math.degrees(math.atan2(gp[1], gp[0]) - math.atan2(v[1], v[0])))
        a_ = (np.array(a_) + 180) % 360 - 180
        return float(np.median(np.abs(a_))) if len(a_) else 99.0
    dec = min(np.arange(-3, 3.01, 0.1), key=misalign)
    print("\n================ %s: answered %d, image tilt logged %d, used %d | yaw offset fitted %.1f deg (residual direction misalignment median %.2f deg)" % (
        S, len(X), sum(x["I"] is not None for x in X), len(U), dec, misalign(dec)))
    for x in X:
        x["R"] = PP.camera_to_ned(x["att"][0] + dec, x["att"][1], x["att"][2])
        d0 = x["w"] * x["I"] if (x["used"] and x["I"] is not None) else np.zeros(2)
        v = ne_of(x["R"], x["h"], d0); gp = ll2ne(x["G"][0], x["G"][1], x["P"][0], x["P"][1])
        x["kk"] = float(np.linalg.norm(gp) / max(np.linalg.norm(v), 1e-6)) if np.linalg.norm(v) > 5 else 1.0
        if not (0.7 < x["kk"] < 1.4): x["kk"] = 1.0
        Tn = ll2ne(x["T"][0], x["T"][1], x["G"][0], x["G"][1])           # truth relative to G
        x["err"] = lambda d, x=x, Tn=Tn: float(np.linalg.norm(-x["kk"] * ne_of(x["R"], x["h"], d) - Tn))
        best = min(((x["err"]((dx, dy)), dx, dy) for dx in np.arange(-3, 3.01, 0.1) for dy in np.arange(-3, 3.01, 0.1)))
        x["dT"] = np.array(best[1:])
    json.dump(dict(n_rows=sum(1 for _ in open(rows)), dec=float(dec), frames=[dict(f=x["f"], h=x["h"], I=None if x["I"] is None else x["I"].tolist(), used=x["used"], w=x["w"], rej=x["rej"], nref=x["nref"], inl=x["inl"],
              R=np.asarray(x["R"]).tolist(), kk=x["kk"], Tn=ll2ne(x["T"][0], x["T"][1], x["G"][0], x["G"][1]).tolist(), dT=x["dT"].tolist(), s=x["s"], k=x["k"]) for x in X]),
              open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tiltcache_%s_%s.json" % (S, TAG), "w"))
    continue
    base_chk = sum(pts(x["err"](0.25 * x["I"] if (x["used"] and x["I"] is not None) else np.zeros(2)), x["s"]) for x in X) / (10.0 * len(X))
    print("check: recomputed shipped answers (w 0.25) acc on answered frames %.4f" % base_chk)
    V = [x for x in X if x["I"] is not None and np.hypot(*x["I"]) <= 3.0]
    for b in ["%d-%d" % y for y in BANDS] + [">=350"]:
        Sb = [x for x in V if (b == ">=350" and x["h"] >= 350) or (b != ">=350" and band(x["h"]) == b)]
        if len(Sb) < 10: continue
        Iv = np.array([x["I"] for x in Sb]); Tv = np.array([x["dT"] for x in Sb]); E = Iv - Tv
        wls = [float((Iv[:, a] * Tv[:, a]).sum() / (Iv[:, a] ** 2).sum()) for a in (0, 1)]
        Ic, Tc = Iv - Iv.mean(0), Tv - Tv.mean(0); wpf = [float((Ic[:, a] * Tc[:, a]).sum() / (Ic[:, a] ** 2).sum()) for a in (0, 1)]
        print("   band %-9s n %3d | image tilt error SD x %.2f y %.2f | IMU (dtruth) SD x %.2f y %.2f, mean (%+.2f, %+.2f) | LS weight with constants x %.2f y %.2f, per-frame part x %.2f y %.2f" % (
            b, len(Sb), rsd(E[:, 0]), rsd(E[:, 1]), Tv[:, 0].std(), Tv[:, 1].std(), Tv[:, 0].mean(), Tv[:, 1].mean(), wls[0], wls[1], wpf[0], wpf[1]))
    gate = lambda x: x["I"] is not None and np.hypot(*x["I"]) <= 3.0
    def total(Sx, w, base=lambda x: np.zeros(2), hmin=0):
        return sum(pts(x["err"](base(x) + ((w * (x["I"] - base(x))) if (gate(x) and x["h"] >= hmin) else 0)), x["s"]) for x in Sx)
    N = len(X)
    for w in (0.0, 0.25, 0.5, 0.75):
        print("   w %.2f: acc %.4f %s" % (w, total(X, w) / (10.0 * N), {b: round(total([x for x in X if band(x["h"]) == b], w) / (10.0 * max(1, sum(band(x["h"]) == b for x in X))), 3) for b in ["%d-%d" % y for y in BANDS]}))
    for hmin in (350,):
        print("   w 0.50 only at h >= %d m (0 below): acc %.4f" % (hmin, total(X, 0.5, hmin=hmin) / (10.0 * N)))
    W = [round(0.05 * i, 2) for i in range(21)]
    cv, ch = 0, []
    for k in range(5):
        tr = [x for x in X if x["k"] != k]; te = [x for x in X if x["k"] == k]
        w = max(W, key=lambda w: (total(tr, w), -w)); ch.append(w); cv += total(te, w)
    print("   CV weight %s -> %.4f" % (ch, cv / (10.0 * N)))
    cv0 = cvw = cv25 = 0
    for k in range(5):
        tr = [x for x in X if x["k"] != k]; te = [x for x in X if x["k"] == k]
        c = np.mean([x["dT"] for x in tr], 0); base = lambda x, c=c: c
        cv0 += total(te, 0.0, base); cv25 += total(te, 0.25, base); cv50 = None
        w = max(W, key=lambda w: (total(tr, w, base), -w)); cvw += total(te, w, base)
    print("   aligned camera (constant removed, CV): no fusion %.4f | w 0.25 %.4f (%+.4f) | CV weight %.4f (%+.4f)" % (cv0 / (10.0 * N), cv25 / (10.0 * N), (cv25 - cv0) / (10.0 * N), cvw / (10.0 * N), (cvw - cv0) / (10.0 * N)))
