"""Fusion-weight evaluation on the cached per-frame data (tilt_cache.py): all frames of the set (unanswered = 0 points, unchanged), per band, wrong answers."""
import json, math, sys, collections
import cv2, numpy as np
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]
band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def rotc(dx, dy): return cv2.Rodrigues(np.radians(np.array([dx, dy, 0.0])))[0]
def err(x, d):
    v = (np.array(x["R"]) @ rotc(*d))[:, 2]; ne = x["h"] * v[:2] / v[2]
    return float(np.linalg.norm(-x["kk"] * ne - np.array(x["Tn"])))
def load(S):
    C = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tiltcache_%s.json" % S))
    for x in C["frames"]:
        x["I"] = None if x["I"] is None else np.array(x["I"])
    return C
gate = lambda x: x["I"] is not None and np.hypot(*x["I"]) <= 3.0
def score(C, wfun):
    tot = collections.Counter(); nb = collections.Counter(); wrong = 0; P = {}
    for x in C["frames"]:
        w = wfun(x); d = (w * x["I"]) if gate(x) else np.zeros(2)
        p = pts(err(x, d), x["s"]); P[x["f"]] = p; tot[band(x["h"])] += p; nb[band(x["h"])] += 1; wrong += p == -20
    N = C["n_rows"]
    return sum(tot.values()) / (10.0 * N), {b: round(tot[b] / (10.0 * nb[b]), 4) for b in sorted(nb)}, wrong, P
if __name__ == "__main__":
    for S in sys.argv[1:]:
        C = load(S)
        a, ab, aw, AP = score(C, lambda x: 0.25)
        b, bb, bw, BP = score(C, lambda x: 0.5 if x["h"] >= 350 else 0.25)
        new_wrong = sum(1 for f in BP if BP[f] == -20 and AP[f] != -20)
        print("%s (all %d frames, unanswered = 0): shipped w 0.25 %.4f %s wrong %d | band weight (0.5 >= 350 m, 0.25 below) %.4f %s wrong %d | delta %+.4f | new wrong %d | better %d worse %d" % (
            S, C["n_rows"], a, ab, aw, b, bb, bw, b - a, new_wrong, sum(BP[f] > AP[f] for f in BP), sum(BP[f] < AP[f] for f in BP)))
