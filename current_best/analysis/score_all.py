"""Qg as a full replacement of our answers on all 500 frames (runs exp_qg_sub10 + exp_qg_rest10, floor 0 + logging), at several floors; and Qg as a
fallback on our unanswered frames. Paired with best_newdev. Floor rule fixed before the run: 161 (= 30 x 145 / 27)."""
import csv, glob, json, math
D = "/home/obliviontrek/Desktop/newdev_2026-11-18"
M = {r["filename"]: r for r in csv.DictReader(open(f"{D}/meta/metadata.csv"))}
B = {json.loads(l)["filename"]: json.loads(l) for l in open(f"{D}/results/best_newdev/newdev_exact.jsonl")}
Q = {}
for p in glob.glob(f"{D}/results/exp_qg_*10/parts/*.jsonl"):
    for l in open(p):
        if l.strip():
            x = json.loads(l); Q[x["filename"]] = x
pts = lambda e, s: 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def qp(f, F):
    m, x = M[f], Q[f]["debug"].get("fine") or {}
    s = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"])); tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    ll = x["loftr_ll"] if (x.get("loftr_ll") and (x.get("loftr_inliers") or 0) >= F) else (x["peak_ll"] if x.get("agree") and x.get("peak_ll") else None)
    if ll is None: return 0, False
    return pts(math.hypot((ll[0] - tl) * 111320.0, (ll[1] - tn) * 111320.0 * math.cos(math.radians(tl))), s), True
print(f"frames {len(Q)}; ours {sum(B[f]['points'] for f in B) / 5000:.4f}")
bands = [(0, 350), (350, 1000), (1000, 2100)]
for F in (100, 161, 250):
    r = {f: qp(f, F) for f in B}
    tot = sum(p for p, _ in r.values()); wr = sum(p == -20 for p, _ in r.values()); ans = sum(a for _, a in r.values())
    b = sum(r[f][0] > B[f]["points"] for f in B); w = sum(r[f][0] < B[f]["points"] for f in B)
    bd = " ".join(f"{sum(r[f][0] for f in B if lo <= B[f]['alt'] < hi) / 10 / sum(1 for f in B if lo <= B[f]['alt'] < hi):.3f}" for lo, hi in bands)
    print(f"Qg replaces ours, floor {F}: {tot / 5000:.4f}  answered {ans} wrong {wr}  better {b} worse {w}  bands {bd}" + ("  <- rule" if F == 161 else ""))
print("ours bands", " ".join(f"{sum(B[f]['points'] for f in B if lo <= B[f]['alt'] < hi) / 10 / sum(1 for f in B if lo <= B[f]['alt'] < hi):.3f}" for lo, hi in bands))
