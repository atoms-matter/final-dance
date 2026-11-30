"""Score FoggyMIND Qg (run exp_qg_sub10, floor 0 + logging) on the 239 frames best_newdev scored below 10.
For a floor F: Qg answers with its LoFTR fit when inliers >= F, else the fused joint peak when CFOG and MIND agree, else nothing.
(a) diagnostic: Qg's points on these frames vs ours (the frames were picked with truth, so this is not deployable);
(b) deployable: Qg only on the frames our chain left unanswered."""
import csv, glob, json, math, sys

D = "/home/obliviontrek/Desktop/newdev_2026-11-18"
M = {r["filename"]: r for r in csv.DictReader(open(f"{D}/meta/metadata.csv"))}
B = {json.loads(l)["filename"]: json.loads(l) for l in open(f"{D}/results/best_newdev/newdev_exact.jsonl")}
Q = {}
for p in glob.glob(f"{D}/results/exp_qg_sub10/parts/*.jsonl"):
    for l in open(p):
        if l.strip():
            x = json.loads(l); Q[x["filename"]] = x


def pts(e, s):
    return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20


def q_points(f, F):
    m, x = M[f], Q[f]["debug"].get("fine") or {}
    s = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
    tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    ll = None
    if x.get("loftr_ll") and (x.get("loftr_inliers") or 0) >= F:
        ll = x["loftr_ll"]
    elif x.get("agree") and x.get("peak_ll"):
        ll = x["peak_ll"]
    if ll is None:
        return 0, False
    e = math.hypot((ll[0] - tl) * 111320.0, (ll[1] - tn) * 111320.0 * math.cos(math.radians(tl)))
    return pts(e, s), True


fr = sorted(Q)
print(f"Qg frames run: {len(fr)} of 239; ours on them: {sum(B[f]['points'] for f in fr)} points")
print(" floor | Qg points | answered | wrong | Qg better / worse than ours | if swapped in: total accuracy (500 frames)")
for F in (0, 30, 60, 100, 161, 250, 400):
    r = [(f, *q_points(f, F)) for f in fr]
    qp = sum(p for _, p, _ in r); ans = sum(a for _, _, a in r); wr = sum(p == -20 for _, p, _ in r)
    better = sum(p > B[f]["points"] for f, p, _ in r); worse = sum(p < B[f]["points"] for f, p, _ in r)
    tot = sum(B[f]["points"] for f in B) - sum(B[f]["points"] for f in fr) + qp
    tag = "  <- rule (161)" if F == 161 else ""
    print(f" {F:5d} | {qp:9d} | {ans:8d} | {wr:5d} | {better:3d} / {worse:3d} | {tot / 5000:.4f}{tag}")
un = [f for f in fr if B[f]["status"] != "match"]
print(f"\nDeployable: Qg only on our {len(un)} unanswered frames")
for F in (30, 161, 250, 400):
    r = [q_points(f, F) for f in un]
    add = sum(p for p, _ in r)
    print(f" floor {F:3d}: +{add} points ({add / 5000:+.4f}), answered {sum(a for _, a in r)}, wrong {sum(p == -20 for p, _ in r)} -> {(sum(B[f]['points'] for f in B) + add) / 5000:.4f}")
