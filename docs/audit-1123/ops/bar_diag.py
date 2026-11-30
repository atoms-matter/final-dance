"""Item 2 diagnostic (22 Nov): does the bar recalibration (accept 145 -> 179) reject correct high-altitude windows? Same matcher (cstk), only the bars differ:
dev2 frames >= 1 km where cstk at bars x1.24 gave NO answer or a WORSE one than cstk at bars x1.0, and cstk x1.0's answering window had 145 <= inliers < 179
(accepted by x1.0, below x1.24's accept bar) and was correct (<= 2 sigma).  usage: bar_diag.py META ROWS_X124 ROWS_X100 [ROWS_BASE]"""
import csv, json, math, sys
M = {r["filename"]: r for r in csv.DictReader(open(sys.argv[1]))}
def sig(f): m = M[f]; return math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
def pts(x, f):
    if x.get("status") != "match" or x.get("err_m") is None: return 0
    e = float(x["err_m"]); s = sig(f); return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
def load(p): return {json.loads(l)["filename"]: json.loads(l) for l in open(p) if l.strip()}
def inl(x): return (((x.get("debug") or {}).get("fine") or {}).get("answer") or {}).get("inliers")
H, X = load(sys.argv[2]), load(sys.argv[3]); hi = [f for f in X if f in H and float(M[f]["alt"]) >= 1000]
lost = [f for f in hi if pts(H[f], f) < pts(X[f], f)]
bar = [f for f in lost if X[f].get("status") == "match" and inl(X[f]) is not None and 145 <= inl(X[f]) < 179 and X[f]["err_m"] <= 2 * sig(f)]
won = [f for f in hi if pts(H[f], f) > pts(X[f], f)]
print("dev2 >= 1 km frames %d | x1.24 worse than x1.0: %d (points lost %d) | of these, x1.0 answered with a CORRECT (<= 2 sigma) window of 145-178 inliers: %d (points %d) | x1.24 better than x1.0: %d (points %d)" % (
    len(hi), len(lost), sum(pts(X[f], f) - pts(H[f], f) for f in lost), len(bar), sum(pts(X[f], f) - pts(H[f], f) for f in bar), len(won), sum(pts(H[f], f) - pts(X[f], f) for f in won)))
inls = sorted(inl(X[f]) for f in hi if X[f].get("status") == "match" and inl(X[f]) is not None)
print("x1.0 answering-window inliers >= 1 km: n %d, share in [145,179): %.3f, median %d" % (len(inls), sum(145 <= v < 179 for v in inls) / max(len(inls), 1), inls[len(inls) // 2] if inls else -1))
