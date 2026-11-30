"""Stress suite scoring (23 Nov): per set, new arm vs previous best on the same frames. Rule: new >= base - 0.01, 0 new wrong, 0 tracebacks, no frame >= 30 s."""
import json, math, glob, os, csv, subprocess
A = "/scratch/yashm.iitp/audit_1121/"; D = A + "dev2/"
SETS = [("hills (fair)", "st_hills", "sets/metadata.csv"), ("hills + missing column", "st_miss", "sets/metadata.csv"), ("hills + column +-60 m", "st_wrong", "sets/metadata.csv"),
        ("DEM mismatch", "st_mm", "sets/metadata.csv"), ("hills + yaw 5", "st_combo", "sets/metadata.csv"), ("Ghats parallax", "st_par", "sets_parallax/metadata.csv"),
        ("3 km", "st_s3k", "sets_s3k/metadata.csv"), ("yaw 5", "st_yaw5", "sets/metadata.csv"), ("yaw 10", "st_yaw10", "sets/metadata.csv"), ("night proxy", "st_inv", "sets/metadata.csv")]
def load(tag):
    R = {}
    for f in sorted(glob.glob(A + "runs/dev2_%s_r*/rows.jsonl" % tag)) + ([A + "runs/dev2_%s/rows.jsonl" % tag] if os.path.exists(A + "runs/dev2_%s/rows.jsonl" % tag) else []):
        for l in open(f):
            try: x = json.loads(l); R[x["filename"]] = x
            except Exception: pass
    tb = sum(open(f).read().count("Traceback") for f in glob.glob(A + "runs/dev2_%s*/run.log" % tag))
    return R, tb
def pts(x, m):
    if x.get("status") != "match" or x.get("err_m") is None: return 0
    e = float(x["err_m"]); s = math.hypot(8.0, 3.0 * max(float(m["alt"]), 100.0) / float(m["cam_fx"]))
    return 10 if e <= s else 6 if e <= 2 * s else 3 if e <= 4 * s else 0 if e <= 8 * s else -20
allpass = True
import sys
SUF = sys.argv[1] if len(sys.argv) > 1 else "new"
if SUF != "new":
    SETS = [x for x in SETS if x[1] in ("st_hills", "st_miss", "st_wrong", "st_mm", "st_combo", "st_par")]
for name, t, meta in SETS:
    M = {r["filename"]: r for r in csv.DictReader(open(D + meta))}
    B, tb_b = load(t + "_base"); N, tb_n = load(t + "_" + SUF)
    F = [f for f in B if f in N and f in M]
    if not F:
        print("%-24s no rows yet" % name); allpass = False; continue
    pb = {f: pts(B[f], M[f]) for f in F}; pn = {f: pts(N[f], M[f]) for f in F}
    ab, an = sum(pb.values()) / (10.0 * len(F)), sum(pn.values()) / (10.0 * len(F)); d = an - ab
    nw = sum(1 for f in F if pn[f] == -20 and pb[f] != -20); mx = max(float(N[f].get("seconds") or 0) for f in F)
    ok = d >= -0.01 and nw == 0 and tb_n == 0 and mx < 30
    allpass &= ok
    print("%-24s n %3d | base %.4f new %.4f delta %+.4f | better %d worse %d | new wrong %d | tracebacks new %d base %d | max s new %.1f | %s" % (
        name, len(F), ab, an, d, sum(pn[f] > pb[f] for f in F), sum(pn[f] < pb[f] for f in F), nw, tb_n, tb_b, mx, "PASS" if ok else "FAIL"))
print("ALL SETS PASS" if allpass else "NOT ALL PASS")
