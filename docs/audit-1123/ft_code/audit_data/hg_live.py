"""Live height-gated cstk under tiltsel (24 Nov): combined rows (hg_cstk rows < 350 m, g20_tiltsel rows >= 350 m) vs g20_tiltsel; impostor likewise."""
import json, glob, os, csv, subprocess
A = "/scratch/yashm.iitp/audit_1121/"; OUT = "/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/hgate/"; os.makedirs(OUT, exist_ok=True)
META = {"d1": "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv", "dev2": A + "dev2/sets/metadata.csv"}
P = "/scratch/yashm.iitp/envs/nadir/bin/python"
def load(tag):
    R = {}
    for f in sorted(glob.glob(A + "runs/%s_r*/rows.jsonl" % tag)) + ([A + "runs/%s/rows.jsonl" % tag] if os.path.exists(A + "runs/%s/rows.jsonl" % tag) else []):
        for l in open(f):
            try: x = json.loads(l); R[x["filename"]] = x
            except Exception: pass
    return R
for s, hg, base in (("d1", "d1_hg_cstk", "d1_g20_tiltsel"), ("dev2", "dev2_hg_cstk", "dev2_g20_tiltsel"), ("dev2", "dev2_imp_hg_cstk", "dev2_imp_g20_tiltsel")):
    alt = {r["filename"]: float(r["alt"]) for r in csv.DictReader(open(META[s]))}
    H = load(hg); B = load(base); out = OUT + "live_%s.jsonl" % hg; n = 0
    with open(out, "w") as f:
        for fn, b in B.items():
            use = alt.get(fn, 1e9) < 350 and fn in H; n += use; f.write(json.dumps(H[fn] if use else b) + "\n")
    tb = sum(open(x).read().count("Traceback") for x in glob.glob(A + "runs/%s_r*/run.log" % hg))
    slow = lambda R: sum(1 for x in R.values() if float(x.get("seconds") or 0) >= 26)
    print("== %s: gated frames %d of %d (hg rows %d) | tracebacks %d | frames >= 26 s: gated %d base %d" % (hg, n, len(B), len(H), tb, slow({k: v for k, v in H.items()}), slow(B)))
    if "imp" in hg:
        print(subprocess.run([P, A + "score.py", "--neg", out], capture_output=True, text=True, cwd=A, env=dict(os.environ, SCORE_META=META[s])).stdout.strip().splitlines()[-1])
    else:
        print(subprocess.run([P, A + "cluster_boot.py", META[s], out, A + "runs/%s/rows.jsonl" % base], capture_output=True, text=True, cwd=A).stdout)
