"""Step 3 (24 Nov): height-gated adapter replay. Per frame: the adapter's live row below CUT m, gate20's row at or above. Writes combined rows and runs
cluster_boot.py against gate20 (d1 and dev2)."""
import json, glob, os, csv, subprocess, sys
A = "/scratch/yashm.iitp/audit_1121/"; OUT = "/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/hgate/"; os.makedirs(OUT, exist_ok=True)
META = {"d1": "/scratch/yashm.iitp/full_v/eval/sets/d1raw/metadata.csv", "dev2": A + "dev2/sets/metadata.csv"}
def load(tag):
    p = A + "runs/%s/rows.jsonl" % tag
    fs = [p] if os.path.exists(p) else sorted(glob.glob(A + "runs/%s_r*/rows.jsonl" % tag))
    R = {}
    for f in fs:
        for l in open(f):
            try: x = json.loads(l); R[x["filename"]] = x
            except Exception: pass
    return R
for cut in (350, 1000):
    for arm in ("g20_cstk", "g20_cstk_b100", "g20_soup", "g20_soup_b124", "g20_swres1"):
        for s in ("d1", "dev2"):
            M = {r["filename"]: float(r["alt"]) for r in csv.DictReader(open(META[s]))}
            B = load("%s_gate20" % s); X = load("%s_%s" % (s, arm))
            if len(X) < 490: print("skip", s, arm, len(X)); continue
            n_ad = 0; out = OUT + "%s_%s_cut%d.jsonl" % (s, arm, cut)
            with open(out, "w") as f:
                for fn, b in B.items():
                    use = fn in X and M.get(fn, 1e9) < cut; n_ad += use
                    f.write(json.dumps(X[fn] if use else b) + "\n")
            r = subprocess.run(["/scratch/yashm.iitp/envs/nadir/bin/python", A + "cluster_boot.py", META[s], out, A + "runs/%s_gate20/rows.jsonl" % s], capture_output=True, text=True, cwd=A).stdout
            keep = [l for l in r.splitlines() if l.startswith(("ALL", "ABOVE", "wrong"))]
            print("cut %4d %-14s %-4s adapter frames %3d | %s" % (cut, arm, s, n_ad, " | ".join(keep)))
