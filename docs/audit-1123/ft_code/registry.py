"""Results registry (audit 17 Nov, plan idea I): one row per pipeline result tag in /scratch/yashm.iitp/full_v/eval/results/hif_p_*:
frames written (unique filenames over parts + merged files), frames assigned (keys), completeness, merged sets, part logs with OOM / Traceback,
last write time, and the arm + env the tag was queued with (from the pair / side queue files, when found). Markdown to stdout.
  registry.py > REGISTRY.md"""
import glob, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lustre_safe as LS
from collections import defaultdict
R = "/scratch/yashm.iitp/full_v/eval/results/"
Q = "/scratch/yashm.iitp/hif_fine_v1/stage5/"
queued = {}
for f in glob.glob(Q + "pair*.txt"):
    for l in open(f):
        p = l.rstrip("\n").split("|")
        if len(p) >= 3 and p[0] not in ("CMD", ""):
            queued["hif_p_" + p[0]] = (p[1], p[2].replace("NADIR_COARSE_ONLY=1,NADIR_RANSAC_PX=8", "bf8"))
rows = []
for d in sorted(glob.glob(R + "hif_p_*/")):
    t = os.path.basename(d.rstrip("/"))
    names = set(); mt = 0
    for f in LS.filt(glob.glob(d + "parts/*.jsonl") + glob.glob(d + "*_exact.jsonl")):
        mt = max(mt, os.path.getmtime(f))
        s = os.path.basename(f).split("_exact")[0]
        for l in open(f):
            try:
                names.add((s, json.loads(l)["filename"]))
            except Exception:
                pass
    keys = set()
    for f in LS.filt(glob.glob(d + "keys/*")):
        s = os.path.basename(f).rsplit(".", 1)[0]
        keys |= {(s, x.strip()) for x in open(f) if x.strip()}
    merged = len(glob.glob(d + "*_exact.jsonl"))
    oom = tb = 0
    for f in LS.filt(glob.glob(d + "parts/*.log")):
        txt = open(f, errors="ignore").read()
        oom += "out of memory" in txt; tb += "Traceback" in txt
    n, k = len(names), len(keys)
    comp = "%.0f%%" % (100.0 * len(names & keys) / k) if k else "-"
    arm, env = queued.get(t, ("?", "?"))
    rows.append((t[6:], n, k or "-", comp, merged, oom, tb, time.strftime("%m-%d %H:%M", time.localtime(mt)) if mt else "-", arm, env))
print("| tag | frames written | assigned | complete | merged sets | OOM logs | Traceback logs | last write | arm (queue files) | env |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
