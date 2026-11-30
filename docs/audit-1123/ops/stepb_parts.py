"""stepb_parts.py TAG...: stepb_read's step-B statistic pooled over TAGS, read straight from parts/*.jsonl (no merge, writes nothing; 22 Nov, scratch quota full).
Dedup by (set, filename); first log wins."""
import sys, os, json, math, glob, collections
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code"); import replay as RP
L = {(x["set"], x["filename"]): x["cls"] for x in map(json.loads, open("/scratch/yashm.iitp/hif_fine_v1/stage1/loss_all.jsonl"))}
want = {tuple(l.split()) for l in open("/scratch/yashm.iitp/hif_fine_v1/stage5/e6_frames.txt") if l.strip()}
seen = {}
for t in sys.argv[1:]:
    for f in sorted(glob.glob(RP.RES + "hif_p_" + t + "/parts/*.jsonl")) + sorted(glob.glob(RP.RES + "hif_p_" + t + "/*_exact.jsonl")):
        s = os.path.basename(f).split("_exact")[0]
        for l in open(f):
            try: x = json.loads(l)
            except Exception: continue
            seen.setdefault((s, x["filename"]), x)
C = collections.defaultdict(lambda: [0, 0, 0, 0, 0]); metas = {}
for (s, fn), x in seen.items():
    if (s, fn) not in want: continue
    if s not in metas: metas[s] = RP.load_meta(s)
    e = (x.get("debug") or {}).get("exh"); k = "never_matched" if L.get((s, fn)) == "never_matched" else "random other"
    c = C[k]; c[0] += 1
    if not e or e.get("error"): c[4] += 1; continue
    m = metas[s][fn]; sg = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"])); tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    best = max([w[1] for r in e["runs"] for w in r["wins"] if w[2] and w[3] is not None and RP.haversine(w[3], w[4], tl, tn) <= 2 * sg] or [0])
    c[1] += best > 0; c[2] += best >= 100; c[3] += best >= 138
tot = collections.Counter(("never_matched" if L.get(k) == "never_matched" else "random other") for k in want)
print("covered %d / %d" % (len(set(seen) & want), len(want)))
for k, c in sorted(C.items()):
    print("%-14s frames %4d of %4d | valid window within 2 sigma: %4d (%.1f%%) | >=100 inl: %d | >=138: %d | no log / error %d" % (k, c[0], tot[k], c[1], 100 * c[1] / max(c[0], 1), c[2], c[3], c[4]))
