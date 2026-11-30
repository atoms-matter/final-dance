"""hif_best inventory (22 Nov, adapter_new step 1b): every rendered line, its frames / height, whether a satellite map exists for it
(= the line is a segment of ideaforge_hytes_finetune), and the stage-0 split of its site cluster (18.6 km rule). Read-only; prints a table."""
import csv, glob, gzip, math, os, collections, json
HB = "/scratch/yashm.iitp/hif_best"; S0 = "/scratch/yashm.iitp/hif_fine_v1/stage0"
cols = None; seg = {}; site_pos = collections.defaultdict(list); split_of_seg = {}
with gzip.open(S0 + "/frames_split_labels.csv.gz", "rt") as f:
    r = csv.DictReader(f); cols = r.fieldnames
    for x in r:
        s = x["source"]; seg.setdefault(s, x["site"])
        sp = x.get("split_s0") or x.get("s0_split") or x.get("split")
        split_of_seg[s] = sp
        if len(site_pos[(x["site"], sp)]) < 50: site_pos[(x["site"], sp)].append((float(x["lat_gtruth"]), float(x["lon_gtruth"])))
print("stage0 cols with split:", [c for c in cols if "split" in c.lower()])
def km(a, b):
    p = math.radians; d = math.sin(p(b[0]-a[0])/2)**2 + math.cos(p(a[0]))*math.cos(p(b[0]))*math.sin(p(b[1]-a[1])/2)**2
    return 12742 * math.asin(math.sqrt(d))
lines = []
for d in sorted(glob.glob(HB + "/*/*/")):
    lid = os.path.basename(d.rstrip("/")); terr = d.split("/")[-3]
    m = d + "meta.csv"
    if not os.path.exists(m): lines.append((lid, terr, 0, None, None)); continue
    rows = list(csv.DictReader(open(m)))
    if not rows: lines.append((lid, terr, 0, None, None)); continue
    k = [c for c in rows[0] if c in ("agl_m", "alt")]
    agl = sorted(float(x[k[0]]) for x in rows if x.get(k[0])) if k else []
    la = [c for c in rows[0] if c in ("lat_gtruth", "lat")]; lo = [c for c in rows[0] if c in ("lon_gtruth", "lon")]
    pos = (float(rows[0][la[0]]), float(rows[0][lo[0]])) if la and lo else None
    lines.append((lid, terr, len(rows), agl[len(agl)//2] if agl else None, pos))
print("hif_best line dirs", len(lines), "frames", sum(l[2] for l in lines), "meta cols sample:", list(rows[0])[:25] if lines else "")
out = []
for lid, terr, n, agl, pos in lines:
    inmap = lid in seg
    near = None
    if pos:
        best = min(((km(pos, p), sp, st) for (st, sp), ps in site_pos.items() for p in ps), default=None)
        near = best
    out.append((lid, terr, n, agl, inmap, split_of_seg.get(lid), near))
C = collections.Counter(); F = collections.Counter()
for lid, terr, n, agl, inmap, sp, near in out:
    cl = ("map:" + str(sp)) if inmap else ("nomap:" + ("near_" + near[1] if near and near[0] < 18.6 else "new_site"))
    band = "none" if agl is None else ("<1km" if agl < 1000 else ">=1km")
    C[(cl, band)] += 1; F[(cl, band)] += n
for k in sorted(C): print("%-24s %-6s lines %4d frames %7d" % (k[0], k[1], C[k], F[k]))
json.dump([dict(id=o[0], terrain=o[1], frames=o[2], agl=o[3], has_map=o[4], s0_split=o[5], near=o[6]) for o in out], open("/scratch/yashm.iitp/hif_fine_v1/adapter_new_1122/hifbest_inventory.json", "w"))
