"""Audit of hif_merged (24 Nov, read-only): what it contains, how it was built (merge.py), and how it differs from the other HyTES pools:
ideaforge_hytes_finetune (128k superset), stage-0 labels / splits (hif_fine_v1/stage0), hif_fine_v1 manifest, Merged-Split hif part, hif_best."""
import csv, glob, gzip, os, collections, json, math
import numpy as np
S = "/scratch/yashm.iitp/"; H = S + "hif_merged/"
R = []
for f in sorted(glob.glob(H + "*/metadata.csv")):
    R += list(csv.DictReader(open(f)))
SP = list(csv.DictReader(open(H + "splits.csv")))
print("hif_merged: metadata rows %d, splits.csv rows %d, columns %d" % (len(R), len(SP), len(R[0])))
C = collections.Counter
print("by terrain:", dict(C(r["terrain"] for r in R)))
print("by origin / batch:", dict(C(r["origin"] for r in R)), dict(C(s["batch"] for s in SP)))
print("by split (team):", dict(C(r["split"] for r in R)), "| quota_selected:", dict(C(s["quota_selected"] for s in SP)))
print("by band:", dict(sorted(C(r["band"] for r in R).items())))
print("by sat_source:", dict(C(r["sat_source"] for r in R)))
print("sites %d, lines %d" % (len({r["site"] for r in R}), len({r["line_id"] for r in R})))
# symlink health
broken = sum(1 for s in SP if not os.path.exists(H + s["path"]))
print("symlinks broken: %d of %d" % (broken, len(SP)))
# vs the 128k manifest
M = {r["frame"]: r for r in csv.DictReader(open(S + "ideaforge_hytes_finetune/manifest.csv"))}
fr = {r["frame"] for r in R}
print("\n128k manifest %d frames; hif_merged frames found in it %d of %d; 128k frames NOT in hif_merged %d" % (len(M), len(fr & set(M)), len(fr), len(set(M) - fr)))
notin = [M[f] for f in set(M) - fr]
print("   left out, by origin:", dict(C(r["origin"] for r in notin)), "| by band:", dict(sorted(C(r["band"] for r in notin).items())))
# columns: does hif_merged change any value vs the manifest?
diffcols = C()
for r in R[:20000]:
    m = M.get(r["frame"])
    if not m: continue
    for k in ("lat_gtruth", "lon_gtruth", "alt", "agl_m", "yaw", "pitch", "roll", "split", "sat_map", "terrain"):
        if k in r and k in m and r[k] != m[k]: diffcols[k] += 1
print("   value differences vs manifest (first 20k rows):", dict(diffcols) or "none")
# stage-0 view of the same frames
lab = {}
with gzip.open(S + "hif_fine_v1/stage0/labels_v2.csv.gz", "rt") as f:
    for r in csv.DictReader(f): lab[r["filename"]] = r
spl = {}
with gzip.open(S + "hif_fine_v1/stage0/frames_split_labels.csv.gz", "rt") as f:
    for r in csv.DictReader(f): spl[r["filename"]] = r["split"]
st = C(); cross = C()
for r in R:
    l = lab.get(r["filename"]); st[l["label_status"] if l else "absent"] += 1
    cross[(r["split"], spl.get(r["filename"], "?"))] += 1
print("\nstage-0 label status of hif_merged frames:", dict(st))
print("team split (hif_merged) x stage-0 split:", dict(cross))
# raw truth vs stage-0 corrected truth: offset size
off = [math.hypot(float(lab[r["filename"]]["shift_e_m"]), float(lab[r["filename"]]["shift_n_m"])) for r in R if r["filename"] in lab and lab[r["filename"]]["shift_e_m"] not in ("", "nan")]
if off: print("stage-0 measured map shift on hif_merged frames (truth in hif_merged is NOT corrected): median %.1f m, p90 %.1f m, n %d" % (np.median(off), np.percentile(off, 90), len(off)))
# site leakage: team splits vs 15 km clusters
pos = collections.defaultdict(list)
for r in R: pos[(r["site"], r["split"])].append((float(r["lat_gtruth"]), float(r["lon_gtruth"])))
cent = {k: (np.mean([p[0] for p in v]), np.mean([p[1] for p in v])) for k, v in pos.items()}
def km(a, b): return 6371 * 2 * math.asin(math.sqrt(math.sin(math.radians(b[0] - a[0]) / 2) ** 2 + math.cos(math.radians(a[0])) * math.cos(math.radians(b[0])) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2))
close = sorted((km(cent[a], cent[b]), a, b) for a in cent for b in cent if a < b and a[1] != b[1])
print("closest site pairs across team splits:", [(round(d, 1), a, b) for d, a, b in close[:6]])
# image properties sample
import cv2
smp = [R[i] for i in np.random.default_rng(0).choice(len(R), 300, replace=False)]
dt = C(); lv = []
for r in smp:
    a = cv2.imread(H + r["image"], cv2.IMREAD_UNCHANGED)
    if a is None: dt["unreadable"] += 1; continue
    dt["%s %dx%d" % (a.dtype, a.shape[1], a.shape[0])] += 1; lv.append(len(np.unique(a)))
print("\nimage sample (300): %s | distinct grey levels median %d" % (dict(dt), np.median(lv)))
# other pools
for name, p in (("hif_fine_v1 manifest", S + "hif_fine_v1/manifest.csv"),):
    if os.path.exists(p):
        X = list(csv.DictReader(open(p))); print("%s: %d rows; frames shared with hif_merged %d" % (name, len(X), len({x.get("frame") for x in X} & fr)))
ms = [r for r in csv.DictReader(open(S + "Merged-Split/metadata.csv")) if r["source"] in ("hif_final", "hytes2boson_out")]
print("Merged-Split hif part: %d rows; registration %s" % (len(ms), dict(C(r["registration"] for r in ms))))
