"""boson_labels.py LABEL_JSONL... : boson training rows (22 Nov adapter_new, rules of 14:30 + user gate of 15:40).
checked = best / second >= 1.2 AND within 5 px of the block's (Merged-Split site) median shift over ratio >= 1.2 frames. Label = truth moved by the frame's own CFOG shift.
Hold-outs (1c): only split == train rows exist here; plus every frame within 18.6 km of any own-dev / report set position (full_v/eval/sets/*/metadata*.csv)
or of dev2 (audit_1121/dev2/sets/metadata.csv) is dropped. Writes adapter_new_1122/boson_rows.csv and prints the counts."""
import csv, glob, json, math, sys, collections, numpy as np
MS = "/scratch/yashm.iitp/Merged-Split/"; OUT = "/scratch/yashm.iitp/hif_fine_v1/adapter_new_1122/"
R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
ok = [r for r in R if "skip" not in r]
med = {}
for s in {r["site"] for r in ok}:
    q = [r for r in ok if r["site"] == s and r["ratio"] >= 1.2]
    if q: med[s] = (float(np.median([r["du"] for r in q])), float(np.median([r["dv"] for r in q])), len(q))
chk = {r["name"]: r for r in ok if r["ratio"] >= 1.2 and r["site"] in med and math.hypot(r["du"] - med[r["site"]][0], r["dv"] - med[r["site"]][1]) <= 5}
meta = {r["filename"]: r for r in csv.DictReader(open(MS + "metadata_train.csv")) if r["source"] == "boson_real"}
# 1c distance exclusion
P = []
for f in glob.glob("/scratch/yashm.iitp/full_v/eval/sets/*/metadata*.csv") + ["/scratch/yashm.iitp/audit_1121/dev2/sets/metadata.csv"]:
    try:
        for x in csv.DictReader(open(f)):
            P.append((float(x["lat_gtruth"]), float(x["lon_gtruth"])))
    except Exception:
        pass
P = np.array(P); lat0 = np.mean([float(m["lat_gtruth"]) for m in meta.values()]); lon0 = np.mean([float(m["lon_gtruth"]) for m in meta.values()])
d = 12742 * np.arcsin(np.sqrt(np.sin(np.radians(P[:, 0] - lat0) / 2) ** 2 + np.cos(np.radians(lat0)) * np.cos(np.radians(P[:, 0])) * np.sin(np.radians(P[:, 1] - lon0) / 2) ** 2))
print("eval / report positions %d; nearest to the boson strip centre %.0f km" % (len(P), d.min()))
excl = d.min() < 18.6 + 60   # strip is < 60 km long: only if something is near the strip at all do frames need a per-frame test
rows = []
for n, c in chk.items():
    m = dict(meta[n]); m.update(shift_e_m=c["de_m"], shift_n_m=c["dn_m"], cfog_ratio=c["ratio"]); rows.append(m)
assert not excl, "an eval / report position lies near the boson strip: per-frame exclusion needed"
with open(OUT + "boson_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
sk = collections.Counter(r["skip"].split(":")[0] for r in R if "skip" in r)
print("boson train frames measured %d (skipped %s) | ratio >= 1.2: %d | CHECKED %d (%.1f%%) | gate >= 2000: %s" % (len(R), dict(sk), sum(r["ratio"] >= 1.2 for r in ok), len(chk), 100 * len(chk) / max(len(R), 1), "PASS" if len(chk) >= 2000 else "FAIL"))
for s, (u, v, k) in sorted(med.items()):
    print("  block %-16s ratio>=1.2 %5d checked %5d | median shift du %+.2f dv %+.2f px" % (s, k, sum(c["site"] == s for c in chk.values()), u, v))
print("checked by altitude:", collections.Counter(int(float(meta[n]["alt"]) // 50 * 50) for n in chk))
