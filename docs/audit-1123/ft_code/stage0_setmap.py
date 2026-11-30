"""Stage 0 item 2: which existing pipeline-format sets (eval/sets) lie on which split of the NEW site clusters. Only dev / test sites are clean pipeline eval sets for any
checkpoint trained on the new train split. Writes stage0/pipeline_sets_split.csv (set, site, split, cluster, frames, alt range)."""
import glob, os, re, pandas as pd
B = "/scratch/yashm.iitp/full_v/eval/sets/"; W = "/scratch/yashm.iitp/hif_fine_v1/stage0/"
d = pd.read_csv(W + "frames_split_labels.csv.gz", low_memory=False, usecols=["site", "split", "source"])
cl = d.drop_duplicates("site").set_index("site")[["split"]]
sites = sorted(cl.index, key=len, reverse=True); rows = []
for s in sorted(os.listdir(B)):
    f = B + s + "/metadata.csv"
    if not os.path.exists(f) or s.endswith("_tc"):
        continue
    m = pd.read_csv(f); site = next((x for x in sites if x.lower() in s.lower()), None)
    if site is None and "old_" in s:   # old-id sets: the flight timestamp in the name identifies the source segment (checked: each matches exactly one site)
        t = re.search(r"old_(\d{8})(\d{6})", s); k1 = t.group(1) + "t" + t.group(2); k2 = "_".join([t.group(1)[:4], t.group(1)[4:6], t.group(1)[6:], t.group(2)])
        hit = d[d.source.str.contains(k1) | d.source.str.contains(k2)].site.unique()
        site = hit[0] if len(hit) == 1 else "?old"
    rows.append(dict(set=s, site=site, split=cl.split.get(site, "?") if site else "?", frames=len(m), alt_min=m.alt.min(), alt_max=m.alt.max()))
R = pd.DataFrame(rows); R.to_csv(W + "pipeline_sets_split.csv", index=False)
print(R.groupby("split").agg(sets=("set", "size"), frames=("frames", "sum")).to_string()); print(R[R.split.isin(["dev", "test", "?"])].to_string())
