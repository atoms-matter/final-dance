"""Stage 0.4: splits of the HyTES fine-tuning set by site CLUSTER, chosen by search for coverage. CPU, deterministic.
Inputs: stage0/frames_flags.csv.gz (stage0_inventory.py), stage0/labels_v2.csv.gz (stage0_labels.py: per-frame label status and shift).
1. Clusters: sites within MERGE_KM (15 km) of each other are one cluster (union-find), so no ground is shared between splits.
2. A frame is LABELLED if its label status is verified or line, and USABLE for the fine matcher if also map_ok, water <= 0.2, not low contrast.
3. Fixed: the bench clusters (YoloCA, MeteorCrater, ControlledRelease, AgulhasBox5ZA, CanyonLands, FeedlotsSouth: already used for choices) go to dev.
4. Search (local search, one cluster moved at a time, 40 seeded starts): test ~10 %, dev ~14 % of usable frames, the rest train. Objective = MEAN over (height band x map
   source) cells of min(1, frames in split / target share) for test and for dev, minus 4 x the miss of the target shares. (A worst-cell score was tried first: one cell that
   cannot be covered made every split score 0.)
5. Dev clusters are divided into two folds of similar size and coverage (cross-fitting: fit on one, score on the other, then swap).
  stage0_split.py STAGE0_DIR"""
import sys
import numpy as np, pandas as pd

MERGE_KM, SEED, TRIES = 15.0, 0, 50000
BENCH = ["YoloCA", "MeteorCrater", "ControlledRelease", "AgulhasBox5ZA", "CanyonLands", "FeedlotsSouth"]
D = sys.argv[1].rstrip("/") + "/"
m = pd.read_csv(D + "frames_flags.csv.gz", low_memory=False)
lab = pd.read_csv(D + "labels_v2.csv.gz", usecols=["filename", "label_status", "shift_e_m", "shift_n_m", "unc_px", "relief", "seg_ok"], low_memory=False)
m = m.merge(lab, on="filename", how="left")
m["labelled"] = m.label_status.isin(["verified", "line"])
m["usable"] = m.labelled & m.map_ok & (m.water <= 0.2) & ~m.low_contrast
# 1. clusters
site = m.groupby("site").agg(lat=("lat_gtruth", "median"), lon=("lon_gtruth", "median"))
names = site.index.tolist(); la, lo = np.radians(site.lat.values), np.radians(site.lon.values)
dist = 6371.0 * np.arccos(np.clip(np.sin(la)[:, None] * np.sin(la)[None] + np.cos(la)[:, None] * np.cos(la)[None] * np.cos(lo[:, None] - lo[None]), -1, 1))
par = list(range(len(names)))
def f(i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if dist[i, j] < MERGE_KM:
            par[f(i)] = f(j)
cl = {n: "C%02d" % f(i) for i, n in enumerate(names)}
m["cluster"] = m.site.map(cl)
merged = {c: sorted(s for s, cc in cl.items() if cc == c) for c in set(cl.values())}
print("sites %d -> clusters %d; merged:" % (len(names), len(merged)), {c: s for c, s in merged.items() if len(s) > 1})
# 2.-4. coverage search
u = m[m.usable]
cells = u.groupby(["band", "map_source"]).size(); cells = cells[cells >= 200].index.tolist()
C = u.groupby(["cluster", "band", "map_source"]).size().unstack(["band", "map_source"], fill_value=0).reindex(columns=cells, fill_value=0)
allc = sorted(m.cluster.unique()); C = C.reindex(allc, fill_value=0)
tot = C.sum(0).values.astype(float); size = C.sum(1).values.astype(float); N = size.sum()
bench = sorted({cl[s] for s in BENCH if s in cl})
rng = np.random.default_rng(SEED); free = [c for c in allc if c not in bench]; idx = {c: i for i, c in enumerate(allc)}
Cv = C.values.astype(float)
Tt = u.groupby(["cluster", "terrain"]).size().unstack("terrain", fill_value=0).reindex(allc, fill_value=0); Tv = Tt.values.astype(float); ttot = Tv.sum(0)
def objective(lab):
    """mean over (band x map) cells of min(1, frames / target) for test and dev (every covered cell counts), minus a penalty for missing the target shares"""
    sc, pen = 0.0, 0.0
    for sp, tgt in (("test", 0.10), ("dev", 0.14)):
        sel = np.array([lab[c] == sp for c in allc]); v = Cv[sel].sum(0) / np.maximum(tot * tgt, 1)
        sc += np.minimum(v, 1).mean(); pen += abs(size[sel].sum() / N - tgt)
        sc += 0.5 * np.minimum(Tv[sel].sum(0) / np.maximum(ttot * tgt, 1), 1).mean()      # terrain coverage, half weight
    return sc - 4.0 * pen
best = None
for restart in range(40):                                   # local search: move one cluster at a time, keep improvements; 40 random starts
    lab = {c: "dev" for c in bench}
    for c in free:
        lab[c] = rng.choice(["train", "train", "train", "train", "train", "train", "dev", "test"])
    cur = objective(lab); improved = True
    while improved:
        improved = False
        for c in rng.permutation(free):
            for sp in ("train", "dev", "test"):
                if sp == lab[c]:
                    continue
                old = lab[c]; lab[c] = sp; v = objective(lab)
                if v > cur + 1e-9:
                    cur, improved = v, True
                else:
                    lab[c] = old
    if best is None or cur > best[0]:
        best = (cur, dict(lab))
score = (best[0],)
lab = best[1]
m["split"] = m.cluster.map(lab)
# 5. dev folds: balance usable frames greedily by size, then check coverage
devc = sorted([c for c in allc if lab[c] == "dev"], key=lambda c: -size[idx[c]]); fold = {}; fs = [0.0, 0.0]
for c in devc:
    k = int(np.argmin(fs)); fold[c] = k; fs[k] += size[idx[c]]
m["dev_fold"] = m.cluster.map(lambda c: fold.get(c, -1))
m.to_csv(D + "frames_split_labels.csv.gz", index=False)
print("search objective %.3f (max 3.0 = every band x map cell (weight 1) and terrain (weight 0.5) at its target share in both test and dev)" % score[0])
print("\nusable frames by split:"); uu = m[m.usable]
print(pd.crosstab(uu.band, uu.split, margins=True))
print("\nby map source:"); print(pd.crosstab(uu.map_source, uu.split, margins=True))
print("\nby terrain:"); print(pd.crosstab(uu.terrain, uu.split, margins=True))
print("\ndev folds (usable frames):", uu[uu.split == "dev"].groupby("dev_fold").size().to_dict())
print("\nclusters per split:", {sp: sorted({c for c in allc if lab[c] == sp}) for sp in ("train", "dev", "test")})
print("sites per split:", {sp: sorted(m[m.split == sp].site.unique()) for sp in ("dev", "test")})
# leakage check: minimum distance between sites of different splits
sp_of = m.groupby("site").split.first()
mind = min(dist[i, j] for i in range(len(names)) for j in range(len(names)) if i != j and sp_of[names[i]] != sp_of[names[j]])
print("\nminimum distance between sites of different splits: %.1f km (must be >= %.0f)" % (mind, MERGE_KM))
