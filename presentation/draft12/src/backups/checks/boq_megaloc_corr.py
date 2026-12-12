"""How much do BoQ and MegaLoc agree? Per-photo correlation of their confidence (z) and of the true place's rank, plus top-5 overlap.

python3 -I boq_megaloc_corr.py <dir with per_frame_d1.csv and per_frame_dev2.csv>

Source: atoms-matter/ablations exp_desc_pca_bank/results/per_frame_{d1,dev2}.csv, arm "full" (= the submitted bank and code,
equal frame by frame to the 6 Dec A100 benchmark). No new compute.
  z_boq / z_megaloc / z_sweep: each search's own confidence for the photo (how far its best place stands above the rest).
  boq_rank / megaloc_rank / sweep_rank: rank of the first place near the truth in that search's list (empty = not in its top 20 -> 21).
"""
import csv, sys, math


def pearson(a, b):
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


spear = lambda a, b: pearson(ranks(a), ranks(b))
D = sys.argv[1].rstrip("/") + "/"
for s in ("d1", "dev2"):
    R = [r for r in csv.DictReader(open(D + f"per_frame_{s}.csv")) if r["arm"] == "full"]
    f = lambda c: [float(r[c]) for r in R]
    rk = lambda c: [int(r[c]) if r[c] else 21 for r in R]
    zb, zm, zs = f("z_boq"), f("z_megaloc"), f("z_sweep")
    rb, rm, rs = rk("boq_rank"), rk("megaloc_rank"), rk("sweep_rank")
    hb = [x <= 5 for x in rb]; hm = [x <= 5 for x in rm]
    both = sum(a and b for a, b in zip(hb, hm)); bo = sum(a and not b for a, b in zip(hb, hm))
    mo = sum(b and not a for a, b in zip(hb, hm)); nei = len(R) - both - bo - mo
    phi = pearson([float(x) for x in hb], [float(x) for x in hm])
    print(f"== {s}: {len(R)} photos")
    print(f"confidence z, Pearson:  BoQ-MegaLoc {pearson(zb, zm):.2f} | BoQ-token {pearson(zb, zs):.2f} | MegaLoc-token {pearson(zm, zs):.2f}")
    print(f"confidence z, Spearman: BoQ-MegaLoc {spear(zb, zm):.2f} | BoQ-token {spear(zb, zs):.2f} | MegaLoc-token {spear(zm, zs):.2f}")
    print(f"true-place rank, Spearman: BoQ-MegaLoc {spear(rb, rm):.2f} | BoQ-token {spear(rb, rs):.2f} | MegaLoc-token {spear(rm, rs):.2f}")
    print(f"top 5: both {both}, BoQ only {bo}, MegaLoc only {mo}, neither {nei}; phi {phi:.2f}; "
          f"either {both + bo + mo} ({(both + bo + mo) / len(R):.3f}), BoQ {sum(hb)}, MegaLoc {sum(hm)}")
