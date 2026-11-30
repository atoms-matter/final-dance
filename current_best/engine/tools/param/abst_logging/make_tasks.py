"""Task list for the abstention logging run on PARAM: the eval sets full_v already has preprocessed (/scratch/yashm.iitp/full_v/eval).
  exact     every set but HN120 (HN120 is only run masked)
  wrong     d1 and the 9 HyTES sets (heading 10 deg, scale 10 %: run_local.py --wrong)
  neg       30 % of every HyTES set and of d1 (search centre moved 5.5-7.5 km: the true spot is out of reach)
  masked    HN120 with the map within 1 km of the truth removed (Nadir's hard negatives): run_local.py --mask-truth-m 1000 --negative
Tasks of at most CH frames, heaviest first. -> tasks.tsv: name, set, mode, keys file, run_local flags."""
import csv, hashlib, json, math, os, sys
B = "/scratch/yashm.iitp/full_v/eval"
A = sys.argv[1]
CH = int(sys.argv[2]) if len(sys.argv) > 2 else 50
SKIP = {"d1raw", "HN120raw"}
sets = sorted(s for s in os.listdir(f"{B}/sets") if s not in SKIP)
hy = [s for s in sets if s[:2] == "20"]
order = lambda s: (0 if s.startswith("P4") else 1 if s == "d1" else 2, s)
def keys(s):
    return [r["filename"] for r in csv.DictReader(open(f"{B}/sets/{s}/metadata.csv"))]
def pick(ks, share, salt):
    n = max(1, math.ceil(len(ks) * share))
    return sorted(ks, key=lambda k: hashlib.md5((salt + k).encode()).hexdigest())[:n]
jobs = []   # (set, mode, keys, flags)
for s in sets:
    ks = keys(s)
    if s != "HN120":
        jobs.append((s, "exact", ks, "--prior-sc"))
    if s == "d1" or s in hy:
        jobs.append((s, "wrong", ks, "--prior-sc --wrong"))
        jobs.append((s, "neg", pick(ks, 0.3, "neg"), "--negative"))
    if s == "HN120":
        jobs.append((s, "masked", ks, "--prior-sc --mask-truth-m 1000 --negative"))
jobs.sort(key=lambda j: (order(j[0]), {"wrong": 0, "exact": 1, "masked": 2, "neg": 3}[j[1]], j[0]))
os.makedirs(f"{A}/keys", exist_ok=True)
rows, n = [], 0
for s, mode, ks, flags in jobs:
    for i in range(0, len(ks), CH):
        name = f"{s[:30]}_{mode}_{i // CH:02d}"
        open(f"{A}/keys/{name}.txt", "w").write("\n".join(ks[i:i + CH]) + "\n")
        rows.append("\t".join([name, s, mode, f"{A}/keys/{name}.txt", flags]))
    n += len(ks)
open(f"{A}/tasks.tsv", "w").write("\n".join(rows) + "\n")
print(f"{len(rows)} tasks, {n} frames:", {m: sum(len(j[2]) for j in jobs if j[1] == m) for m in ("exact", "wrong", "neg", "masked")})
