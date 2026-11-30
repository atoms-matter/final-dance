"""Merge the logging run's records and fit the abstention layer on them, three folds in parallel (CPU).
  python fit.py ROOT PROCS      ROOT = the logging folder; reads ROOT/logs/<task>/rec.jsonl for every done task
Groups (the report's --group site = leave-one-site-out inside the fit): one per HyTES set, d1 east and d1 west (frame-level d1 halves share
ground, so d1 is split by place: east/west of the median longitude with a 200 m gap). HN120 (masked) and P4 are scored, never fitted.
  fold1  fit: HyTES sets seen by coarse training + d1 west     score: HyTES held-out sets + d1 east + HN120 masked + P4
  fold2  fit: HyTES sets seen by coarse training + d1 east     score: HyTES held-out sets + d1 west + HN120 masked + P4
  final  fit: every HyTES set + both d1 halves                 score: HN120 masked + P4 (d1 is in the fit: no held-out score of its own)
Each of a set's modes (exact, wrong, neg) is its own folder, so the report lists them separately. -> ROOT/fit/{abstain_*.md, ev_*.json, ...}"""
import csv, json, math, os, subprocess, sys
from pathlib import Path
ROOT, PROCS = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24
B = Path("/scratch/yashm.iitp/full_v/eval")
REPO = Path(os.environ.get("REPO", "/scratch/yashm.iitp/full_v/repo_abst"))
M, OUT = ROOT / "merged", ROOT / "fit"
M.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
tasks = [l.split("\t") for l in open(ROOT / "tasks.tsv").read().splitlines() if l.strip()]
done = {p.name for p in (ROOT / "done").iterdir()}
meta = {}
for s in {t[1] for t in tasks}:
    meta[s] = {r["filename"][-40:]: r for r in csv.DictReader(open(B / "sets" / s / "metadata.csv"))}
lon = sorted(float(r["lon_gtruth"]) for r in meta["d1"].values())
med = lon[len(lon) // 2]
gap = 100.0 / (111320.0 * math.cos(math.radians(float(next(iter(meta["d1"].values()))["lat_gtruth"]))))     # +-100 m: a 200 m gap
group_of = {s: json.load(open(B / "sets" / s / "set.json"))["group"] for s in meta}
buckets, dropped = {}, 0
for name, s, mode, _, _ in tasks:
    if name not in done:
        continue
    for line in open(ROOT / "logs" / name / "rec.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        site = s
        if s == "d1":
            x = float(meta["d1"][r["key"]]["lon_gtruth"]) - med
            if abs(x) <= gap:
                dropped += 1
                continue
            site = "d1_east" if x > 0 else "d1_west"
        r["site"] = site
        buckets.setdefault((site, mode), []).append(r)
dirs = {}
for (site, mode), rs in buckets.items():
    d = M / f"{site}__{mode}"; d.mkdir(exist_ok=True)
    (d / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    dirs[(site, mode)] = str(d)
print(f"{sum(map(len, buckets.values()))} records in {len(dirs)} folders; d1 frames inside the 200 m gap dropped: {dropped}", flush=True)
hy = [s for s in meta if s[:2] == "20"]
seen = [s for s in hy if group_of[s] == "seen by coarse training"]
held = [s for s in hy if group_of[s] != "seen by coarse training"]
sel = lambda sites, modes: [dirs[(s, m)] for s in sites for m in modes if (s, m) in dirs]
ALL = ("exact", "wrong", "neg")
extra = sel(["HN120"], ["masked"]) + sel([s for s in meta if s.startswith("P4")], ["exact"])
folds = dict(
    fold1=(sel(seen + ["d1_west"], ALL), sel(held + ["d1_east"], ALL) + extra),
    fold2=(sel(seen + ["d1_east"], ALL), sel(held + ["d1_west"], ALL) + extra),
    final=(sel(hy + ["d1_west", "d1_east"], ALL), extra))
env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", ABST_PROCS=str(max(2, PROCS // 3)),
           PYTHONPATH=f"{REPO}:{REPO}/fine_bs:{REPO}/fine_bs/scripts")
procs = []
for k, (fit, score) in folds.items():
    cmd = [sys.executable, str(REPO / "eval/abstain_report.py"), "--ev", "--hard-negs", "--group", "site", "--rescue-wrong", "0.01", "--lean",
           "--const", '{"ms_win": 124, "coarse_mult": 4.0}', "--fit", *fit, "--score", *score,
           "--save-model", str(OUT / f"ev_{k}.json"), "--md", str(OUT / f"abstain_{k}.md")]
    print(k, "fit", len(fit), "folders, score", len(score), flush=True)
    procs.append((k, subprocess.Popen(cmd, env=env, cwd=REPO, stdout=subprocess.DEVNULL, stderr=open(OUT / f"fit_{k}.txt", "w"))))
bad = [k for k, p in procs if p.wait() != 0]
print("fit finished", "FAILED: " + ",".join(bad) if bad else "ok", flush=True)
sys.exit(1 if bad else 0)
