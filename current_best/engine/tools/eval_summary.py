"""Summary of a full_v eval run: one row per set and mode, then totals per group (held out / seen / d1). Accuracy = points / 10 / frames
(run_local.py's own number). python tools/eval_summary.py <eval dir> <tag>"""
import json, sys
from collections import defaultdict
from pathlib import Path

ev, tag = Path(sys.argv[1]), sys.argv[2]
rows, tot = [], defaultdict(lambda: [0, 0.0, 0, 0])
for f in sorted((ev / "results" / tag).glob("*.jsonl")):
    s, mode = f.stem.rsplit("_", 1)
    r = [json.loads(l) for l in open(f) if l.strip()]
    if not r:
        continue
    meta = json.load(open(ev / "sets" / s / "set.json"))
    n, pts = len(r), sum(x["points"] for x in r)
    ans, wrong, over = sum(x["status"] == "match" for x in r), sum(x["points"] == -20 for x in r), sum(bool(x["over"]) for x in r)
    sec = sorted((x.get("debug") or {}).get("t_total", x["seconds"]) for x in r)     # A4: t_total excludes shadow arms (job B)
    rows.append(f"| {s} | {mode} | {meta['group']} | {n}/{meta['frames']} | {pts / 10 / n:.4f} | {ans} | {wrong} | {sec[n // 2]:.1f} | {over} |")
    t = tot[(meta["group"], mode)]
    t[0] += n; t[1] += pts; t[2] += ans; t[3] += wrong
print(f"# full_v eval, run {tag}\n\n| set | mode | group | frames | accuracy | answered | wrong | median s | over 30 s |\n|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
print("\n| group | mode | frames | accuracy | answered | wrong |\n|---|---|---|---|---|---|")
for (g, mode), (n, pts, ans, wrong) in sorted(tot.items()):
    print(f"| {g} | {mode} | {n} | {pts / 10 / n:.4f} | {ans} | {wrong} |")
