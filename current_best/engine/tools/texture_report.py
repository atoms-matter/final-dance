"""What a low_texture_min threshold would do, read from one run's logs (5 Dec; docs/TEXTURE_GUARD_RUNS.md).
Needs a run of code that logs debug.coarse.texture_share (PR 21 or later). The run itself must not block (low_texture_min null).
  python tools/texture_report.py <results/TAG> [--masked <results/TAG_masked>] [--skip d1raw,dev2]
--skip: sets left out of the threshold table (d1 / dev2 must not pick thresholds); they are still listed per set."""
import argparse
import glob
import json
import os

import numpy as np

BINS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
CUTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def load(folder):
    out = {}
    for p in sorted(glob.glob(f"{folder}/*_exact.jsonl")):
        rows = [json.loads(l) for l in open(p) if l.strip()]
        for r in rows:
            r["tex"] = ((r.get("debug") or {}).get("coarse") or {}).get("texture_share")
        out[os.path.basename(p)[:-len("_exact.jsonl")]] = [r for r in rows if r["tex"] is not None]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--masked"); ap.add_argument("--skip", default="d1raw,dev2")
    a = ap.parse_args()
    skip = set(a.skip.split(","))
    runs = load(a.run)
    if not any(runs.values()):
        raise SystemExit(f"no rows with debug.coarse.texture_share under {a.run}: was the run made with PR 21's code?")
    print("## Per set (texture_share)\n\n| set | frames | min | p5 | median | right answers below 0.5 |\n|---|---|---|---|---|---|")
    for s, rows in runs.items():
        t = np.array([r["tex"] for r in rows])
        print(f"| {s}{' (skip)' if s in skip else ''} | {len(t)} | {t.min():.2f} | {np.percentile(t, 5):.2f} | {np.median(t):.2f} | "
              f"{sum(r['points'] > 0 and r['tex'] < 0.5 for r in rows)} |")
    held = [r for s, rows in runs.items() if s not in skip for r in rows]
    masked = [r for rows in load(a.masked).values() for r in rows] if a.masked else []

    print("\n## By texture_share (sets not skipped)\n\n| share | frames | right (> 0 pts) | wrong (-20) | coarse rank 1 right | masked frames | masked answered |")
    print("|---|---|---|---|---|---|---|")
    for lo, hi in zip(BINS, BINS[1:]):
        b = [r for r in held if lo <= r["tex"] < hi]; m = [r for r in masked if lo <= r["tex"] < hi]
        print(f"| {lo:.1f}-{min(hi, 1):.1f} | {len(b)} | {sum(r['points'] > 0 for r in b)} | {sum(r['points'] == -20 for r in b)} | "
              f"{sum((r['debug'].get('coarse_r1_points') or 0) > 0 for r in b)} | {len(m)} | {sum(r['status'] == 'match' for r in m)} |")

    print("\n## Threshold sweep (sets not skipped). Points change = minus the points of the answers it would refuse.\n")
    print("| low_texture_min | scope coarse: answers refused | points change | scope all: answers refused | points change | "
          "masked false accepts removed (coarse / all) |\n|---|---|---|---|---|---|")
    for c in CUTS:
        co = [r for r in held if r["tex"] < c and r["status"] == "match" and r["why"] == "last_answer"]
        al = [r for r in held if r["tex"] < c and r["status"] == "match"]
        mc = sum(r["tex"] < c and r["status"] == "match" and r["why"] == "last_answer" for r in masked)
        ma = sum(r["tex"] < c and r["status"] == "match" for r in masked)
        print(f"| {c:.1f} | {len(co)} | {-sum(r['points'] for r in co):+d} | {len(al)} | {-sum(r['points'] for r in al):+d} | {mc} / {ma} |")
    print(f"\n{len(held)} frames read ({', '.join(sorted(skip))} skipped), {len(masked)} masked frames.")


if __name__ == "__main__":
    main()
