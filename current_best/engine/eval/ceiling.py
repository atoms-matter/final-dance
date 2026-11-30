"""Ceiling of the decision layer: what any rule could gain from the candidates one end-to-end run already logged. No GPU, reads the truth.

  python eval/ceiling.py RESULTS_ROOT --tag <tag> --metadata-root SETS_ROOT [--sets a b ...]
  python eval/ceiling.py --selfcheck

Per set and per height band, every frame falls in one row:
  rescue   unanswered, a valid candidate (geometry ok, >= 12 inliers) lies within 8 sigma: an oracle picking the best one gains its points
  coarse   unanswered, no such candidate, but coarse Q1[0] is within 8 sigma (only a coarse-only answer could gain)
  none     unanswered, nothing right anywhere: out of reach of any decision layer
  switch   answered (not wrong), a valid candidate would score more: oracle gain = the difference
  veto     answered wrong (-20): declining gains 20, switching to a right candidate gains more
  kept     answered, already the best available
Ceiling = points + all gains. Valid candidates are the rescue rules' own pool (autoresearch/score.py MIN_INL, ok flag).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "autoresearch")]

BANDS = [(0, 150), (150, 300), (300, 1000), (1000, 2000), (2000, 1e9)]
MIN_INL = 12
ROWS = ("rescue", "coarse", "none", "switch", "veto", "kept")


def points(err, sig):
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if err <= k * sig:
            return p
    return -20


def classify(pts, answered, cand_errs, q1_err, sig):
    """pts: the run's points for the frame. cand_errs: errors (m) of the valid candidates. -> (row, oracle gain in points)."""
    best = max((points(e, sig) for e in cand_errs), default=-20)
    right = any(e <= 8 * sig for e in cand_errs)
    if not answered:
        if right:
            return "rescue", best
        if q1_err is not None and q1_err <= 8 * sig:
            return "coarse", points(q1_err, sig)
        return "none", 0
    if pts == -20:
        return "veto", max(best, 0) + 20
    return ("switch", best - pts) if best > pts else ("kept", 0)


def run(results, tag, meta_root, sets=None):
    import corro_safe_e2e as E
    proj = E.Proj()
    out = defaultdict(lambda: dict(n=0, pts=0, **{f"{r}_{k}": 0 for r in ROWS for k in ("n", "gain")}))
    for f in sorted(Path(results, tag).glob("*_exact.jsonl")):
        s = f.name[: -len("_exact.jsonl")]
        tf = Path(meta_root) / s / "metadata.csv"
        if (sets and s not in sets) or not tf.exists():
            continue
        gt = {r["filename"]: r for r in csv.DictReader(open(tf))}
        for r in map(json.loads, open(f)):
            g = gt.get(r["filename"])
            co = (r.get("debug") or {}).get("coarse")
            if g is None or not co:
                continue
            xy = proj.for_frame(co)
            if xy is None:
                continue
            sig = E.sigma(r["alt"], float(g["cam_fx"]))
            t = xy(float(g["lat_gtruth"]), float(g["lon_gtruth"]))
            dist = lambda p: ((p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2) ** 0.5
            errs = [dist(c["pos"]) for c in E.candidates(r["debug"].get("fine") or {}, co["q1"], xy)      # the rescue rules' own candidate pool
                    if c.get("ok") and c.get("pos") is not None and int(c.get("inliers") or 0) >= MIN_INL]
            pts = int(r.get("points") or 0)
            row, gain = classify(pts, r.get("status") == "match", errs, dist(co["q1"][0]) if co.get("q1") else None, sig)
            band = next(f"{lo}-{hi:g} m" for lo, hi in BANDS if lo <= r["alt"] < hi)
            for key in ((s, "all"), (s, band), ("ALL", "all"), ("ALL", band)):
                a = out[key]
                a["n"] += 1
                a["pts"] += pts
                a[f"{row}_n"] += 1
                a[f"{row}_gain"] += gain
    return out


def report(out):
    print("Cells: frames / oracle gain in score (points / (10 x frames of the row)).\n")
    print("| set | band | frames | score | ceiling | " + " | ".join(ROWS[:-1]) + " |")
    print("|---|---|---|---|---|" + "---|" * (len(ROWS) - 1))
    for (s, b), a in sorted(out.items()):
        n = a["n"]
        gain = sum(a[f"{r}_gain"] for r in ROWS)
        cells = " | ".join(f"{a[f'{r}_n']} / {a[f'{r}_gain'] / 10 / n:+.4f}" for r in ROWS[:-1])
        print(f"| {s} | {b} | {n} | {a['pts'] / 10 / n:.4f} | {(a['pts'] + gain) / 10 / n:.4f} | {cells} |")


def selfcheck():
    assert classify(0, False, [5.0, 300.0], 900.0, 8.0) == ("rescue", 10)
    assert classify(0, False, [300.0], 20.0, 8.0) == ("coarse", 3)
    assert classify(0, False, [], None, 8.0) == ("none", 0)
    assert classify(3, True, [5.0], None, 8.0) == ("switch", 7)
    assert classify(-20, True, [300.0], None, 8.0) == ("veto", 20)
    assert classify(-20, True, [10.0], None, 8.0) == ("veto", 26)
    assert classify(10, True, [5.0], None, 8.0) == ("kept", 0)
    print("ceiling selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?")
    ap.add_argument("--tag")
    ap.add_argument("--metadata-root")
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    selfcheck() if a.selfcheck else report(run(a.results, a.tag, a.metadata_root, a.sets))
