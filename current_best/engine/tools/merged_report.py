"""Score report of the merged pipeline against a baseline run, frame by frame (same comparison as tools/looks_report.py).

Pass rule, fixed before the run (the looks test's rule). The merged pipeline passes only if all of these hold:
  1. held-out sets (P4 test + 6 HyTES flights): no loss on the sign test (p < 0.05 with more frames worse than better);
  2. held-out sets: no more wrong answers (answers over 8 sigma, -20 points) than the baseline;
  3. truth-masked runs: no more false accepts than the baseline (any `match` there is a false accept);
  4. d1raw and HN120raw: no loss on the sign test.
No pass is a report for the user to read, not an automatic change to any setting.
  python tools/merged_report.py <eval dir> [--tag merged] [--base looks_looks_top]"""
import argparse
import json
import math
import os

HELD = ("P4_test300", "20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease",
        "20231012t161514_BrazoriaTX", "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA")
OTHER = ("d1raw", "HN120raw", "20190501t210017_YoloCA")
MASKED = ("d1raw", "HN120raw")
BANDS = [(0, 150), (150, 300), (300, 1000), (1000, 1e9)]
FAR = -20


def load(eval_dir, tag, s):
    f = f"{eval_dir}/results/{tag}/{s}_exact.jsonl"
    if not os.path.exists(f):
        return {}
    return {r["filename"]: r for r in map(json.loads, open(f))}


def sign_p(better, worse):
    n, k = better + worse, min(better, worse)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def compare(eval_dir, tag, base, sets, band=None):
    """Frames present in both runs, optionally in one height band. -> dict of counts, or None when no frame is shared."""
    t = dict(n=0, base=0.0, new=0.0, better=0, worse=0, wrong_base=0, wrong_new=0, missing=0)
    for s in sets:
        B, N = load(eval_dir, base, s), load(eval_dir, tag, s)
        for k, b in B.items():
            a = N.get(k)
            if a is None:
                t["missing"] += 1
                continue
            if band and not band[0] <= b["alt"] < band[1]:
                continue
            t["n"] += 1
            t["base"] += b["points"]
            t["new"] += a["points"]
            t["better"] += a["points"] > b["points"]
            t["worse"] += a["points"] < b["points"]
            t["wrong_base"] += b["points"] == FAR
            t["wrong_new"] += a["points"] == FAR
    return t if t["n"] else None


def row(label, t):
    if t is None:
        return f"| {label} | 0 | | | | | |"
    n = t["n"]
    return (f"| {label} | {n} | {t['base'] / 10 / n:.4f} | {t['new'] / 10 / n:.4f} | {(t['new'] - t['base']) / 10 / n:+.4f} | "
            f"{t['better']} / {t['worse']} (p {sign_p(t['better'], t['worse']):.3f}) | {t['wrong_base']} -> {t['wrong_new']} |")


def lost(t):
    return t is None or (t["worse"] > t["better"] and sign_p(t["better"], t["worse"]) < 0.05)


def pct(v, q):
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_dir")
    ap.add_argument("--tag", default="merged")
    ap.add_argument("--base", default="looks_looks_top")
    a = ap.parse_args()
    E, tag, base = a.eval_dir, a.tag, a.base
    cmp = lambda sets, band=None: compare(E, tag, base, sets, band)

    held = cmp(HELD)
    fa = {}
    for name, t in (("base", f"{base}_masked"), ("new", f"{tag}_masked")):
        fa[name] = {s: [r for r in load(E, t, s).values() if r["status"] == "match"] for s in MASKED}
    fa_rows = {s: (len(load(E, f"{base}_masked", s)), len(load(E, f"{tag}_masked", s))) for s in MASKED}
    fa_base, fa_new = sum(map(len, fa["base"].values())), sum(map(len, fa["new"].values()))
    masked_complete = all(n and b == n for b, n in fa_rows.values())
    rules = [
        ("Held-out sets: no sign-test loss", not lost(held)),
        ("Held-out sets: wrong answers do not rise", held is not None and held["wrong_new"] <= held["wrong_base"]),
        ("Truth-masked: false accepts do not rise", masked_complete and fa_new <= fa_base),
        ("d1raw: no sign-test loss", not lost(cmp(["d1raw"]))),
        ("HN120raw: no sign-test loss", not lost(cmp(["HN120raw"]))),
    ]
    print(f"# Merged pipeline ({tag}) against {base}\n")
    print(f"**Verdict: {'PASS' if all(ok for _, ok in rules) else 'NO PASS'}**\n")
    print("| rule | result |\n|---|---|")
    for name, ok in rules:
        print(f"| {name} | {'pass' if ok else 'NO PASS'} |")
    missing = sum(t["missing"] for t in (cmp([s]) for s in HELD + OTHER) if t)
    if missing or not masked_complete:
        print(f"\n**Incomplete run:** {missing} baseline frames have no merged result; masked frames (baseline, merged): {fa_rows}.")

    print("\n## Scores, frame by frame\n")
    print("Score = points / (10 x frames). Wrong = answers over 8 sigma (-20 points).\n")
    print("| sets | frames | baseline | merged | change | better / worse | wrong |\n|---|---|---|---|---|---|---|")
    print(row("**held out**", held))
    for lo, hi in BANDS:
        print(row(f"held out {lo}-{hi:g} m", cmp(HELD, (lo, hi))))
    for s in HELD + OTHER:
        print(row(s, cmp([s])))
    for s in OTHER:
        for lo, hi in BANDS:
            print(row(f"{s} {lo}-{hi:g} m", cmp([s], (lo, hi))))

    print("\n## Truth-masked runs\n")
    print("The map within 1 km of the truth is removed, so any `match` is a false accept. Last answer = a coarse-only answer from the z gate.\n")
    print("| set | frames (baseline / merged) | false accepts baseline | merged | merged, last answer |\n|---|---|---|---|---|")
    for s in MASKED:
        print(f"| {s} | {fa_rows[s][0]} / {fa_rows[s][1]} | {len(fa['base'][s])} | {len(fa['new'][s])} | {sum(r['why'] == 'last_answer' for r in fa['new'][s])} |")
    print(f"| **all** | | **{fa_base}** | **{fa_new}** | |")

    print("\n## Time per frame (s, PARAM at K workers per GPU, not Orin timings)\n")
    print("| stage | baseline median | merged median | baseline p90 | merged p90 |\n|---|---|---|---|---|")
    sets = HELD + OTHER
    runs = {n: [r for s in sets for r in load(E, t, s).values()] for n, t in (("base", base), ("new", tag))}
    for label, get in (("coarse", lambda r: r["debug"].get("t_coarse")), ("fine", lambda r: r["debug"].get("t_fine")),
                       ("fallback", lambda r: r["debug"].get("t_fallback")), ("total", lambda r: r["seconds"])):
        v = {n: sorted(x for x in map(get, rs) if x is not None) for n, rs in runs.items()}
        print(f"| {label} | {pct(v['base'], .5):.2f} | {pct(v['new'], .5):.2f} | {pct(v['base'], .9):.2f} | {pct(v['new'], .9):.2f} |")
    print(f"\nFrames over 27 s: baseline {sum(r['seconds'] > 27 for r in runs['base'])} of {len(runs['base'])}, merged {sum(r['seconds'] > 27 for r in runs['new'])} of {len(runs['new'])}.")


if __name__ == "__main__":
    main()
