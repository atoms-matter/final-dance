"""Looks test report: arms looks_tail (A) and looks_top (B) against looks_off, paired per frame, per set and per height band, plus the
truth-masked impostor runs (any `match` there is a false accept). Decision rule fixed before the run (docs/handoff/full_v-looks-test.md):
an arm is kept only if it gains points on the held-out sets with no new wrong answer and no new false accept.
  python tools/looks_report.py <eval dir>"""
import json, math, os, sys
from collections import defaultdict

E = sys.argv[1]
ARMS = ("looks_tail", "looks_top")
HELD = ("P4_test300", "20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease",
        "20231012t161514_BrazoriaTX", "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA")
OTHER = ("d1raw", "HN120raw", "20190501t210017_YoloCA")
BANDS = [(0, 150), (150, 300), (300, 1000), (1000, 1e9)]


def load(tag, s):
    f = f"{E}/results/{tag}/{s}_exact.jsonl"
    return {json.loads(l)["filename"]: json.loads(l) for l in open(f)} if os.path.exists(f) else {}


def sign_p(g, l):
    n, k = g + l, min(g, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmp(arm, sets, label, band=None):
    n = po = pa = g = l = wo = wa = 0
    for s in sets:
        O, A = load("looks_looks_off", s), load(f"looks_{arm}", s)
        for k, o in O.items():
            a = A.get(k)
            if a is None or (band and not band[0] <= o["alt"] < band[1]):
                continue
            n += 1; po += o["points"]; pa += a["points"]; g += a["points"] > o["points"]; l += a["points"] < o["points"]
            wo += o["points"] == -20; wa += a["points"] == -20
    if n == 0:
        return f"| {label} | 0 | | | | | |"
    return f"| {label} | {n} | {po / 10 / n:.4f} | {pa / 10 / n:.4f} | {(pa - po) / 10 / n:+.4f} | {g} / {l} (p {sign_p(g, l):.3f}) | {wo} -> {wa} |"


for arm in ARMS:
    print(f"\n## {arm} vs looks_off (exact)\n")
    print("| sets | frames | off | arm | diff | better / worse | wrong off -> arm |\n|---|---|---|---|---|---|---|")
    print(cmp(arm, HELD, "**held out (decides)**"))
    for lo, hi in BANDS:
        print(cmp(arm, HELD, f"held out {lo}-{hi:g} m", (lo, hi)))
    for s in HELD + OTHER:
        print(cmp(arm, [s], s))
    for s in OTHER:
        for lo, hi in BANDS:
            print(cmp(arm, [s], f"{s} {lo}-{hi:g} m", (lo, hi)))
print("\n## Truth-masked impostor runs (every spot within 1 km of the truth removed, map tokens too): any match is a false accept\n")
print("| arm | set | frames | false accepts | of which coarse-only (last answer) |\n|---|---|---|---|---|")
for arm in ("looks_off",) + ARMS:
    for s in ("d1raw", "HN120raw"):
        R = load(f"looks_{arm}_masked", s)
        fa = [r for r in R.values() if r["status"] == "match"]
        print(f"| {arm} | {s} | {len(R)} | {len(fa)} | {sum(r['why'] == 'last_answer' for r in fa)} |")
print("\nRule: keep an arm only if held out gains points, wrong answers do not rise, and masked false accepts do not rise.")
