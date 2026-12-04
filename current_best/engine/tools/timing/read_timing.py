"""2 Dec abstention timing read-out: per arm x mode x path, how long each stage takes.

  python tools/timing/read_timing.py OUTDIR

Path = what decided the frame: the row's `why` (fine, last_answer, fallback_guess, corro_safe, corroborate, corro_consensus, ...),
tagged with what the preset did to it: +veto (a fine answer dropped), +swap, +rescue2 (the v1.1 second path), +ivw4 (position moved).
Columns: frames, then median / max seconds of total, coarse, fine, hook (inside fine), rule build, rule apply, and median ms of each rule
step. "late" = frames at or above 26 s (the 27 s budget).
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def path(r):
    d = r.get("debug") or {}
    fr = d.get("final_rules") or {}
    p = str(r.get("why") or r.get("status"))
    for k, tag in (("veto", "+veto"), ("swap", "+swap"), ("second_rescue", "+rescue2"), ("position", "+ivw4")):
        if fr.get(k):
            p += tag
    return p


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return f"{st.median(v):.2f}" if v else "-"


def mx(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return f"{max(v):.1f}" if v else "-"


def main(out):
    files = sorted(Path(out).glob("*__*.jsonl"))
    if not files:
        sys.exit(f"no *__*.jsonl in {out}")
    steps = ("veto", "swap", "rescue", "rescue2", "consensus", "position")
    print("| arm | mode | path | frames | late | total med/max s | coarse | fine | hook | build | apply | " + " | ".join(f"{s} ms" for s in steps) + " |")
    print("|" + "---|" * (11 + len(steps)))
    for f in files:
        arm, mode = f.stem.split("__")
        g = defaultdict(list)
        for line in open(f):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            g[path(r)].append(r)
        for p, rs in sorted(g.items(), key=lambda kv: -len(kv[1])):
            D = [r.get("debug") or {} for r in rs]
            tot = [r.get("seconds") if r.get("seconds") is not None else d.get("t_total") for r, d in zip(rs, D)]
            T = [(d.get("final_rules") or {}).get("t") or {} for d in D]
            print(f"| {arm} | {mode} | {p} | {len(rs)} | {sum(1 for t in tot if isinstance(t, (int, float)) and t >= 26)} | "
                  f"{med(tot)} / {mx(tot)} | {med([d.get('t_coarse') for d in D])} | {med([d.get('t_fine') for d in D])} | "
                  f"{med([d.get('t_hook') for d in D])} | {med([d.get('t_rules_build') for d in D])} | {med([d.get('t_rules_apply') for d in D])} | "
                  + " | ".join(med([t.get(s) for t in T]) for s in steps) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
