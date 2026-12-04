"""Read the board A/B of ab_fast.sh: python3 ab_read.py /out/ab  -> the rule's four checks (see ab_fast.sh header) and a verdict."""
import json, re, statistics, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/out/ab")
REF, FAST = "endterm_ref_a0b11cc", (sys.argv[2] if len(sys.argv) > 2 else "the_chosen_one")


def rows(arm):
    p = root / arm / "run.jsonl"
    d = {}
    if p.exists():
        for l in p.open():
            x = json.loads(l)
            if x["filename"] in d:
                raise ValueError(f"{p}: duplicate result for {x['filename']}")
            d[x["filename"]] = x
    return d


def peak_ram_mb(arm):
    p = root / arm / "tegrastats.log"
    if not p.exists():
        return None
    v = [int(m.group(1)) for m in re.finditer(r"RAM (\d+)/\d+MB", p.read_text())]
    return max(v) if v else None


def p90(v):
    v = sorted(v)
    return v[int(0.9 * (len(v) - 1))] if v else float("nan")


def answer(x):
    return (x["status"], x["physical_points"], x["lat"], x["lon"]) if x["status"] == "match" else ("no_match",)


R, F = rows(REF), rows(FAST)
K = sorted(set(R) & set(F))
expected = int((root / "expected_count").read_text())
err = any((root / a / "error.txt").exists() for a in (REF, FAST))
oom = [k for arm in (R, F) for k, row in arm.items() if ((row.get("debug") or {}).get("fine") or {}).get("oom")]
over = [k for arm in (R, F) for k, row in arm.items() if row["seconds"] > 30]
mem = {a: peak_ram_mb(a) for a in (REF, FAST)}
t = {a: [d[k]["result_seconds"] for k in K] for a, d in ((REF, R), (FAST, F))}
diff = [k for k in K if answer(R[k]) != answer(F[k])]
deadline_only = all(R[k]["result_seconds"] >= 26.5 or R[k]["timed_out"] for k in diff)
ref_points = sum(R[k]["physical_points"] for k in K)
fast_points = sum(F[k]["physical_points"] for k in K)
new_wrong = [k for k in K if F[k]["physical_points"] == -20 and R[k]["physical_points"] != -20]
print(f"frames ref {len(R)} fast {len(F)} common {len(K)}")
print(f"score ref {ref_points / 10 / max(len(K), 1):.4f}  fast {fast_points / 10 / max(len(K), 1):.4f}")
for a in (REF, FAST):
    print(f"{a}: median {statistics.median(t[a]) if t[a] else float('nan'):.2f} s, p90 {p90(t[a]):.2f} s, peak RAM {mem[a]} MB")
checks = {
    "1 full matched cohort with no OOM / error / >30 s": expected > 0 and len(R) == len(F) == len(K) == expected and not err and not oom and not over,
    "2 peak RAM <= 14000 MB": mem[FAST] is not None and mem[FAST] <= 14000,
    "3 median and p90 not higher": bool(t[FAST]) and statistics.median(t[FAST]) <= statistics.median(t[REF]) and p90(t[FAST]) <= p90(t[REF]),
    "4 answers identical except near-deadline frames": deadline_only,
    "5 no score regression or new >8 sigma answers": fast_points >= ref_points and not new_wrong,
}
for c, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {c}")
print(f"  differing frames: {len(diff)} {[k[:16] for k in diff[:8]]}")
print("VERDICT:", "adopt the fast arm" if all(checks.values()) else "keep the reference arm")
sys.exit(0 if all(checks.values()) else 1)
