"""Read the board A/B of ab_fast.sh: python3 ab_read.py /out/ab  -> the rule's four checks (see ab_fast.sh header) and a verdict."""
import json, re, statistics, sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/out/ab")
REF, FAST = "endterm_ref_a0b11cc", "endterm_ours_no_abstention"


def rows(arm):
    p = root / arm / "run.jsonl"
    d = {}
    if p.exists():
        for l in p.open():
            try:
                x = json.loads(l)
            except ValueError:
                continue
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
    a = ((x.get("debug") or {}).get("fine") or {}).get("answer")
    if x.get("why") == "fine" and isinstance(a, dict):
        u = a.get(a.get("used") or "ray") or {}
        return (x["status"], x["points"], u.get("lat"), u.get("lon"))
    return (x["status"], x["points"], x.get("why"))


R, F = rows(REF), rows(FAST)
K = sorted(set(R) & set(F))
err = any((root / a / "error.txt").exists() for a in (REF, FAST))
oom = [k for k in F if ((F[k].get("debug") or {}).get("fine") or {}).get("oom")]
over = [k for k in F if F[k]["seconds"] > 30]
mem = {a: peak_ram_mb(a) for a in (REF, FAST)}
t = {a: [d[k]["seconds"] for k in K] for a, d in ((REF, R), (FAST, F))}
diff = [k for k in K if answer(R[k]) != answer(F[k])]
deadline_only = all(max(R[k]["seconds"], F[k]["seconds"]) > 20 for k in diff)
print(f"frames ref {len(R)} fast {len(F)} common {len(K)}")
print(f"score ref {sum(R[k]['points'] for k in K) / 10 / max(len(K), 1):.4f}  fast {sum(F[k]['points'] for k in K) / 10 / max(len(K), 1):.4f}")
for a in (REF, FAST):
    print(f"{a}: median {statistics.median(t[a]) if t[a] else float('nan'):.2f} s, p90 {p90(t[a]):.2f} s, peak RAM {mem[a]} MB")
checks = {
    "1 no OOM / error / >30 s": not err and not oom and not over,
    "2 peak RAM <= 14000 MB": mem[FAST] is not None and mem[FAST] <= 14000,
    "3 median and p90 not higher": bool(t[FAST]) and statistics.median(t[FAST]) <= statistics.median(t[REF]) and p90(t[FAST]) <= p90(t[REF]),
    "4 answers identical except near-deadline frames": deadline_only,
}
for c, ok in checks.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {c}")
print(f"  differing frames: {len(diff)} {[k[:16] for k in diff[:8]]}")
print("VERDICT:", "adopt the fast arm" if all(checks.values()) else "keep the reference arm")
