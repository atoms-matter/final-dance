"""Self-check of the corroboration rescue (abstain/corroborate.py) on synthetic records, numpy only.   python tests/check_corroborate.py -> "check_corroborate ok" """
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
from abstain import corroborate as C  # noqa: E402
from abstain.policy import gate  # noqa: E402
from check_abstain import records  # noqa: E402


def pts(r, d):
    return 0 if d["pos"] is None else (lambda e: 10 if e <= r["sig"] else 6 if e <= 2 * r["sig"] else 3 if e <= 4 * r["sig"] else 0 if e <= 8 * r["sig"] else -20)(math.hypot(*d["pos"]))


def main():
    F, S = records(1, 480), records(2, 240)
    # no threshold -> the gate; no threshold ever changes an answer the gate gave
    assert all(C.decide(x, gate, math.inf)["pos"] == gate(x)["pos"] for x in S)
    assert all(C.decide(x, gate, 0.0)["pos"] == gate(x)["pos"] for x in S if gate(x)["pos"] is not None)
    # the vote reads distances only: shifting every position in a record leaves the best score unchanged
    r = next(x for x in F if gate(x)["pos"] is None and C.best(x)[0] is not None)
    sh = lambda p: [p[0] + 777.0, p[1] - 321.0]
    cands = [dict(c, pos=sh(c["pos"]), spot=sh(c["spot"])) if c.get("pos") else c for c in r["fine"]["cands"]]
    r2 = {**r, **{k: [sh(s) for s in r[k]] for k in C.RANKERS if r.get(k)}, "fine": {**r["fine"], "cands": cands}}
    assert abs(C.best(r2)[1] - C.best(r)[1]) < 1e-9
    # a threshold fitted on one set gains points on another; off-target frames alone never earn a rescue
    T, curve = C.pick_threshold(F, gate)
    assert math.isfinite(T) and max(q[1] for q in curve) > 0, (T, curve[-3:])
    g = sum(pts(x, gate(x)) for x in S)
    c = sum(pts(x, C.decide(x, gate, T)) for x in S)
    assert c > g, (g, c)
    assert C.pick_threshold([x for x in F if x["negative"]], gate)[0] == math.inf
    print("check_corroborate ok")


if __name__ == "__main__":
    main()
