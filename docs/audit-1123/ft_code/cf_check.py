"""Stage 1 counterfactual check: replay output (replay.py --out, a config the logs were NOT run with) vs a real run of that config, frame by frame.
  cf_check.py REPLAY.jsonl[,more] REAL_TAG"""
import json, sys
from collections import defaultdict
R = "/scratch/yashm.iitp/full_v/eval/results/hif_p_%s/" % sys.argv[2]
ref, S = {}, defaultdict(lambda: [0, 0, 0.0, 0.0])
mis = []
for f in sys.argv[1].split(","):
    for d in map(json.loads, open(f)):
        s = d["set"]
        if s not in ref:
            ref[s] = {x["filename"]: x for x in map(json.loads, open(R + s + "_exact.jsonl"))}
        x = ref[s][d["filename"]]
        same = (d["points"] == x["points"]) and ((d["status"] == "match") == (x["status"] == "match")) and (
            d["status"] != "match" or abs((d["err"] or 0) - (x["err_m"] or 0)) < 0.5)
        T = S[s]; T[0] += 1; T[1] += same; T[2] += d["points"] / 10; T[3] += x["points"] / 10
        if not same:
            fa = (x["debug"].get("fine") or {}).get("answer") or {}
            mis.append((s[:28], d["filename"][-14:], "real", x["status"], x["why"], fa.get("stage"), fa.get("inliers"), x["points"], round(x["seconds"], 1),
                        "| replay", d["status"], d["why"], d.get("stage"), d.get("inl"), d["points"], d.get("t")))
N = sum(v[0] for v in S.values())
for s, (n, sm, a, b) in sorted(S.items()):
    print("%-42s %4d same %5.1f%%  replay %.4f real %.4f" % (s[:42], n, 100 * sm / n, a / n, b / n))
print("ALL %d same %.2f%%  replay %.4f real %.4f" % (N, 100 * sum(v[1] for v in S.values()) / N, sum(v[2] for v in S.values()) / N, sum(v[3] for v in S.values()) / N))
for m in mis[:40]:
    print(" ", *m)
