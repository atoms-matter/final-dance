"""Offline test of a candidate-agreement rule on pipeline runs made with log_shadow (every candidate's would-be position logged).
Shipped rule: the single candidate with the most inliers answers. Tested: candidates that place the frame within R m of each other pool their inliers; the cluster with the
largest pooled count answers, at the position of its strongest member. Only frames the pipeline answered from the fine stage are re-scored (accept unchanged).
Also an ambiguity veto: no answer if the runner-up cluster has more than V of the best cluster's pooled inliers.
  hif_agree.py EVAL_DIR TAG [TAG ...]"""
import csv, glob, json, math, sys
import numpy as np

B, tags = sys.argv[1], sys.argv[2:]


def pts(err, alt):
    s = math.hypot(8.0, 3.0 * alt / 200.2749481)
    return 10 if err <= s else 6 if err <= 2 * s else 3 if err <= 4 * s else 0 if err <= 8 * s else -20


def dist(lat1, lon1, lat2, lon2):
    return math.hypot((lat1 - lat2) * 111320.0, (lon1 - lon2) * 111320.0 * math.cos(math.radians(lat1)))


KEYS = ["R%d%s" % (R, "" if V is None else "_V%.1f" % V) for R in (15, 30, 60) for V in (None, 0.8, 0.6)]

for tag in tags:
    print("==", tag)
    tot = {}
    for f in sorted(glob.glob(f"{B}/results/{tag}/*_exact.jsonl")):
        s = f.split("/")[-1][:-12]; meta = {r["filename"]: r for r in csv.DictReader(open(f"{B}/sets/{s}/metadata.csv"))}
        grp = "d1" if "d1" in s else "YoloCA" if "Yolo" in s else "CanyonLands" if "Canyon" in s else "held-out HyTES"
        for x in map(json.loads, open(f)):
            t = tot.setdefault(grp, dict(n=0, ship=0, sim=0, wrong_ship=0, **{k: 0 for k in KEYS}, **{"w" + k: 0 for k in KEYS}, **{"c" + k: 0 for k in KEYS}))
            t["n"] += 1; t["ship"] += x["points"]; t["wrong_ship"] += x["points"] == -20
            fd = (x.get("debug") or {}).get("fine") or {}
            C = [c for c in fd.get("candidates", []) if c.get("ok") and "lat" in c and c["inliers"] >= 12]
            m = meta[x["filename"]]; la, lo, alt = float(m["lat_gtruth"]), float(m["lon_gtruth"]), float(x["alt"])
            best = max(C, key=lambda c: c["inliers"]) if C else None
            # re-scored only where the log reproduces the shipped answer's points (the strongest candidate answered and its logged position scores the same)
            if x["why"] != "fine" or best is None or pts(dist(best["lat"], best["lon"], la, lo), alt) != x["points"]:
                for k in KEYS:
                    t[k] += x["points"]; t["w" + k] += x["points"] == -20
                continue
            t["sim"] += 1
            for R in (15, 30, 60):
                cl = []
                for c in sorted(C, key=lambda c: -c["inliers"]):
                    for g in cl:
                        if dist(c["lat"], c["lon"], g[0]["lat"], g[0]["lon"]) <= R:
                            g.append(c); break
                    else:
                        cl.append([c])
                sc = sorted(((sum(c["inliers"] for c in g), g) for g in cl), key=lambda z: -z[0])
                p = pts(dist(sc[0][1][0]["lat"], sc[0][1][0]["lon"], la, lo), alt)
                for V in (None, 0.8, 0.6):
                    k = "R%d%s" % (R, "" if V is None else "_V%.1f" % V)
                    q = 0 if (V is not None and len(sc) > 1 and sc[1][0] > V * sc[0][0]) else p
                    t[k] += q; t["w" + k] += q == -20; t["c" + k] += sc[0][1][0] is not best
    for grp, t in tot.items():
        n = t["n"]
        print(" %-15s frames %4d | shipped %.4f (%d wrong) | frames re-scored %d" % (grp, n, t["ship"] / 10 / n, t["wrong_ship"], t["sim"]))
        for k in KEYS:
            print("     %-9s accuracy %.4f (%+.4f), wrong %2d, answers changed %d" % (k, t[k] / 10 / n, (t[k] - t["ship"]) / 10 / n, t["w" + k], t["c" + k]))
