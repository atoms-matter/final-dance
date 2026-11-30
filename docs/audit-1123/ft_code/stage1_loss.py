"""Stage 1.3 loss breakdown on an exhaustive run: every frame that does not score +10 under the run's own config (replayed) goes in ONE class,
with the points it loses (10 - points; a wrong answer loses 30). Classes (first that applies):
  wrong        answered > 8 sigma off (stage of the answer)
  position     answered, 1-8 sigma off
  coarse_miss  not answered, no valid window anywhere within 2 sigma, and the truth inside no candidate's crop: no spot within 128 m + half
               the query footprint (crop rule tile_footprint = 256 m tile + footprint; footprint = alt x image width / fx). The right place was never offered.
  never_matched not answered, the truth inside some candidate's crop, but no valid window within 2 sigma (the matcher never placed it)
  rejected     not answered, a valid window within 2 sigma exists, but every such window is under its stage's bar
  decision     not answered although a valid window within 2 sigma clears its bar (deadline / stage gating / early-exit window choice)
Also: 'headroom' = points if every frame took its best correct window whenever one is valid (a ceiling for the decision layer at any bar).
Truth = the set's metadata (corrected sets). Height bands as the pair report.
  stage1_loss.py TAG[,TAG] [--sets a,b] [--near M]"""
import argparse, json, math, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP

BANDS = [(0, 300), (300, 500), (500, 1000), (1000, 2000), (2000, 1e9)]
CLS = ["wrong", "position", "coarse_miss", "never_matched", "rejected", "decision"]


def sigma(alt, fx):
    return math.hypot(8.0, 3.0 * max(alt, 100.0) / fx)


def classify(x, m, d, err, p, near_m):
    """-> (class or None for +10, lost points, best correct window inliers / bar, info)."""
    alt, fx = float(m["alt"]), float(m["cam_fx"])
    sg = sigma(alt, fx)
    tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    e = x["debug"]["exh"]; P = e["cfg"]
    # every valid window within 2 sigma, with the bar of the stage it belongs to
    good = []
    for r in e["runs"]:
        st = "centre" if r["policy"] == "center_only" else ("regsd" if r["gsd"] != 1.0 else ("top5" if r["rank"] <= P["topk"] else "fallback"))
        bar = P["accept_thr"] if st in ("top5", "regsd") else (P.get("centre_accept_thr") or P["fallback_accept_thr"]) if st == "centre" else P["fallback_accept_thr"]
        for w in r["wins"]:
            if w[2] and w[3] is not None and RP.haversine(w[3], w[4], tl, tn) <= 2 * sg:
                good.append((w[1], bar, st, r["rank"]))
    for t in e.get("two_pass", []):
        for w in t.get("wins") or []:
            if w[2] and w[3] is not None and RP.haversine(w[3], w[4], tl, tn) <= 2 * sg:
                good.append((w[1], P["accept_thr"], "two_pass", t["rank"]))
    best_good = max(good, key=lambda g: g[0] / g[1]) if good else None
    near = min(RP.haversine(a, b, tl, tn) for a, b in e["cands"]) if e["cands"] else 1e9
    if p == 10:
        return None, 0, best_good, near
    if d["status"] == "match" and err is not None:
        if p == RP.FAR:
            return "wrong", 30, best_good, near
        return "position", 10 - p, best_good, near
    if not good:
        reach = 128.0 + 0.5 * alt * (2 * float(m["cam_cx"]) + 1) / fx if near_m <= 0 else near_m
        return ("coarse_miss" if near > reach else "never_matched"), 10 - p, None, near
    if all(g[0] < g[1] for g in good):
        return "rejected", 10 - p, best_good, near
    return "decision", 10 - p, best_good, near


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--sets"); ap.add_argument("--near", type=float, default=0.0, help="fixed distance instead of the crop reach")
    ap.add_argument("--out")
    a = ap.parse_args()
    tags = a.tag.split(",")
    sets = a.sets.split(",") if a.sets else sorted({f[:-12] for t in tags for f in os.listdir(RP.RES + "hif_p_" + t) if f.endswith("_exact.jsonl")})
    by_set = defaultdict(lambda: defaultdict(float)); by_band = defaultdict(lambda: defaultdict(float)); n_set = defaultdict(int); n_band = defaultdict(int)
    pts_set = defaultdict(float); head_set = defaultdict(float); wrong_stage = defaultdict(int); rej = []
    out = open(a.out, "w") if a.out else None
    for s in sets:
        meta = RP.load_meta(s)
        seen = set(); xs = []   # audit 17 Nov: every tag that has this set (was: the first tag only), frames de-duplicated by filename
        for t in tags:
            if os.path.exists(RP.RES + "hif_p_%s/%s_exact.jsonl" % (t, s)):
                for x in RP.frames(t, s):
                    if x["filename"] not in seen:
                        seen.add(x["filename"]); xs.append(x)
        for x in xs:
            ex = (x.get("debug") or {}).get("exh")
            if not ex or ex.get("error"):
                continue
            m = meta[x["filename"]]
            d = RP.replay(RP.Frame(x), dict(ex["cfg"], lowalt=ex.get("lowalt")))
            err, p = RP.score(d, m)
            c, lost, bg, near = classify(x, m, d, err, p, a.near)
            band = next(f"{lo}-{hi if hi < 1e9 else ''}" for lo, hi in BANDS if lo <= float(m["alt"]) < hi)
            n_set[s] += 1; n_band[band] += 1; pts_set[s] += p / 10
            # headroom: the best correct window counted as +10 when valid (any inliers): the most a decision layer could get from these logs
            head_set[s] += 1.0 if (p == 10 or bg is not None) else p / 10
            if c:
                by_set[s][c] += lost / 10; by_band[band][c] += lost / 10
                if c == "wrong":
                    wrong_stage[d.get("stage")] += 1
                if c == "rejected":
                    rej.append(bg[0] / bg[1])
            if out:
                out.write(json.dumps(dict(set=s, filename=x["filename"], alt=float(m["alt"]), points=p, cls=c, lost=lost, best_correct=bg, near_m=round(near, 1), stage=d.get("stage"))) + "\n")
    hdr = "%-40s %5s %7s %7s | " % ("set", "n", "score", "ceiling") + " ".join("%13s" % c for c in CLS)
    print("points lost per frame (/10 scale, i.e. contribution to the set's score), by class\n" + hdr)
    T = defaultdict(float); N = 0
    for s in sets:
        n = n_set[s]
        if not n:
            continue
        print("%-40s %5d %7.4f %7.4f | " % (s[:40], n, pts_set[s] / n, head_set[s] / n) + " ".join("%13.4f" % (by_set[s][c] / n) for c in CLS))
        for c in CLS:
            T[c] += by_set[s][c]
        N += n
    print("%-40s %5d %7.4f %7.4f | " % ("ALL (frame-weighted)", N, sum(pts_set.values()) / N, sum(head_set.values()) / N) + " ".join("%13.4f" % (T[c] / N) for c in CLS))
    print("\nby height band (m)\n" + "%-12s %5s | " % ("band", "n") + " ".join("%13s" % c for c in CLS))
    for lo, hi in BANDS:
        b = f"{lo}-{hi if hi < 1e9 else ''}"
        if n_band[b]:
            print("%-12s %5d | " % (b, n_band[b]) + " ".join("%13.4f" % (by_band[b][c] / n_band[b]) for c in CLS))
    print("\nwrong answers by stage:", dict(wrong_stage))
    if rej:
        import numpy as np
        print("rejected: best correct window's inliers / its bar: quartiles %s" % np.round(np.percentile(rej, [25, 50, 75]), 2).tolist())


if __name__ == "__main__":
    main()
