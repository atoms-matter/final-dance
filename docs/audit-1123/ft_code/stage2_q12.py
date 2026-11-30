"""Stage 2 questions 1-2 from exhaustive logs (grid candidates at the matching gsd), per height band.
Q1 split footprint: a candidate with >= 2 valid windows within 2 sigma of the truth; how much evidence does the best single window hold vs the sum
   of the agreeing correct windows; how often is the best single correct window under the accept bar while the sum clears it.
Q2 early exit on a wrong window: the window the early exit stops at is valid, > 8 sigma off, while another window of the same crop is within 2 sigma.
  stage2_q12.py TAG[,TAG]"""
import math, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP
BANDS = [(0, 300), (300, 500), (500, 1000), (1000, 2000), (2000, 1e9)]
S = defaultdict(lambda: defaultdict(int))
for t in sys.argv[1].split(","):
    for f in sorted(os.listdir(RP.RES + "hif_p_" + t)):
        if not f.endswith("_exact.jsonl"):
            continue
        s = f[:-12]; meta = RP.load_meta(s)
        for x in RP.frames(t, s):
            e = (x.get("debug") or {}).get("exh")
            if not e or e.get("error"):
                continue
            m = meta[x["filename"]]; alt = float(m["alt"]); sg = math.hypot(8.0, 3.0 * max(alt, 100.0) / float(m["cam_fx"]))
            tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"]); bar = e["cfg"]["accept_thr"]; E = e["cfg"]["early_exit"]
            band = next("%d-%s" % (lo, int(hi) if hi < 1e9 else "") for lo, hi in BANDS if lo <= alt < hi)
            C = S[band]; C["frames"] += 1
            fs = set()
            for r in e["runs"]:
                if r["policy"] != "grid" or r["gsd"] != 1.0:
                    continue
                good = [w for w in r["wins"] if w[2] and w[3] is not None and RP.haversine(w[3], w[4], tl, tn) <= 2 * sg]
                if len(good) >= 1:
                    fs.add("correct")
                if len(good) >= 2:
                    C["cand_split"] += 1; fs.add("split")
                    best1 = max(w[1] for w in good); tot = sum(w[1] for w in good)
                    C["sum_over_best_x100"] += int(100 * tot / best1)
                    if best1 < bar <= tot:
                        C["cand_split_rescued_by_sum"] += 1; fs.add("rescue")
                b, nw = RP.chosen(r["wins"], E)
                if b is not None and nw < len(r["wins"]) and b[2] and b[3] is not None and RP.haversine(b[3], b[4], tl, tn) > 8 * sg and good:
                    C["early_exit_on_wrong_window"] += 1; fs.add("ee_wrong")
            for k in fs:
                C["frames_" + k] += 1
keys = ["frames", "frames_correct", "frames_split", "cand_split", "frames_rescue", "cand_split_rescued_by_sum", "frames_ee_wrong", "early_exit_on_wrong_window"]
print("%-10s" % "band" + "".join("%15s" % k[:15] for k in keys) + "  mean sum/best")
for lo, hi in BANDS:
    b = "%d-%s" % (lo, int(hi) if hi < 1e9 else "")
    C = S[b]
    print("%-10s" % b + "".join("%15d" % C[k] for k in keys) + "  %.2f" % (C["sum_over_best_x100"] / 100 / max(1, C["cand_split"])))
