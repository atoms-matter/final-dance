"""Offline (no GPU): alternative ACCEPT scores on the oracle logs. Per matcher and score: the frame's answer = its candidate with the highest score; T = score at which 1 % of the
beside-crop (o700) WRONG placements pass, pooled over datasets (as oracle_report.py); points per frame per dataset on the true crop (o0).
Scores use only what each candidate logs: inliers, hull (inlier convex-hull share), h_scale, h_rot (fitted scale / rotation, should be ~1 / ~0 for a north-up canvas at the right gsd).
  oracle_score.py TAG ...   (TAG as in hif_or_<TAG>_o0)"""
import csv, glob, json, math, sys
import numpy as np
B = "/scratch/yashm.iitp/full_v/eval/"
GROUPS = {"d1": ["hif_d1truth"], "HyTES": ["20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease", "20231109t121336_AgulhasBox5ZA",
                                            "20231109t121532_AgulhasBox5ZA", "20140703t172752_CanyonLands"], "YoloCA": ["20190501t210017_YoloCA"], "tuav_test": ["tuav_test"]}
META = {}


def geo(c, rmax, smax):
    return abs(c.get("h_rot", 0)) <= rmax and abs(math.log(max(c.get("h_scale", 1), 1e-3))) <= smax


SCORES = {
    "inliers": lambda c: c["inliers"],
    "inl*hull": lambda c: c["inliers"] * c.get("hull", 1),
    "inl*sqrt(hull)": lambda c: c["inliers"] * c.get("hull", 1) ** 0.5,
    "inl, veto rot>6 scale>15%": lambda c: c["inliers"] if geo(c, 6, 0.14) else 0,
    "inl, veto rot>3 scale>8%": lambda c: c["inliers"] if geo(c, 3, 0.077) else 0,
    "inl*sqrt(hull), veto 6/15%": lambda c: c["inliers"] * c.get("hull", 1) ** 0.5 if geo(c, 6, 0.14) else 0,
}


def frames(tag, s, sc):
    if s not in META:
        META[s] = {r["filename"]: r for r in csv.DictReader(open(B + "sets/%s/metadata.csv" % s))}
    out = []
    for f in glob.glob(B + "results/%s/%s_exact.jsonl" % (tag, s)):
        for x in map(json.loads, open(f)):
            r = META[s][x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
            C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
            sg = math.hypot(8.0, 3.0 * alt / fx)
            if C:
                c = max(C, key=sc); v = sc(c); e = math.hypot((c["lat"] - la) * 111320.0, (c["lon"] - lo) * 111320.0 * math.cos(math.radians(la)))
            else:
                v, e = 0, float("inf")
            out.append((v, e, sg))
    return out


def pts(v, e, s, T):
    acc = v >= T
    return np.where(~acc, 0, np.where(e <= s, 10, np.where(e <= 2 * s, 6, np.where(e <= 4 * s, 3, np.where(e <= 8 * s, 0, -20)))))


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        print("\n== %s" % tag)
        for nm, sc in SCORES.items():
            imp = np.array([v if e > 2 * s else 0 for g in GROUPS.values() for st in g for v, e, s in frames("hif_or_%s_o700" % tag, st, sc)], float)
            T = np.sort(imp)[::-1][int(0.01 * len(imp))] + 1e-9
            line = "%-28s T %8.1f |" % (nm, T); tot = []
            for g, ss in GROUPS.items():
                F = np.array([x for st in ss for x in frames("hif_or_%s_o0" % tag, st, sc)])
                p = pts(F[:, 0], F[:, 1], F[:, 2], T); wr = ((F[:, 0] >= T) & (F[:, 1] > 2 * F[:, 2])).sum()
                ia = np.array([x for st in ss for x in frames("hif_or_%s_o700" % tag, st, sc)]); ipass = ((ia[:, 0] >= T) & (ia[:, 1] > 2 * ia[:, 2])).mean()
                line += " %s %.2f (%d wrong, imp %.3f) |" % (g, p.mean(), wr, ipass); tot.append(p.mean())
            print(line + " mean %.2f" % np.mean(tot), flush=True)
