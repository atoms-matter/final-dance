"""Oracle results (oracle.sbatch): per matcher, the fine stage alone on ONE crop at the truth (o0) and ONE crop 700 m beside it (o700).
Per frame: the best candidate's inliers and its logged position (log_shadow). Threshold per matcher T = inliers that at most 1 % of the o700 frames (impostors) reach,
over all datasets pooled; then per dataset: true-crop answers at >= T, correct = within 2 sigma, +10 = within 1 sigma, wrong (accepted, > 2 sigma), points per frame.
Also the share of o700 impostors above T per dataset (the confident wrong answers of repetitive ground live there)."""
import csv, glob, json, math, os, sys
import numpy as np
B = "/scratch/yashm.iitp/full_v/eval/"
GROUPS = {"d1": ["hif_d1truth"], "HyTES": ["20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease", "20231109t121336_AgulhasBox5ZA",
                                            "20231109t121532_AgulhasBox5ZA", "20140703t172752_CanyonLands"], "YoloCA": ["20190501t210017_YoloCA"], "tuav_test": ["tuav_test"]}
META = {}


def truth(s, fn):
    if s not in META:
        META[s] = {r["filename"]: r for r in csv.DictReader(open(B + "sets/%s/metadata.csv" % s))}
    r = META[s][fn]; return float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])


def frames(tag, s):
    out = []
    for f in glob.glob(B + "results/%s/%s_exact.jsonl" % (tag, s)) or glob.glob(B + "results/%s/parts/%s_exact.*.jsonl" % (tag, s)):
        for x in map(json.loads, open(f)):
            la, lo, alt, fx = truth(s, x["filename"])
            C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
            if C:
                c = max(C, key=lambda c: c["inliers"]); e = math.hypot((c["lat"] - la) * 111320.0, (c["lon"] - lo) * 111320.0 * math.cos(math.radians(la))); n = c["inliers"]
            else:
                e, n = float("inf"), 0
            sg = math.hypot(8.0, 3.0 * alt / fx)
            out.append(dict(n=n, e=e, sig=sg, alt=alt, nw=n if e > 2 * sg else 0, f=x["filename"]))   # nw: inliers of a WRONG placement (0 if the crop's best answer is right)
    return out


ONLY = None


def report(title):
    names = sorted({os.path.basename(d)[len("hif_or_"):].rsplit("_o", 1)[0] for d in glob.glob(B + "results/hif_or_*_o0")})
    print("\n" + title); print("%-8s %5s | %s" % ("matcher", "T", " | ".join("%-9s corr  +10   wrong pts/fr  imp>T" % g for g in GROUPS)))
    for nm in names:
        P = {g: [r for s in ss for r in frames("hif_or_%s_o0" % nm, s) if ONLY is None or r["f"] in ONLY] for g, ss in GROUPS.items()}
        N = {g: sum((frames("hif_or_%s_o700" % nm, s) for s in ss), []) for g, ss in GROUPS.items()}
        alln = np.array([r["nw"] for g in N for r in N[g]])   # the crop beside the truth may still contain it (crops grow with altitude): only wrong placements count
        if len(alln) == 0 or not any(P.values()):
            continue
        T = np.sort(alln)[::-1][int(np.floor(0.01 * len(alln)))] + 1
        line = "%-8s %5d |" % (nm, T)
        for g in GROUPS:
            p = P[g]
            if not p:
                line += " %-9s %38s |" % (g, "-"); continue
            n = np.array([r["n"] for r in p]); e = np.array([r["e"] for r in p]); s = np.array([r["sig"] for r in p]); acc = n >= T
            ok, ok1, w = acc & (e <= 2 * s), acc & (e <= s), acc & (e > 2 * s); pts = (10 * ok1 + 6 * (ok & ~ok1) - 20 * w).mean()
            imp = np.mean([r["nw"] >= T for r in N[g]]) if N[g] else float("nan")
            line += " %-9s %.3f %.3f %4d %6.2f %.3f |" % (g, ok.mean(), ok1.mean(), w.sum(), pts, imp)
        print(line + "  (frames true %s, beside %s; beside-crop answers that were RIGHT %.2f)" % ({g: len(v) for g, v in P.items()}, {g: len(v) for g, v in N.items()}, np.mean([r["n"] > 0 and r["nw"] == 0 for g in N for r in N[g]])))


report("All frames each matcher has (true crop); threshold from its own beside-crop wrong placements")
R = [r["f"] for s in sum(GROUPS.values(), []) for r in frames("hif_or_roma_o0", s)]
if R:
    ONLY = set(R)
    report("Only the frames RoMa also ran (same frames for every matcher)")
