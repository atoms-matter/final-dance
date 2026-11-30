"""Diagnosis only (no choice is made from it): signed error vectors of the fine stage's best placement on the TRUE crop (oracle o0 runs), d1 and the other sets.
Is the 1-2 sigma error a common offset (map registration / truth), attitude-driven (grows with height x tilt), or scatter (matching precision)?"""
import csv, glob, json, math, sys
import numpy as np
B = "/scratch/yashm.iitp/full_v/eval/"
SETS = {"d1": ["hif_d1truth"], "tuav": ["tuav_test"], "Yolo": ["20190501t210017_YoloCA"], "HyTES": ["20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease", "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA"]}
for tag in sys.argv[1:]:
    for g, ss in SETS.items():
        R = []
        for s in ss:
            M = {r["filename"]: r for r in csv.DictReader(open(B + "sets/%s/metadata.csv" % s))}
            for f in glob.glob(B + "results/%s/%s_exact.jsonl" % (tag, s)) or glob.glob(B + "results/%s/parts/%s_exact.*.jsonl" % (tag, s)):
                for x in map(json.loads, open(f)):
                    r = M[x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
                    C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
                    if not C: continue
                    c = max(C, key=lambda c: c["inliers"]); de = (c["lon"] - lo) * 111320.0 * math.cos(math.radians(la)); dn = (c["lat"] - la) * 111320.0
                    sg = math.hypot(8.0, 3.0 * alt / fx)
                    if math.hypot(de, dn) > 4 * sg: continue   # aliasing / wrong: not precision
                    R.append((de, dn, sg, alt, float(r.get("pitch") or 0), float(r.get("roll") or 0), float(r.get("yaw") or 0), c["inliers"]))
        if not R: continue
        A = np.array(R); e = np.hypot(A[:, 0], A[:, 1]); s = A[:, 2]
        print("%-14s %-5s n %4d | mean dE %+5.1f dN %+5.1f m | median |e| %.1f m (%.2f sigma), p90 %.1f | sigma median %.1f | within 1s %.3f 1-2s %.3f" % (
            tag, g, len(A), A[:, 0].mean(), A[:, 1].mean(), np.median(e), np.median(e / s), np.percentile(e, 90), np.median(s), (e <= s).mean(), ((e > s) & (e <= 2 * s)).mean()))
        # bias-removed scatter (what a perfect common-offset fix would leave)
        r0 = np.hypot(A[:, 0] - A[:, 0].mean(), A[:, 1] - A[:, 1].mean())
        print("%22s if the mean offset were removed: within 1s %.3f 1-2s %.3f | corr(|e|, alt) %.2f corr(|e|, |pitch|) %.2f corr(|e|, |roll|) %.2f corr(|e|, inliers) %.2f" % (
            "", (r0 <= s).mean(), ((r0 > s) & (r0 <= 2 * s)).mean(), np.corrcoef(e, A[:, 3])[0, 1], np.corrcoef(e, np.abs(A[:, 4]))[0, 1], np.corrcoef(e, np.abs(A[:, 5]))[0, 1], np.corrcoef(e, A[:, 7])[0, 1]))
        if g == "d1":
            for lo_, hi_ in ((0, 200), (200, 400), (400, 700), (700, 5000)):
                m = (A[:, 3] >= lo_) & (A[:, 3] < hi_)
                if m.sum(): print("%22s alt %d-%d n %d: mean dE %+5.1f dN %+5.1f, median |e| %.1f, within 1s %.3f" % ("", lo_, hi_, m.sum(), A[m, 0].mean(), A[m, 1].mean(), np.median(e[m]), (e[m] <= s[m]).mean()))
