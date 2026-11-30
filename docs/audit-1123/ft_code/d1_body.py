"""Diagnosis: rotate each placement error (true crop, oracle o0) into the body frame by the frame's yaw. A fixed camera-mount (boresight) error gives a common body-frame offset
that grows with height; pure matching scatter gives none."""
import csv, glob, json, math, sys
import numpy as np
B = "/scratch/yashm.iitp/full_v/eval/"
for tag in sys.argv[1:]:
    for s in ("hif_d1truth", "tuav_test", "20190501t210017_YoloCA"):
        M = {r["filename"]: r for r in csv.DictReader(open(B + "sets/%s/metadata.csv" % s))}; R = []
        for f in glob.glob(B + "results/%s/%s_exact.jsonl" % (tag, s)) or glob.glob(B + "results/%s/parts/%s_exact.*.jsonl" % (tag, s)):
            for x in map(json.loads, open(f)):
                r = M[x["filename"]]; la, lo, alt, fx = float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["alt"]), float(r["cam_fx"])
                C = [c for c in (((x.get("debug") or {}).get("fine") or {}).get("candidates") or []) if c.get("ok") and "lat" in c]
                if not C: continue
                c = max(C, key=lambda c: c["inliers"]); de = (c["lon"] - lo) * 111320.0 * math.cos(math.radians(la)); dn = (c["lat"] - la) * 111320.0
                sg = math.hypot(8.0, 3.0 * alt / fx)
                if math.hypot(de, dn) > 4 * sg: continue
                y = math.radians(float(r["yaw"])); fwd = de * math.sin(y) + dn * math.cos(y); right = de * math.cos(y) - dn * math.sin(y)
                p = (float(r["pitch"]) + 180) % 360 - 180; ro = (float(r["roll"]) + 180) % 360 - 180
                R.append((fwd, right, alt, sg, p, ro, de, dn))
        if not R: continue
        A = np.array(R)
        for lo_, hi_ in ((0, 200), (200, 1e9)):
            m = (A[:, 2] >= lo_) & (A[:, 2] < hi_)
            if m.sum() < 5: continue
            fa, ra, h = A[m, 0], A[m, 1], A[m, 2]
            print("%-16s %-22s alt %4d+ n %3d | body frame mean fwd %+5.1f right %+5.1f m (se %.1f) | as angle fwd %+.2f deg right %+.2f deg | pitch %+.1f roll %+.1f mean" % (
                tag, s, lo_, m.sum(), fa.mean(), ra.mean(), A[m, 0].std() / m.sum() ** .5, math.degrees(math.atan(fa.mean() / h.mean())), math.degrees(math.atan(ra.mean() / h.mean())), A[m, 4].mean(), A[m, 5].mean()))
        # regression of body error on height (slope = angle)
        for k, nm in ((0, "fwd"), (1, "right")):
            b = np.polyfit(A[:, 2], A[:, k], 1); print("%40s %s = %.4f * h %+.2f  (=> %.2f deg)" % ("", nm, b[0], b[1], math.degrees(math.atan(b[0]))))
        # what fraction would be within 1 sigma if a body-frame angle offset (fitted) were removed  (diagnostic upper bound, in-sample)
        bf = np.polyfit(A[:, 2], A[:, 0], 1); br = np.polyfit(A[:, 2], A[:, 1], 1)
        r0 = np.hypot(A[:, 0] - np.polyval(bf, A[:, 2]), A[:, 1] - np.polyval(br, A[:, 2]))
        print("%40s within 1 sigma now %.3f, after removing the fitted body offset (in-sample upper bound) %.3f" % ("", (np.hypot(A[:, 0], A[:, 1]) <= A[:, 3]).mean(), (r0 <= A[:, 3]).mean()))
