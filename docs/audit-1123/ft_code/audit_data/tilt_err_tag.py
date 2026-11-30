"""Applied image-tilt error per band (tilt_cache_tag output): the tilt the engine applied (w x I if used, else 0) and the raw image tilt I, against dtruth."""
import json, sys, numpy as np
BANDS = [(0, 350), (350, 1000), (1000, 1500), (1500, 3100)]; band = lambda h: next("%d-%d" % b for b in BANDS if b[0] <= h < b[1])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
for S in sys.argv[2:]:
    C = json.load(open("/scratch/yashm.iitp/hif_fine_v1/audit_data_1123/tiltcache_%s_%s.json" % (S, sys.argv[1])))["frames"]
    print("== %s %s: %d answered with a ray" % (S, sys.argv[1], len(C)))
    for b in ["%d-%d" % x for x in BANDS] + [">=350"]:
        X = [x for x in C if x["I"] is not None and ((b == ">=350" and x["h"] >= 350) or (b != ">=350" and band(x["h"]) == b))]
        if len(X) < 10: continue
        T = np.array([x["dT"] for x in X]); I = np.array([x["I"] for x in X]); A = np.array([(np.array(x["I"]) * x["w"]) if x["used"] else np.zeros(2) for x in X])
        EI, EA, E0 = I - T, A - T, -T
        print("  %-9s n %3d | IMU-only error (dtruth) sd x %.2f y %.2f, mean (%+.2f, %+.2f) | image tilt I vs dtruth: robust sd x %.2f y %.2f | applied correction residual: robust sd x %.2f y %.2f, mean (%+.2f, %+.2f) | w median %.2f | DEM rejected %d %%" % (
            b, len(X), T[:, 0].std(), T[:, 1].std(), T[:, 0].mean(), T[:, 1].mean(), rsd(EI[:, 0]), rsd(EI[:, 1]), rsd(EA[:, 0]), rsd(EA[:, 1]), EA[:, 0].mean(), EA[:, 1].mean(),
            np.median([x["w"] for x in X if x["used"]] or [0]), 100 * np.mean([x["rej"] for x in X])))
