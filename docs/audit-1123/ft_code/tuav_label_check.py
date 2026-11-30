"""Validation of the model-free Thermal-UAV labels (tuav_cfog_label.py validate) against ftlow's fused labels (stock matcher + RoMa agreeing
within 4 m: the best labels we have). Error per frame = mean distance over 5 footprint probes (centre + 4 corners at +-160 / 120 px), in metres
(0.5 m / px), as ftlow's fuse / gate scripts measure it. Reported overall and against the CFOG quality signals (peak, z, peak / second), to find
a gate that keeps only labels as good as the fused ones.
  tuav_label_check.py CFOG.csv"""
import csv, sys
import numpy as np

FD = "/scratch/yashm.iitp/thermal_uav/ftlow/"
C = np.array([320.0, 240.0]); P = np.array([[0, 0], [160, 120], [-160, 120], [160, -120], [-160, -120]], float)


def probe(A):
    return (C + P) @ A[:, :2].T + A[:, 2]


F = {r["name"]: np.array([float(r["a%d" % i]) for i in range(6)]).reshape(2, 3) for r in csv.DictReader(open(FD + "labels_fused.csv"))}
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["status"] == "ok" and r["name"] in F]
e = np.array([np.linalg.norm(probe(np.array([float(r["a%d" % i]) for i in range(6)]).reshape(2, 3)) - probe(F[r["name"]]), axis=1).mean() * 0.5 for r in rows])
pk = np.array([float(r["peak"]) for r in rows]); z = np.array([float(r["z"]) for r in rows]); ratio = pk / np.maximum(np.array([float(r["second"]) for r in rows]), 1e-6)
print("frames compared %d | error vs fused (m): median %.2f  p75 %.2f  p90 %.2f | within 2 m %.2f  within 4 m %.2f" % (
    len(e), np.median(e), np.percentile(e, 75), np.percentile(e, 90), (e <= 2).mean(), (e <= 4).mean()))
for nm, s in (("peak", pk), ("z", z), ("peak/second", ratio)):
    print("gate on %s:" % nm)
    for q in (0, 25, 50, 75):
        t = np.percentile(s, q); k = s >= t
        print("   >= %.3f (keeps %3.0f %%): median err %.2f m, within 2 m %.2f, within 4 m %.2f, > 8 m %.2f" % (t, 100 * k.mean(), np.median(e[k]), (e[k] <= 2).mean(), (e[k] <= 4).mean(), (e[k] > 8).mean()))
