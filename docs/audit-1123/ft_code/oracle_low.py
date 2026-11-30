"""Offline: pooled T, but frames below 200 m use T x F, F taken from the Thermal-UAV 100-119 m pair-level impostors (tuav_val T / hif_val T, bf homog; no d1 involved).
  oracle_low.py TAG:F ..."""
import sys
import numpy as np
import oracle_score as OS, oracle_band as OB
for spec in sys.argv[1:]:
    tag, F = spec.split(":"); F = float(F)
    imp = np.array([x for g in OS.GROUPS.values() for st in g for x in OB.fr("hif_or_%s_o700" % tag, st)])
    Tall = np.sort(np.where(imp[:, 1] > 2 * imp[:, 2], imp[:, 0], 0))[::-1][int(0.01 * len(imp))] + 1
    for nm, f in (("pooled", 1.0), ("low x%.2f" % F, F)):
        line = "%-8s %-10s T %d/%d |" % (tag, nm, Tall, Tall * f); tot = []
        for g, ss in OS.GROUPS.items():
            Fr = np.array([x for st in ss for x in OB.fr("hif_or_%s_o0" % tag, st)]); T = np.where(Fr[:, 3] < 200, Tall * f, Tall)
            p = OS.pts(Fr[:, 0], Fr[:, 1], Fr[:, 2], T); wr = ((Fr[:, 0] >= T) & (Fr[:, 1] > 2 * Fr[:, 2])).sum()
            I = np.array([x for st in ss for x in OB.fr("hif_or_%s_o700" % tag, st)]); TI = np.where(I[:, 3] < 200, Tall * f, Tall)
            line += " %s %.2f (%d wrong, imp %.3f) |" % (g, p.mean(), wr, ((I[:, 0] >= TI) & (I[:, 1] > 2 * I[:, 2])).mean()); tot.append(p.mean())
        print(line + " mean %.2f" % np.mean(tot))
