"""Stage 2 pair-level comparison on the stage-0 DEV pair set (hif_cmp.py run with CMP_PAIRS=stage0/dev_pairs.pkl -> stage2/cmp_<name>.json).
Rules (fixed before any result):
 - accept bar T per matcher x fit = inlier count reached by at most 1 % of RANDOM impostors (same map far + other site), fitted on the OTHER dev fold (cross-fitting:
   fold 0 scored with T from fold 1 and vice versa) -> no bar is chosen on the pairs it is scored on.
 - contest bands for an accepted true pair: <=1 sigma +10, <=2 +6, <=4 +3, <=8 0, beyond -20; rejected = 0. sigma = sqrt(8^2 + (3 h / 200.27)^2) (target camera).
 - near-shift impostors (same map, one footprint beside: what neighbouring pipeline windows see) reported separately: share accepted at T = confident-wrong risk.
 - uncertainty: paired cluster bootstrap (clusters resampled, 2000 draws) of the difference to REF (default stock).
  stage2_report.py STAGE2_DIR [REF]"""
import glob, json, os, sys
import numpy as np, pandas as pd
D = sys.argv[1].rstrip("/") + "/"; REF = sys.argv[2] if len(sys.argv) > 2 else "stock"
F = pd.read_csv("/scratch/yashm.iitp/hif_fine_v1/stage0/frames_split_labels.csv.gz", low_memory=False, usecols=["cluster", "dev_fold", "split"])
FOLD = F[F.split == "dev"].drop_duplicates("cluster").set_index("cluster").dev_fold.to_dict()


def pts(e, s):
    r = e / s
    return np.select([r <= 1, r <= 2, r <= 4, r <= 8], [10, 6, 3, 0], -20)


def table(d, fit):
    X = pd.DataFrame([dict(neg=r["neg"], kind=r.get("kind"), n=r[fit][0], e=r[fit][1], sig=r["sig"], h=r["h"], cl=r.get("cluster"), band=r.get("band"), pert=r.get("perturbed")) for r in d])
    X["fold"] = X.cl.map(FOLD); X["rand"] = X.neg & X.kind.isin(["negA", "negB"]); X["near"] = X.neg & (X.kind == "negN")
    T = {}
    for f in (0, 1):
        s = np.sort(X[X.rand & (X.fold != f)].n.values)[::-1]; T[f] = s[int(np.floor(0.01 * len(s)))] + 1
    X["T"] = X.fold.map(T); X["acc"] = X.n >= X["T"]
    P = X[~X.neg].copy(); P["p"] = np.where(P.acc, pts(P.e.values, P.sig.values), 0); P["ok"] = P.acc & (P.e <= 2 * P.sig); P["wrong"] = P.acc & (P.e > 8 * P.sig)
    return X, P, T


M = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in sorted(glob.glob(D + "cmp_*.json"))}
print("dev pair set: matchers", list(M)); fits = ("homog", "sim")
res = {}
for name, d in M.items():
    for fit in fits:
        X, P, T = table(d["dev"], fit); res[(name, fit)] = (X, P)
        print("%-12s %-5s T(f0,f1) %4d %4d | true %d: pts/pair %.2f correct(2s) %.3f +10 %.3f wrong-accepted(>8s) %.3f accepted %.3f | random imp. accepted %.3f | near-shift accepted %.3f%s" % (
            name, fit, T[0], T[1], len(P), P.p.mean(), P.ok.mean(), (P.acc & (P.e <= P.sig)).mean(), P.wrong.mean(), P.acc.mean(), X[X.rand].acc.mean(), X[X.near].acc.mean(),
            " | %.0f ms" % d.get("ms_per_pair", np.nan) if fit == "homog" else ""))
print("\npts per true pair by height band (homography):")
bands = sorted({b for (_, P) in res.values() for b in P.band.dropna().unique()})
print("%-12s" % "" + "".join("%12s" % b for b in bands))
for (name, fit), (X, P) in res.items():
    if fit == "homog":
        print("%-12s" % name + "".join("%7.2f n%-4d" % (P[P.band == b].p.mean(), (P.band == b).sum()) for b in bands))
print("\nperturbed (run-time metadata error) vs not, pts per true pair (homography):")
for (name, fit), (X, P) in res.items():
    if fit == "homog":
        print("%-12s clean %.2f perturbed %.2f" % (name, P[P.pert == False].p.mean(), P[P.pert == True].p.mean()))  # noqa: E712
if (REF, "homog") in res:
    print("\npaired cluster bootstrap vs %s (homography), 2000 draws: diff of pts/pair and of near-shift accepted, mean [95 %% CI]" % REF)
    rng = np.random.default_rng(0); _, PR = res[(REF, "homog")]; XR = res[(REF, "homog")][0]; cls = sorted(PR.cl.dropna().unique())
    for (name, fit), (X, P) in res.items():
        if fit != "homog" or name == REF:
            continue
        a = P.groupby("cl").p.agg(["sum", "size"]); b = PR.groupby("cl").p.agg(["sum", "size"])
        na = X[X.near].groupby("cl").acc.agg(["sum", "size"]); nb = XR[XR.near].groupby("cl").acc.agg(["sum", "size"])
        dd, dn = [], []
        for _ in range(2000):
            c = rng.choice(cls, len(cls)); dd.append(a.loc[c, "sum"].sum() / a.loc[c, "size"].sum() - b.loc[c, "sum"].sum() / b.loc[c, "size"].sum())
            cc = [x for x in c if x in na.index and x in nb.index]
            dn.append(na.loc[cc, "sum"].sum() / max(na.loc[cc, "size"].sum(), 1) - nb.loc[cc, "sum"].sum() / max(nb.loc[cc, "size"].sum(), 1))
        print("%-12s pts/pair %+.2f [%+.2f, %+.2f] | near-shift accepted %+.3f [%+.3f, %+.3f]" % (name, np.mean(dd), *np.percentile(dd, [2.5, 97.5]), np.mean(dn), *np.percentile(dn, [2.5, 97.5])))
