"""Why does more training not help the pipeline? (16 Nov, user question after the L1 10k screen.)
Same frames, reference REF (s250 bf + canvas fit, exhaustive logs) vs each trained arm. Per arm and group (tuav city1, tuav v5c7, P4, HyTES):
  1. loss-class transitions (stage1_loss.classify under each run's own logged config): where frames are won / lost
  2. evidence the accept rule sees, per frame: best inliers of a CORRECT window (valid, within 2 sigma) and best inliers of a FAR window
     (valid, > 1000 m off). Medians, and AUC = P(best correct > best far) over frames that have both kinds
     -> did training raise the right place's inliers more than the look-alikes' (better discrimination), or both alike (only a scale change)?
  3. share of frames with any correct window (did the matcher find the place at all), i.e. recall before the decision rule
  why_train.py REF_TAGS ARM_TAG[,ARM_TAG2 ...]   (arms separated by ';')"""
import os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as RP
import stage1_loss as SL


def grp(s, fn):
    return ("tuav_city1" if "city1" in fn or "nudt" in fn else "tuav_v5c7") if s.startswith("tuav") else "P4" if s.startswith("P4") else "HyTES"


def load(tags):
    F = {}
    for t in tags.split(","):
        for f in sorted(os.listdir(RP.RES + "hif_p_" + t)):
            if f.endswith("_exact.jsonl"):
                s = f[:-12]; meta = RP.load_meta(s)
                for x in RP.frames(t, s):
                    e = (x.get("debug") or {}).get("exh")
                    if e and not e.get("error"):
                        F[(s, x["filename"])] = (x, meta[x["filename"]])
    return F


def one(x, m):
    e = x["debug"]["exh"]
    d = RP.replay(RP.Frame(x), dict(e["cfg"], lowalt=e.get("lowalt")))
    err, p = RP.score(d, m)
    c = SL.classify(x, m, d, err, p, 0.0)[0] or "ok"
    sg = SL.sigma(float(m["alt"]), float(m["cam_fx"])); tl, tn = float(m["lat_gtruth"]), float(m["lon_gtruth"])
    bc = bf = 0
    for r in e["runs"]:
        for w in r["wins"]:
            if w[2] and w[3] is not None:
                dd = RP.haversine(w[3], w[4], tl, tn)
                if dd <= 2 * sg:
                    bc = max(bc, w[1])
                elif dd > 1000:
                    bf = max(bf, w[1])
    return c, p / 10, bc, bf, e["cfg"]["accept_thr"]


def _main():
    ref = load(sys.argv[1])
    R = {k: one(*v) for k, v in ref.items()}
    for arm in sys.argv[2].split(";"):
        A = load(arm)
        keys = sorted(set(A) & set(R))
        if not keys:
            print(arm, "no common frames"); continue
        Q = {k: one(*A[k]) for k in keys}
        print("\n==== %s vs REF on %d frames (bar REF %d, arm %d)" % (arm, len(keys), R[keys[0]][4], Q[keys[0]][4]))
        G = defaultdict(list)
        for k in keys:
            G[grp(*k)].append(k)
        for g in sorted(G):
            ks = G[g]
            sr, sa = np.mean([R[k][1] for k in ks]), np.mean([Q[k][1] for k in ks])
            print("-- %s n=%d  score ref %.3f arm %.3f (%+.3f)" % (g, len(ks), sr, sa, sa - sr))
            tr = Counter((R[k][0], Q[k][0]) for k in ks if R[k][0] != Q[k][0])
            print("   class changes ref->arm:", ", ".join("%s->%s %d" % (a, b, n) for (a, b), n in tr.most_common(8)))
            for nm, T in (("ref", R), ("arm", Q)):
                bc = np.array([T[k][2] for k in ks]); bf = np.array([T[k][3] for k in ks])
                both = (bc > 0) & (bf > 0)
                auc = np.mean([(c > f) + 0.5 * (c == f) for c, f in zip(bc[both], bf[both])]) if both.any() else float("nan")
                print("   %s: frames with a correct window %.3f | median best-correct inl %5.0f | median best-far inl %4.0f | far >= bar %.3f | AUC correct>far %.3f (n %d)" % (
                    nm, (bc > 0).mean(), np.median(bc[bc > 0]) if (bc > 0).any() else 0, np.median(bf[bf > 0]) if (bf > 0).any() else 0,
                    (bf >= T[ks[0]][4]).mean(), auc, both.sum()))


if __name__ == "__main__":
    _main()
