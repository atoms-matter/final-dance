"""Truth-masked impostor runs (MASK=R): count false accepts per set, paired across tags.
The mask drops coarse tiles within R m of the truth, but fine crops come from the full map: on wide footprints (high altitude) a candidate
> R m away can still contain the true area, and the fine stage then answers near the truth. Those accepts are leaks, not impostors.
So: false accept = status match AND err_m > R (an answer at a place the mask made wrong); leak = match within R.
  imp_count.py TAG [TAG2] [--r 1000]   (with TAG2: paired per-frame difference of false accepts, TAG2 - TAG)"""
import argparse, glob, json, os
R = "/scratch/yashm.iitp/full_v/eval/results/"


def load(t):
    out = {}
    for f in sorted(glob.glob(R + "hif_p_%s/*_exact.jsonl" % t)):
        s = os.path.basename(f)[:-12]
        out[s] = {x["filename"]: x for x in map(json.loads, open(f))}
    return out


def fa(x, r):
    return x["status"] == "match" and x.get("err_m") is not None and x["err_m"] > r


def leak(x, r):
    return x["status"] == "match" and x.get("err_m") is not None and x["err_m"] <= r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("tags", nargs="+"); ap.add_argument("--r", type=float, default=1000.0)
    a = ap.parse_args()
    D = [load(t) for t in a.tags]
    print("%-40s %5s" % ("set", "n") + "".join("%22s" % ("%s fa/leak" % t[:12]) for t in a.tags) + ("   both  only1  only2" if len(D) == 2 else ""))
    tot = [[0, 0] for _ in D]; pair = [0, 0, 0]; N = 0
    for s in sorted(D[0]):
        fns = set(D[0][s])
        for d in D[1:]:
            fns &= set(d.get(s, {}))
        if not fns:
            continue
        N += len(fns); line = "%-40s %5d" % (s[:40], len(fns))
        for i, d in enumerate(D):
            f = sum(fa(d[s][fn], a.r) for fn in fns); l = sum(leak(d[s][fn], a.r) for fn in fns)
            tot[i][0] += f; tot[i][1] += l; line += "%22s" % ("%d / %d" % (f, l))
        if len(D) == 2:
            b = sum(fa(D[0][s][fn], a.r) and fa(D[1][s][fn], a.r) for fn in fns)
            o1 = sum(fa(D[0][s][fn], a.r) and not fa(D[1][s][fn], a.r) for fn in fns)
            o2 = sum(fa(D[1][s][fn], a.r) and not fa(D[0][s][fn], a.r) for fn in fns)
            pair[0] += b; pair[1] += o1; pair[2] += o2; line += "  %5d  %5d  %5d" % (b, o1, o2)
        print(line)
    print("%-40s %5d" % ("ALL", N) + "".join("%22s" % ("%d / %d" % tuple(t)) for t in tot) + ("  %5d  %5d  %5d" % tuple(pair) if len(D) == 2 else ""))
    if len(D) == 2 and pair[1] + pair[2]:
        import math
        n = pair[1] + pair[2]; z = (pair[2] - pair[1]) / math.sqrt(n)
        print("discordant frames %d: %s - %s = %+d (sign test z %+.2f)" % (n, a.tags[1], a.tags[0], pair[2] - pair[1], z))


if __name__ == "__main__":
    main()
