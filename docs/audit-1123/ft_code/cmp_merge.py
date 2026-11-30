"""Join hif_cmp.py shard outputs <prefix><name>.part<k>.json (k = 0..n-1) into <prefix><name>.json (sets concatenated, ms_per_pair averaged). Refuses if a part is missing.
  cmp_merge.py PREFIX NAME N"""
import json, os, sys
pre, name, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
parts = [pre + "%s.part%d.json" % (name, k) for k in range(n)]
miss = [p for p in parts if not os.path.exists(p)]
if miss:
    sys.exit("missing parts: %s" % miss)
P = [json.load(open(p)) for p in parts]; out = {}
for k in P[0]:
    if isinstance(P[0][k], list):   # part j holds items j, j+n, ...: interleave back to the ORIGINAL order (other matchers' files are compared position by position)
        tot = sum(len(x[k]) for x in P); out[k] = [P[i % n][k][i // n] for i in range(tot)]
    else:
        out[k] = sum(x[k] for x in P) / len(P)
json.dump(out, open(pre + "%s.json" % name, "w")); [os.remove(p) for p in parts]
print("merged", name, {k: len(v) for k, v in out.items() if isinstance(v, list)})
