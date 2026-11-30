"""Evaluate the dense full-frame pose tilt (pose_dense.py) against the truth-implied pointing correction (pose_fuse.py dtruth) and against the grid-PnP tilt; same camera-axis convention."""
import json, sys, numpy as np
F = {x["name"]: x for x in json.load(open("pose/fuse.json"))}
D = [json.loads(l) for l in open(sys.argv[1])]; D = [d for d in D if "p" in d and d["name"] in F]
h = np.array([d["h"] for d in D]); T = np.array([F[d["name"]]["dtruth"] for d in D]); Dn = np.array([d["p"][:2] for d in D]); G = np.array([F[d["name"]]["grid"][:2] for d in D])
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
print(f"n={len(D)}; dense pose position error median {np.median([d['err_pose'] for d in D]):.1f} m vs ray {np.median([d['err_ray'] for d in D]):.1f} m")
for lo, hi in ((0, 350), (350, 1000), (1000, 2100), (350, 2100)):
    k = (h >= lo) & (h < hi)
    if k.sum() < 8: continue
    s = lambda I, ax: f"med {np.median(I[k, ax]):+.2f} sd {rsd(I[k, ax]):.2f} r {np.corrcoef(I[k, ax], T[k, ax])[0, 1]:+.2f}"
    print(f"h {lo}-{hi} n={k.sum()}: truth x med {np.median(T[k,0]):+.2f} sd {rsd(T[k,0]):.2f} | dense x {s(Dn, 0)} | grid x {s(G, 0)}")
    print(f"{'':16s} truth y med {np.median(T[k,1]):+.2f} sd {rsd(T[k,1]):.2f} | dense y {s(Dn, 1)} | grid y {s(G, 1)}")
