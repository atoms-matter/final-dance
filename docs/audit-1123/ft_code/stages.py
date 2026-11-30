import json, glob, collections, numpy as np, sys
B = "/scratch/yashm.iitp/full_v/eval/results/"
RUNS = [("production", "hif_b2_base", "hif_b6_tuav_base"), ("s250 c05", "hif_b4_s250c05", "hif_b6_tuav_s250_c05"), ("L c0.2 37/47", "hif_b2_Lt37", None),
        ("L c05", "hif_b4_Lc05rep", "hif_b6_tuav_L_c05"), ("s250 brute", "hif_b7_s250_bf", None), ("L brute", "hif_b7_L_bf", None)]
GROUPS = [("d1 (truth prior)", ["hif_d1truth"]), ("HyTES held-out", ["20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease", "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA"]),
          ("YoloCA", ["20190501t210017_YoloCA"]), ("tuav_test", ["tuav_test"])]


def stage(x):
    if x["why"] != "fine":
        return x["why"]
    a = ((x.get("debug") or {}).get("fine") or {}).get("answer") or {}
    return a.get("stage") or "fine?"


for gname, sets in GROUPS:
    print("\n######", gname)
    for name, tag, ttag in RUNS:
        t = ttag if gname == "tuav_test" else tag
        if t is None:
            continue
        R = []
        for s in sets:
            f = glob.glob(B + t + "/" + s + "_exact.jsonl")
            if f:
                R += [json.loads(l) for l in open(f[0])]
        if not R:
            continue
        n = len(R); pts = np.array([x["points"] for x in R]); sec = np.array([x["seconds"] for x in R])
        st = collections.defaultdict(list)
        for x in R:
            st[stage(x)].append(x)
        line = "%-13s acc %.4f  time mean %.2f s median %.2f s | " % (name, pts.sum() / 10 / n, sec.mean(), np.median(sec))
        parts = []
        for k in sorted(st, key=lambda k: -len(st[k])):
            v = st[k]; p = np.array([x["points"] for x in v])
            parts.append("%s %d (%.0f%%: +10 %d, +6 %d, +3 %d, 0 %d, wrong %d, %.1fs)" % (k, len(v), 100 * len(v) / n, (p == 10).sum(), (p == 6).sum(), (p == 3).sum(), (p == 0).sum(), (p == -20).sum(), np.mean([x["seconds"] for x in v])))
        print(line + "; ".join(parts))
