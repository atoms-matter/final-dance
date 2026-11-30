"""Stage 0.3c: is the ~2 px scatter of single-frame shifts measurement noise or real frame-to-frame jitter? For frames that have BOTH a CFOG shift (hif_offset.py)
and an older LoFTR 'good' label (ft_run2/labels.csv, Ho), compare: CFOG vs LoFTR (two independent per-frame measurements), and each vs the segment's constant shift."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
W = "/scratch/yashm.iitp/hif_fine_v1/"
R = pd.DataFrame([json.loads(l) for l in open(W + "stage0/offset_all.jsonl")]); R = R[R.get("skip").isna()] if "skip" in R else R
seg = pd.read_csv(W + "stage0/offset_segments.csv").set_index("source")
lab = HL.load_labels(("train", "val", "test", "bench"), ("good",)); by = {r["filename"]: r for r in lab}
R = R[R.name.isin(by)]
print("frames with both measurements:", len(R), "segments", R.source.nunique())


def one(row):
    r = by[row["name"]]
    try:
        native, cam = HL.load_native(r); h = float(r["agl_m"]); g = HL.matching_gsd(h, cam["f_px"])
        rq = HL.rectify(native, cam, float(r["yaw"]), float(r["pitch"]), float(r["roll"]), h, g); qh, qw = rq.image.shape
        c = rq.to_original(np.array([[qw / 2.0, qh / 2.0]]))
        ep, npo = HL.apply_h(HL.ho_pose(cam, float(r["yaw"]), float(r["pitch"]), float(r["roll"]), h), c)[0]
        el, nl = HL.apply_h(r["Ho"], c)[0]
        return (row["name"], (el - ep) / g, -(nl - npo) / g, g)
    except Exception:
        return None


from multiprocessing import Pool
with Pool(20) as p:
    out = [o for o in p.map(one, R.to_dict("records")) if o]
L = pd.DataFrame(out, columns=["name", "lu", "lv", "gl"]).merge(R, on="name")
L["cu"], L["cv"] = L.du, L.dv
L["su"] = L.source.map(seg.shift_e_m) / L.g; L["sv"] = -L.source.map(seg.shift_n_m) / L.g
d = lambda a, b, c, e: np.hypot(L[a] - L[c], L[b] - L[e])
print("px, median (p90):")
for nm, x in (("CFOG frame vs LoFTR frame", d("cu", "cv", "lu", "lv")), ("CFOG frame vs segment shift", d("cu", "cv", "su", "sv")), ("LoFTR frame vs segment shift", d("lu", "lv", "su", "sv"))):
    print("  %-30s %.2f (%.2f)" % (nm, x.median(), x.quantile(.9)))
# if frames really jitter, CFOG-vs-LoFTR << each-vs-segment; if it is measurement noise, sigma_C^2 + sigma_L^2 = d(C,L)^2 and d(C,seg)^2 = sigma_C^2 (+ jitter), d(L,seg)^2 = sigma_L^2 (+ jitter)
a, b, c = (np.median(x ** 2) for x in (d("cu", "cv", "lu", "lv"), d("cu", "cv", "su", "sv"), d("lu", "lv", "su", "sv")))
jit2 = (b + c - a) / 2
print("implied (median-of-squares): CFOG noise %.2f px, LoFTR noise %.2f px, real frame jitter %.2f px" % (np.sqrt(max(b - jit2, 0)), np.sqrt(max(c - jit2, 0)), np.sqrt(max(jit2, 0))))
