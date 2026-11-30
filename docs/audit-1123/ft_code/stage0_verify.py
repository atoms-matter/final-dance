"""Stage 0 label verification.
 V1 against the OLD labels (ft_run2/labels.csv: good = stock LoFTR + line audit, roma = RoMa, hard = pose + audited offset), on every frame both have: distance of the
    label placement of the rendering's centre, px at the matching gsd; also the raw truth (no correction) against the new label = what the correction changes.
 V2 split-half: per OK segment, the line shift from odd vs even quality frames; |difference| in px (should be ~ jitter * 2 / sqrt(n)).
  stage0_verify.py STAGE0_DIR"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
D = sys.argv[1].rstrip("/") + "/"
L = pd.read_csv(D + "labels_v2.csv.gz", low_memory=False)
# V2
rows = []
for s, d in L[L.quality & L.seg_ok.fillna(False).astype(bool)].groupby("source"):
    d = d.sort_values("_idx"); a, b = d.iloc[0::2], d.iloc[1::2]
    if len(a) < 5 or len(b) < 5:
        continue
    g = np.median(d.de_m.abs() * 0 + L.loc[d.index, "match_gsd"])
    rows.append(dict(source=s, n=len(d), diff_px=float(np.hypot(a.de_m.median() - b.de_m.median(), a.dn_m.median() - b.dn_m.median()) / g)))
V2 = pd.DataFrame(rows)
print("V2 split-half line shift, OK segments: %d | |odd - even| px median %.2f p90 %.2f max %.2f" % (len(V2), V2.diff_px.median(), V2.diff_px.quantile(.9), V2.diff_px.max()))
# V1
old = {r["filename"]: r for r in HL.load_labels(("train", "val", "test", "bench"), ("good", "roma", "hard"))}
N = L[L.filename.isin(old) & L.label_status.isin(["verified", "line", "outlier"])]
print("V1 frames with both an old and a new label:", len(N))
man = pd.read_csv(HL.D + "manifest.csv", low_memory=False).set_index("filename")


def one(a):
    fn, se, sn, st = a; r = old[fn]
    try:
        native, cam = HL.load_native(r); h = float(r["agl_m"]); g = HL.matching_gsd(h, cam["f_px"])
        yaw, pitch, roll = float(r["yaw"]), float(r["pitch"]), float(r["roll"])
        rq = HL.rectify(native, cam, yaw, pitch, roll, h, g); qh, qw = rq.image.shape
        c = rq.to_original(np.array([[qw / 2.0, qh / 2.0]]))
        pe, pn = HL.apply_h(HL.ho_pose(cam, yaw, pitch, roll, h), c)[0]
        oe, on = HL.apply_h(r["Ho"], c)[0]
        return dict(filename=fn, kind=r["kind"], status=st, g=g, old_new=float(np.hypot(oe - (pe + se), on - (pn + sn)) / g),
                    raw_new=float(np.hypot(se, sn) / g), raw_old=float(np.hypot(oe - pe, on - pn) / g))
    except Exception:  # noqa: BLE001
        return None


from multiprocessing import Pool
with Pool(int(os.environ.get("PROCS", 46))) as p:
    out = [o for o in p.imap_unordered(one, list(zip(N.filename, N.shift_e_m, N.shift_n_m, N.label_status)), chunksize=8) if o]
V1 = pd.DataFrame(out); V1.to_csv(D + "verify_v1.csv", index=False)
print("V1 px at the matching gsd (median / p90 / share <= 2 px / share > 8 px):")
for (k, s), d in V1.groupby(["kind", "status"]):
    print("  old %-5s new %-8s n %5d | old vs new %.2f / %.2f / %.2f / %.3f | raw truth vs new %.2f | raw truth vs old %.2f" % (
        k, s, len(d), d.old_new.median(), d.old_new.quantile(.9), (d.old_new <= 2).mean(), (d.old_new > 8).mean(), d.raw_new.median(), d.raw_old.median()))
