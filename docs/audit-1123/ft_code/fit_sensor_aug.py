"""Fit sensor_aug strengths (v0, s0) per source so the MEDIAN stats of augmented native training frames match dev2's real frames (21 Nov).
dev2 targets (imstats.py, 200 frames): corner-minus-centre / SD -1.745, Laplacian / SD 0.392. Prints the grid optimum per source and the stats before / after."""
import os, sys, csv, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, sensor_aug as SA
T_VIG, T_LAP = -1.745, 0.392
ERR = []
def stats(im, valid=None):
    x = im.astype(np.float64); m = valid if valid is not None else np.ones_like(x, bool); s = x[m].std() + 1e-9
    h, w = x.shape; c = x[h//4:3*h//4, w//4:3*w//4][m[h//4:3*h//4, w//4:3*w//4]].mean()
    cm = np.zeros_like(m); cm[:h//8, :w//8] = cm[:h//8, -w//8:] = cm[-h//8:, :w//8] = cm[-h//8:, -w//8:] = True; cm &= m
    lap = cv2.Laplacian(x, cv2.CV_64F)[m].std() / s
    return (x[cm].mean() - c) / s if cm.sum() > 20 else np.nan, lap
def frames_hytes(n):
    rows = HL.load_labels_v2(("train",)); g = np.random.default_rng(0); out = []
    for i in g.choice(len(rows), n * 2, replace=False):
        try:
            nat, cam = HL.load_native(rows[int(i)]); f = HL.photo(nat, np.random.default_rng(int(i))).astype(np.float32) / 255.0; out.append((f, None))
        except Exception as e:
            ERR.append(repr(e)); continue
        if len(out) >= n: break
    return out
def frames_tuav(n):
    sys.path.insert(0, HL.R + "thermal_uav/ftlow/code"); import lowdata as LD, lowlib as L
    rows = LD.load_labels(("train",), ("good",)); g = np.random.default_rng(0); out = []
    for i in g.choice(len(rows), min(n, len(rows)), replace=False):
        r = LD._frame_row(rows[int(i)]); rng = np.random.default_rng(int(i))
        try:
            nat = L.render_d1(L.load_src(r), float(r["rel"]), float(rng.uniform(100, 119)), rng, True)
        except Exception as e:
            ERR.append(repr(e)); continue
        v = nat > 0; out.append((nat.astype(np.float32) / 255.0, v))
    return out
for src, fr in [(s_, (frames_hytes if s_ == "hytes" else frames_tuav)(150)) for s_ in os.environ.get("FIT_SRC", "hytes,tuav").split(",")]:
    print(src, "frames", len(fr), "errors", len(ERR), ERR[:2], flush=True); ERR.clear()
    if not fr: continue
    base = np.array([stats(f, v) for f, v in fr]); best = None
    for v0 in [float(x) for x in os.environ.get("FIT_V0", "0,0.1,0.2,0.3,0.4,0.5,0.6").split(",")]:
        for s0 in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
            st = np.array([stats(SA.apply(f, np.random.default_rng(k), v0, s0, v), v) for k, (f, v) in enumerate(fr)])
            mv, ml = np.nanmedian(st[:, 0]), np.nanmedian(st[:, 1]); e = abs(mv - T_VIG) / 1.745 + abs(ml - T_LAP) / 0.392
            if best is None or e < best[0]: best = (e, v0, s0, mv, ml)
    print("%s n %d | before: vignette %.3f lap %.3f | best v0 %.2f s0 %.2f -> vignette %.3f lap %.3f (targets %.3f %.3f)" % (
        src, len(fr), np.nanmedian(base[:, 0]), np.nanmedian(base[:, 1]), best[1], best[2], best[3], best[4], T_VIG, T_LAP), flush=True)
