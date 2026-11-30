"""Stage 0 visual check of the labels: for sampled frames, the rectified thermal frame's edges (red) drawn over the map (grey) placed by the RAW truth (left) and by the
CORRECTED label (right). If the label is right, the red edges sit on the map's structures on the right panel.
  stage0_sheet.py STAGE0_DIR OUT.png [N]   (sample: spread over height band x map source, from verified / line / outlier frames)"""
import os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from hif_offset import stretch

D, out = sys.argv[1].rstrip("/") + "/", sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 24
L = pd.read_csv(D + "labels_v2.csv.gz", low_memory=False)
M = pd.read_csv(HL.D + "manifest.csv", low_memory=False).set_index("filename")
L = L[L.label_status.isin(["verified", "line", "outlier"]) & L.map_ok]
rng = np.random.default_rng(1); pick = []
for (b, s), d in L.groupby(["band", "label_status"]):
    pick += d.sample(min(len(d), max(1, N // 18)), random_state=int(rng.integers(1 << 30))).filename.tolist()
pick = pick[:N]


def panel(r, de, dn):
    native, cam = HL.load_native(r); h = float(r["agl_m"]); g = HL.matching_gsd(h, cam["f_px"])
    rq = HL.rectify(native, cam, float(r["yaw"]), float(r["pitch"]), float(r["roll"]), h, g); q = rq.image; qh, qw = q.shape
    c = rq.to_original(np.array([[qw / 2.0, qh / 2.0]])); ep, npo = HL.apply_h(HL.ho_pose(cam, float(r["yaw"]), float(r["pitch"]), float(r["roll"]), h), c)[0]
    pan, mv = HL.maps().window(r["sat_map"], float(r["lat_gtruth"]), float(r["lon_gtruth"]), ep + de, npo + dn, g, w=qw, h=qh, raw=True)
    win = stretch(pan, mv); win = np.zeros((qh, qw), np.uint8) if win is None else win
    e = cv2.Canny(cv2.GaussianBlur(q, (0, 0), 1.5), 40, 100) > 0
    e &= cv2.erode(np.asarray(rq.valid, np.uint8), np.ones((9, 9), np.uint8)) > 0
    rgb = cv2.cvtColor(win, cv2.COLOR_GRAY2BGR); rgb[e] = (0, 0, 255)
    return cv2.resize(rgb, (256, int(256 * qh / qw)))


tiles = []
for fn in pick:
    r = dict(M.loc[fn]); r["filename"] = fn; l = L[L.filename == fn].iloc[0]
    try:
        a, b = panel(r, 0.0, 0.0), panel(r, float(l.shift_e_m), float(l.shift_n_m))
    except Exception as ex:  # noqa: BLE001
        print("skip", fn, ex); continue
    hh = max(a.shape[0], b.shape[0]); a = cv2.copyMakeBorder(a, 0, hh - a.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)); b = cv2.copyMakeBorder(b, 0, hh - b.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    t = np.hstack([a, b]); t = cv2.copyMakeBorder(t, 22, 6, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    txt = "%s %dm %s | %s shift %.0fm" % (str(r["site"])[:14], float(r["agl_m"]), "NAIP" if l.map_source == "NAIP" else "S2", l.label_status, np.hypot(l.shift_e_m, l.shift_n_m))
    cv2.putText(t, txt, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1); tiles.append(t)
W = max(t.shape[1] for t in tiles); H = max(t.shape[0] for t in tiles)
tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, W - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
cols = 3; rows = [np.hstack(tiles[i:i + cols] + [np.full((H, W, 3), 255, np.uint8)] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
cv2.imwrite(out, np.vstack(rows)); print("wrote", out, len(tiles), "frames")
