"""Stage 0: a step-by-step picture of how one label is measured (the SAME code path as hif_offset.py), for four example frames:
  A  low flight, NAIP map, verified      B  mid flight, NAIP map, verified      C  high flight, Sentinel-2 map, verified      D  a frame the rule REJECTS (best peak not clearly above the runner-up)
Per frame, five panels: 1 the frame drawn top-down where its truth says it is | 2 the map window around that spot (yellow box = truth placement, green box = best fit)
 | 3 the CFOG similarity at every offset (white cross = best, circle = runner-up; ratio = best / runner-up) | 4 zoom: the frame's edges (red) on the map at the TRUTH placement
 | 5 the same zoom with the edges at the FITTED placement.  Frames are picked by rule (category, then a seeded random draw until the check passes); nothing is hand-picked.
  stage0_explain.py OUT.png [SEED]"""
import os, sys
import numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from hif_classic import cfog, peak
from hif_offset import stretch

W = HL.O + "stage0/"; RAD_M = 150.0; P = 300; GREEN = (0, 200, 0); YEL = (0, 220, 255); RED = (0, 0, 255)


def measure(r):
    M = HL.maps(); native, cam = HL.load_native(r)
    yaw, pitch, roll, h = float(r["yaw"]), float(r["pitch"]), float(r["roll"]), float(r["agl_m"])
    g = HL.matching_gsd(h, cam["f_px"]); rq = HL.rectify(native, cam, yaw, pitch, roll, h, g)
    q = np.asarray(rq.image).astype(np.uint8); val = np.asarray(rq.valid, bool); qh, qw = q.shape
    val = cv2.erode(val.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    c_orig = rq.to_original(np.array([[qw / 2.0, qh / 2.0]]))
    ep, npo = HL.apply_h(HL.ho_pose(cam, yaw, pitch, roll, h), c_orig)[0]
    rad = int(np.ceil(RAD_M / g))
    pan, mv = M.window(r["sat_map"], float(r["lat_gtruth"]), float(r["lon_gtruth"]), ep, npo, g, w=qw + 2 * rad, h=qh + 2 * rad, raw=True)
    win = stretch(pan, mv)
    if win is None or mv.mean() < 0.8:
        return None
    Fq, Fw = cfog(q), cfog(win); res = 0
    for k in range(Fq.shape[2]):
        res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=val.astype(np.float32))
    res = res / Fq.shape[2]; u, v, top, second, z = peak(res, False)
    s = np.where(np.isfinite(res), res, -1.0); m = s.copy(); cv2.circle(m, (int(round(u)), int(round(v))), 6, -1.0, -1)
    v2, u2 = np.unravel_index(int(np.argmax(m)), m.shape)
    return dict(q=q, val=val, win=win, res=s, rad=rad, g=g, u=u, v=v, top=top, second=second, u2=int(u2), v2=int(v2), h=h,
                de_m=(u - rad) * g, dn_m=-(v - rad) * g, ratio=top / max(second, 1e-6))


def fit(img, bg=255):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]; s = P / max(h, w)
    im = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    out = np.full((P, P, 3), bg, np.uint8); y0 = (P - im.shape[0]) // 2; x0 = (P - im.shape[1]) // 2
    out[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    return out


def heat(R):
    s = R["res"]; lo = np.percentile(s, 2); v = np.clip((s - lo) / max(s.max() - lo, 1e-6), 0, 1)
    k = max(1, int(np.ceil(P / max(s.shape)))); im = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_JET)
    im = cv2.resize(im, (s.shape[1] * k, s.shape[0] * k), interpolation=cv2.INTER_NEAREST)
    c = lambda u, v_: (int(round(u * k + k / 2)), int(round(v_ * k + k / 2)))
    cv2.circle(im, c(R["u2"], R["v2"]), 9, (255, 255, 255), 1); x, y = c(R["u"], R["v"])
    cv2.line(im, (x - 8, y), (x + 8, y), (255, 255, 255), 2); cv2.line(im, (x, y - 8), (x, y + 8), (255, 255, 255), 2)
    return fit(im)


def zoom(R, raw):
    q, val, win, rad = R["q"], R["val"], R["win"], R["rad"]; qh, qw = q.shape; S = min(qh, qw, 120); pad = 15
    cy0, cx0 = (qh - S) // 2, (qw - S) // 2; ui, vi = int(round(R["u"])), int(round(R["v"]))
    canvas = np.zeros((S + 2 * pad, S + 2 * pad), np.uint8); y0, x0 = vi + cy0 - pad, ui + cx0 - pad
    ys0, xs0 = max(y0, 0), max(x0, 0); ys1, xs1 = min(y0 + S + 2 * pad, win.shape[0]), min(x0 + S + 2 * pad, win.shape[1])
    canvas[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = win[ys0:ys1, xs0:xs1]
    z = 2; big = cv2.cvtColor(cv2.resize(canvas, None, fx=z, fy=z, interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
    b = cv2.GaussianBlur(q, (0, 0), 1.2); gx, gy = cv2.Sobel(b.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(b.astype(np.float32), cv2.CV_32F, 0, 1)
    hi = float(np.percentile(np.hypot(gx, gy)[val], 93)); ed = (cv2.Canny(b, 0.5 * hi, hi, L2gradient=True) > 0) & val
    ey, ex = np.nonzero(ed[cy0:cy0 + S, cx0:cx0 + S]); offx, offy = (-(R["u"] - rad), -(R["v"] - rad)) if raw else (0.0, 0.0)
    for yy, xx in zip(ey, ex):
        Y = int(round((yy + pad + offy) * z)); X = int(round((xx + pad + offx) * z))
        if 0 <= Y < big.shape[0] - 1 and 0 <= X < big.shape[1] - 1:
            big[Y:Y + 2, X:X + 2] = RED
    return fit(big)


def panels(R, status):
    q, win, rad, u, v = R["q"], R["win"], R["rad"], R["u"], R["v"]; qh, qw = q.shape
    p1 = fit(np.where(R["val"], q, 0).astype(np.uint8))
    w3 = cv2.cvtColor(win, cv2.COLOR_GRAY2BGR); cv2.rectangle(w3, (rad, rad), (rad + qw, rad + qh), YEL, max(1, int(round(max(w3.shape) / 250))))
    cv2.rectangle(w3, (int(round(u)), int(round(v))), (int(round(u)) + qw, int(round(v)) + qh), GREEN, max(1, int(round(max(w3.shape) / 250))))
    return [p1, fit(w3), heat(R), zoom(R, True), zoom(R, False)]


def label(txt, w, h=26):
    band = np.full((h, w, 3), 255, np.uint8); cv2.putText(band, txt, (4, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA); return band


if __name__ == "__main__":
    out = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    L = pd.read_csv(W + "frames_split_labels.csv.gz", low_memory=False, usecols=["filename", "site", "agl_m", "sat_source", "match_gsd", "shift_e_m", "shift_n_m", "label_status"])
    man = pd.read_csv(HL.D + "manifest.csv", low_memory=False); man["_idx"] = man.filename.str.extract(r"_(\d+)\.png$", expand=False).astype(float).fillna(-1).astype(int)
    man = man.set_index("filename", drop=False); naip = L.sat_source.eq("NAIP"); s2 = L.sat_source.astype(str).str.startswith("Sentinel"); ver = L.label_status.eq("verified")
    cats = [("A", ver & naip & L.agl_m.between(250, 330), "verified", 3.5), ("B", ver & naip & L.agl_m.between(1000, 1300), "verified", 8.0),
            ("C", ver & s2 & L.agl_m.between(2200, 2600), "verified", 8.0), ("D", L.label_status.eq("line") & naip & L.agl_m.between(250, 700), "rejected", 0.0)]
    rng = np.random.default_rng(seed); rows = []
    for name, mask, kind, min_px in cats:
        cand = L[mask].sample(frac=1.0, random_state=int(rng.integers(1 << 30))).head(120)
        for c in cand.itertuples(index=False):
            R = measure(dict(man.loc[c.filename]))
            if R is None:
                continue
            ok = (R["ratio"] >= 2.0 and np.hypot(R["de_m"], R["dn_m"]) / R["g"] >= min_px and np.hypot(R["de_m"] - c.shift_e_m, R["dn_m"] - c.shift_n_m) <= 1.5 * R["g"]) if kind == "verified" else (R["ratio"] < 1.12)
            if ok:
                rows.append((name, kind, c, R)); print(name, kind, c.filename, "h %.0f m gsd %.2f m/px | shift %.1f m = %.1f px | best %.3f runner-up %.3f ratio %.2f | label shift (%.1f, %.1f) m, measured (%.1f, %.1f) m" % (
                    R["h"], R["g"], np.hypot(R["de_m"], R["dn_m"]), np.hypot(R["de_m"], R["dn_m"]) / R["g"], R["top"], R["second"], R["ratio"], c.shift_e_m, c.shift_n_m, R["de_m"], R["dn_m"]), flush=True); break
    heads = ["1 the frame, top-down", "2 map: yellow = truth, green = fit", "3 similarity at every offset", "4 zoom: edges at the TRUTH", "5 zoom: edges at the FIT"]
    img = np.vstack([np.hstack([label(t, P) for t in heads])] + [np.vstack([label("%s) %s %.0f m flight, %s | shift %.1f m = %.1f px | best/runner-up = %.2f | %s" % (
        n, c.site, R["h"], "NAIP map" if c.sat_source == "NAIP" else "Sentinel-2 map", np.hypot(R["de_m"], R["dn_m"]), np.hypot(R["de_m"], R["dn_m"]) / R["g"], R["ratio"],
        "KEPT (label = measured shift)" if k == "verified" else "REJECTED (ambiguous)"), 5 * P), np.hstack(panels(R, k))]) for n, k, c, R in rows])
    cv2.imwrite(out, img); print("wrote", out, img.shape)
