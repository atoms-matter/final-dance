"""E4 offline test (21 Nov): pose_refine_q.py on PARAM paths + MINIMA-LoFTR fine-stage refinement per checkpoint (env E4_CKPTS=name=ckpt,...).
Rule (fixed): live run only if the tilt error (frames >= 350 m) is <= 0.48 deg on both axes (shipped refined_distinct+dem 0.54 / 0.54)."""
"""Items 2 + 3 (audit 19 Nov night): does sub-pixel refinement of the LoFTR coarse matches, and/or DEM heights for the PnP ground points, make the image a better tilt sensor?
[REAL: 482 dumped answers (inlier pairs, rectified query, tile), the Cartosat working map, GLO-30.] Measured BEFORE any score run: per-axis tilt precision against the truth-implied
pointing correction (pose/fuse.json dtruth), frames >= 350 m: robust SD of (image tilt - truth - median) and correlation r.
Refinement (no learning, no licence issue): for each inlier, CFOG-style polarity-invariant oriented-gradient descriptors (4 orientations) of the rectified query and the map crop at the
same gsd; template 21 x 21 around the query point, search +-6 px around the coarse map point (the 8-px grid error is <= 4 px), sum of squared differences, sub-pixel by a 2D parabola.
Variants: grid (as shipped), grid + DEM heights, refined, refined + DEM. PnP: IPPE / LM (planar) or iterative 3D with the DEM heights, both from the IMU pose."""
import csv, glob, json, math, os, sys
import cv2, numpy as np
ENG = "/scratch/yashm.iitp/audit_1121/engine_g1"; sys.path[:0] = [ENG, f"{ENG}/fine_bs"]
os.environ.setdefault("NADIR_UTM_LON0", "69")
from nadir.thermal import ThermalMap
from nadir.dem_height import GroundHeight
D = "/scratch/yashm.iitp/audit_1121/dev2/dump_pnp"
MAP = ThermalMap("/scratch/yashm.iitp/audit_1121/dev2/eval/maps/newdev/pre/fine", "newdev")
DEM = GroundHeight("/scratch/yashm.iitp/audit_1121/dev2/dem")
FJ = {x["name"]: x for x in json.load(open("/scratch/yashm.iitp/audit_1121/dev2/fuse.json"))}
def to_original(px, meta, K, R, h):
    s = meta["gsd_m"]; n = meta["north_at_top_edge_m"] - (px[:, 1] + .5) * s; e = meta["east_at_left_edge_m"] + (px[:, 0] + .5) * s
    cam = np.c_[n, e, np.full(len(px), h)] @ R; uv = cam[:, :2] / cam[:, 2:3]; return uv @ K[:2, :2].T + K[:2, 2]
def desc(img):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ch = [cv2.GaussianBlur(np.abs(gx * math.cos(k * math.pi / 4) + gy * math.sin(k * math.pi / 4)), (0, 0), 1.5) for k in range(4)]
    d = np.stack(ch, -1); return (d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-3)).astype(np.float32)
def refine(qd, md, q, m, T=10, S=6):
    out = np.full((len(q), 2), np.nan); QUAL.clear()
    for i, ((qx, qy), (mx, my)) in enumerate(zip(q, m)):
        qx, qy, mx, my = int(round(qx)), int(round(qy)), int(round(mx)), int(round(my))
        if qy - T < 0 or qx - T < 0 or qy + T + 1 > qd.shape[0] or qx + T + 1 > qd.shape[1]: continue
        if my - T - S < 0 or mx - T - S < 0 or my + T + S + 1 > md.shape[0] or mx + T + S + 1 > md.shape[1]: continue
        t = qd[qy - T:qy + T + 1, qx - T:qx + T + 1]; r = md[my - T - S:my + T + S + 1, mx - T - S:mx + T + S + 1]
        if t.std() < 1e-4: continue
        c = cv2.matchTemplate(r, t, cv2.TM_SQDIFF)
        y0, x0 = np.unravel_index(np.argmin(c), c.shape)
        if 0 < y0 < c.shape[0] - 1 and 0 < x0 < c.shape[1] - 1:
            dx = 0.5 * (c[y0, x0 - 1] - c[y0, x0 + 1]) / (c[y0, x0 - 1] - 2 * c[y0, x0] + c[y0, x0 + 1] + 1e-9)
            dy = 0.5 * (c[y0 - 1, x0] - c[y0 + 1, x0]) / (c[y0 - 1, x0] - 2 * c[y0, x0] + c[y0 + 1, x0] + 1e-9)
            out[i] = (mx + (x0 - S) + np.clip(dx, -0.5, 0.5), my + (y0 - S) + np.clip(dy, -0.5, 0.5))
            cxx = c[y0, x0 - 1] - 2 * c[y0, x0] + c[y0, x0 + 1]; cyy = c[y0 - 1, x0] - 2 * c[y0, x0] + c[y0 + 1, x0]
            second = np.partition(c.ravel(), 1)[1] if c.size > 1 else c[y0, x0]
            QUAL[i] = (min(cxx, cyy) / (c[y0, x0] + 1e-6), float(np.median(c) / (c[y0, x0] + 1e-6)))   # peak sharpness, distinctiveness
    return out
def solve(obj, img, K, R, h, planar):
    if planar:
        ok, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
        for rv, tv in zip(rvs, tvs):
            Rw, _ = cv2.Rodrigues(rv)
            if (-Rw.T @ tv.ravel())[2] >= 0: continue
            rv2, tv2 = cv2.solvePnPRefineLM(obj, img, K, None, rv.copy(), tv.copy()); pr, _ = cv2.projectPoints(obj, rv2, tv2, K, None)
            rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
            if best is None or rep < best[0]: best = (rep, cv2.Rodrigues(rv2)[0])
        return None if best is None else best[1]
    # 3D: object frame (n, e, down) with z = -(ground height above the crop-centre ground); start from the IMU attitude and a camera h above the centre
    Rw2c0 = R.T; C0 = np.array([0.0, 0.0, -h]); rv0, _ = cv2.Rodrigues(Rw2c0); tv0 = -Rw2c0 @ C0
    ok, rv, tv = cv2.solvePnP(obj, img, K, None, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    return cv2.Rodrigues(rv)[0] if ok else None
rows = []
QUAL = {}
E4 = [tuple(x.split("=", 1)) for x in os.environ.get("E4_CKPTS", "").split(",") if x]
MODELS = {}
def loftr_refine(name, ck, rect, crop, q, mg):
    """E4 (21 Nov): MINIMA-LoFTR's FINE stage on the brute-force inliers themselves (coarse matches forced = the inliers; no LoFTR coarse matching).
    Each image is padded at its top-left so its inlier points sit exactly on LoFTR's 8-px coarse corners (query points carry the canvas offset, 0-7 px per frame).
    -> refined map points (crop pixel coords), fine std per inlier."""
    import torch
    from einops import rearrange
    if name not in MODELS:
        sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code"); import hif_exp3 as E3
        os.environ.pop("NADIR_COARSE_ONLY", None); m, _ = E3.load(ck)
        MODELS[name] = (m.cuda() if torch.cuda.is_available() else m).eval()
    m = MODELS[name]; dv = next(m.parameters()).device
    oq = (-np.round(q[0])).astype(int) % 8; om = (-np.round(mg[0])).astype(int) % 8          # top-left pads (x, y) that put the points on multiples of 8
    qq = np.round(q).astype(int) + oq; mm = np.round(mg).astype(int) + om
    if (qq % 8).any() or (mm % 8).any():
        return np.full((len(q), 2), np.nan), np.full(len(q), np.nan)
    H = max(rect.shape[0] + oq[1], crop.shape[0] + om[1]); W = max(rect.shape[1] + oq[0], crop.shape[1] + om[0]); H8, W8 = (H + 7) // 8 * 8, (W + 7) // 8 * 8
    def place(a, o):
        z = np.zeros((H8, W8), np.float32); z[o[1]:o[1] + a.shape[0], o[0]:o[0] + a.shape[1]] = a; return z
    i0 = torch.from_numpy(place(rect, oq) / 255.0)[None, None].to(dv); i1 = torch.from_numpy(place(crop.astype(np.float32), om) / max(float(crop.max()), 1.0))[None, None].to(dv)
    with torch.no_grad():
        data = dict(image0=i0, image1=i1, bs=1, hw0_i=i0.shape[2:], hw1_i=i1.shape[2:])
        fc, ff = m.backbone(torch.cat([i0, i1], 0)); (c0, c1), (f0, f1) = fc.split(1), ff.split(1)
        data.update(hw0_c=c0.shape[2:], hw1_c=c1.shape[2:], hw0_f=f0.shape[2:], hw1_f=f1.shape[2:])
        a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c"); b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
        a, b = m.loftr_coarse(a, b, None, None)
        Wc = c0.shape[3]
        ii = torch.from_numpy((qq[:, 1] // 8) * Wc + qq[:, 0] // 8).long().to(dv); jj = torch.from_numpy((mm[:, 1] // 8) * Wc + mm[:, 0] // 8).long().to(dv)
        bb = torch.zeros_like(ii)
        data.update(b_ids=bb, i_ids=ii, j_ids=jj, m_bids=bb, mconf=torch.ones(len(ii), device=dv),
                    mkpts0_c=torch.stack([ii % Wc, ii // Wc], 1).float() * 8, mkpts1_c=torch.stack([jj % Wc, jj // Wc], 1).float() * 8)
        u0, u1 = m.fine_preprocess(f0, f1, a, b, data)
        if u0.size(0) != 0:
            u0, u1 = m.loftr_fine(u0, u1)
        m.fine_matching(u0, u1, data)
    k1 = data["mkpts1_f"].float().cpu().numpy() - om[None, :]
    sd = data["expec_f"][:, 2].float().cpu().numpy() if "expec_f" in data else np.zeros(len(k1))
    return k1.astype(np.float64), sd
names = sorted(FJ)
if len(sys.argv) > 2: names = names[:int(sys.argv[2])]
for name in names:
    z = np.load(f"{D}/{name}.npz"); P = z["inlier_pts"]
    if len(P) < 30: continue
    K, R, h, g = z["K"], z["R"], float(z["h"]), float(z["g"]); meta = json.loads(str(z["meta"])); tile = json.loads(str(z["tile"])); th, tw = z["shape"]
    clat, clon = (tile["lat_min"] + tile["lat_max"]) / 2, (tile["lon_min"] + tile["lon_max"]) / 2
    crop = MAP.crop(clat, clon, tw * g, th * g, g); crop = crop if crop.ndim == 2 else crop.mean(-1)
    if crop.shape[:2] != (th, tw): crop = cv2.resize(crop.astype(np.float32), (int(tw), int(th)))
    qd, md = desc(z["rect"]), desc(crop)
    q = P[:, :2]; mg = P[:, 2:]; mr = refine(qd, md, q, mg)
    ok = np.isfinite(mr[:, 0])
    # DEM heights of the map points (down axis positive): z = -(ground - ground at the crop centre)
    def geo(m):
        n = (th / 2 - m[:, 1]) * g; e = (m[:, 0] - tw / 2) * g
        la = clat + n / 111320.0; lo = clon + e / (111320.0 * math.cos(math.radians(clat)))
        g0 = DEM.ground(clat, clon) or 0.0
        zz = np.array([-( (DEM.ground(a, b) or g0) - g0) for a, b in zip(la, lo)])
        return n, e, zz
    img_all = to_original(q, meta, K, R, h)
    est = {}
    qs = np.array([QUAL.get(i, (0.0, 0.0))[0] for i in range(len(q))]); qd_ = np.array([QUAL.get(i, (0.0, 0.0))[1] for i in range(len(q))])
    okq = ok & (qs >= np.nanpercentile(qs[ok], 40)) if ok.sum() > 50 else ok
    okd = ok & (qd_ >= np.nanpercentile(qd_[ok], 40)) if ok.sum() > 50 else ok
    VARS = [("grid", mg, np.ones(len(q), bool)), ("refined", mr, ok), ("refined_sharp", mr, okq), ("refined_distinct", mr, okd)]
    for nm_, ck_ in E4:
        lr_, st_ = loftr_refine(nm_, ck_, z["rect"], crop, q, mg); okl = np.isfinite(lr_[:, 0])
        okls = okl & (st_ <= np.nanpercentile(st_[okl], 60)) if okl.sum() > 50 else okl   # keep the 60 % most certain (lowest fine std), as the shipped 60 % filter
        VARS += [("loftr_" + nm_, lr_, okl), ("loftr_" + nm_ + "_q", lr_, okls)]
    for var, m, sel in VARS:
        if sel.sum() < 30: continue
        n, e, zz = geo(m[sel]); im = img_all[sel]
        for dem in (False, True):
            obj = np.c_[n, e, zz if dem else np.zeros(len(n))].astype(np.float64)
            Rw = solve(obj, im, K, R, h, planar=not dem)
            if Rw is not None: est[var + ("+dem" if dem else "")] = np.degrees(cv2.Rodrigues(R.T @ Rw.T)[0].ravel())[:2].tolist()
    rows.append(dict(name=name, m=[[None if not np.isfinite(v) else round(float(v), 2) for v in row] for row in mr], h=h, n=int(len(q)), n_ref=int(ok.sum()), shift_px=float(np.nanmedian(np.hypot(*(mr[ok] - mg[ok]).T))) if ok.any() else None, est=est, dtruth=FJ[name]["dtruth"]))
json.dump(rows, open(sys.argv[1], "w"))
H = [r for r in rows if r["h"] >= 350]
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
print(f"frames {len(rows)} (>= 350 m: {len(H)}); refined inliers kept median {np.median([r['n_ref'] / r['n'] for r in rows]):.2f}; refinement shift median {np.median([r['shift_px'] for r in rows if r['shift_px'] is not None]):.2f} px")
for var in ["grid", "grid+dem", "refined", "refined+dem", "refined_sharp+dem", "refined_distinct+dem"] + [v for nm_, _ in E4 for v in ("loftr_" + nm_ + "+dem", "loftr_" + nm_ + "_q+dem")]:
    S = [r for r in H if var in r["est"]]
    if not S: continue
    I = np.array([r["est"][var] for r in S]); T = np.array([r["dtruth"] for r in S]); E = I - T
    print(f"{var:12s} n={len(S)}: error robust SD x {rsd(E[:,0]):.2f} y {rsd(E[:,1]):.2f} deg | r x {np.corrcoef(I[:,0],T[:,0])[0,1]:+.2f} y {np.corrcoef(I[:,1],T[:,1])[0,1]:+.2f} | constant ({np.median(I[:,0]):+.2f}, {np.median(I[:,1]):+.2f}) vs truth ({np.median(T[:,0]):+.2f}, {np.median(T[:,1]):+.2f})")
