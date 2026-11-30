"""Step 2 (23 Nov): source of the smooth in-frame residual (dev2, resid_dev2.json from resid_dump.py). Rules in AUDIT_1123.md (round 2)."""
import json, math, sys, collections
import cv2, numpy as np
R = json.load(open(sys.argv[1]))
rsd = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
W, H = 320.0, 256.0; NX, NY = 8, 6
for r in R:
    r["img"] = np.array(r["img"]); r["res"] = np.array(r["res"]); r["K"] = np.array(r["K"]); r["Rm"] = np.array(r["R"])
HI = [r for r in R if r["h"] >= 350]
print("frames %d (>= 350 m: %d), matches median %d, reprojection rms median %.2f px" % (len(R), len(HI), np.median([len(r["img"]) for r in R]), np.median([r["rep"] for r in R])))


def binned(S):
    acc = np.zeros((NY, NX, 2)); cnt = np.zeros((NY, NX))
    for r in S:
        bx = np.clip((r["img"][:, 0] / W * NX).astype(int), 0, NX - 1); by = np.clip((r["img"][:, 1] / H * NY).astype(int), 0, NY - 1)
        np.add.at(acc, (by, bx), r["res"]); np.add.at(cnt, (by, bx), 1)
    return acc / np.maximum(cnt, 1)[..., None], cnt


# ---- 1. lens: is the residual field the same in every frame (image coordinates)?
A_, ca = binned([r for r in HI if r["k"] in (0, 1)]); B_, cb = binned([r for r in HI if r["k"] in (2, 3, 4)])
m = (ca >= 30) & (cb >= 30)
rho = np.corrcoef(A_[m].ravel(), B_[m].ravel())[0, 1]
Mf, cm = binned(HI)
print("\n[lens] split-half correlation of the binned mean residual field (image coords, %d bins): %+.2f (rule: consistent if >= 0.5) | mean-field magnitude %.2f px (median bin), max %.2f px" % (
    m.sum(), rho, np.median(np.hypot(*Mf[cm >= 30].T)), np.hypot(*Mf[cm >= 30].T).max()))
# characterise: fit radial k2, k3 (on top of the CSV k1, which is already removed), tangential p1 / p2, focal scale to all residual vectors
X, Y = [], []
for r in HI:
    K = r["K"]; f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    x = (r["img"][:, 0] - cx) / f; y = (r["img"][:, 1] - cy) / f; r2 = x * x + y * y
    # displacement (px) per unit coefficient: radial k1', k2', p1, p2, focal scale s
    Jx = np.c_[f * x * r2, f * x * r2 * r2, f * 2 * x * y, f * (r2 + 2 * x * x), f * x]
    Jy = np.c_[f * y * r2, f * y * r2 * r2, f * (r2 + 2 * y * y), f * 2 * x * y, f * y]
    X += [Jx, Jy]; Y += [r["res"][:, 0], r["res"][:, 1]]
X = np.vstack(X); Y = np.concatenate(Y)
c, *_ = np.linalg.lstsq(X, Y, rcond=None)
print("[lens] pooled fit of the residuals (after each frame's own pose): dk1 %+.4f dk2 %+.4f p1 %+.5f p2 %+.5f focal scale %+.4f | variance explained %.1f %%" % (
    *c, 100 * (1 - np.var(Y - X @ c) / np.var(Y))))


# ---- fix replay: subtract the mean field fitted on the OTHER folds (one model per camera, offline), re-solve the PnP, tilt error vs dtruth
def pnp_tilt(obj, img, K, Rimu):
    ok, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE); best = None
    for rv, tv in zip(rvs or [], tvs or []):
        rv2, tv2 = cv2.solvePnPRefineLM(obj, img, K, None, rv.copy(), tv.copy()); Rw, _ = cv2.Rodrigues(rv2)
        if (-Rw.T @ tv2.ravel())[2] >= 0: continue
        pr, _ = cv2.projectPoints(obj, rv2, tv2, K, None); rep = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, 1))))
        if best is None or rep < best[0]: best = (rep, Rw)
    return None if best is None else np.degrees(cv2.Rodrigues(Rimu.T @ best[1].T)[0].ravel())[:2]


def objpts(r):
    la, lo = np.array(r["lat"]), np.array(r["lon"]); la0, lo0 = la.mean(), lo.mean()
    return np.c_[(la - la0) * 111320.0, (lo - lo0) * 111320.0 * math.cos(math.radians(la0)), -np.array(r["dz"]) * 0.0].astype(np.float64)


def field_at(F, img):
    bx = np.clip((img[:, 0] / W * NX).astype(int), 0, NX - 1); by = np.clip((img[:, 1] / H * NY).astype(int), 0, NY - 1)
    return F[by, bx]


E0, E1, EC = [], [], []
for k in range(5):
    Fk, ck = binned([r for r in HI if r["k"] != k]); Fk = Fk * (ck >= 30)[..., None]
    for r in HI:
        if r["k"] != k: continue
        obj = objpts(r); t0 = pnp_tilt(obj, r["img"], r["K"], r["Rm"]); t1 = pnp_tilt(obj, r["img"] - field_at(Fk, r["img"]), r["K"], r["Rm"])
        if t0 is None or t1 is None: continue
        E0.append(t0 - r["T"]); E1.append(t1 - r["T"])
        # parametric version: the pooled lens fit (all folds; diagnostic)
E0, E1 = np.array(E0), np.array(E1)
print("[lens fix replay, CV] tilt error SD, frames >= 350 m (n %d): as solved x %.2f y %.2f -> mean field removed x %.2f y %.2f deg (rule: both down >= 0.05)" % (
    len(E0), rsd(E0[:, 0]), rsd(E0[:, 1]), rsd(E1[:, 0]), rsd(E1[:, 1])))

# ---- 2. map warp: residuals in ground metres, do different frames agree in the same 150 m cell?
cells = collections.defaultdict(list)
for i, r in enumerate(HI):
    f = r["K"][0, 0]; s = r["h"] / f
    gv = s * (np.outer(r["res"][:, 0], r["Rm"][:2, 0]) + np.outer(r["res"][:, 1], r["Rm"][:2, 1]))   # (north, east) metres
    la, lo = np.array(r["lat"]), np.array(r["lon"])
    ci = (la * 111320 / 150).astype(int); cj = (lo * 111320 * math.cos(math.radians(27.1)) / 150).astype(int)
    for a, b, v in zip(ci, cj, gv):
        cells[(a, b)].append((i, v))
pa, pb, sa, sb = [], [], [], []
for key, L in cells.items():
    byf = collections.defaultdict(list)
    for i, v in L: byf[i].append(v)
    fr = sorted(byf)
    means = {i: np.mean(byf[i], 0) for i in fr if len(byf[i]) >= 3}
    ks = sorted(means)
    for x in range(len(ks)):
        for y in range(x + 1, len(ks)):
            pa.append(means[ks[x]]); pb.append(means[ks[y]])
    for i in fr:
        if len(byf[i]) >= 6:
            h_ = len(byf[i]) // 2; sa.append(np.mean(byf[i][:h_], 0)); sb.append(np.mean(byf[i][h_:], 0))
pa, pb = np.array(pa), np.array(pb)
if len(pa) >= 30:
    rr = np.corrcoef(np.r_[pa[:, 0], pa[:, 1]], np.r_[pb[:, 0], pb[:, 1]])[0, 1]
    rs = np.corrcoef(np.r_[np.array(sa)[:, 0], np.array(sa)[:, 1]], np.r_[np.array(sb)[:, 0], np.array(sb)[:, 1]])[0, 1] if len(sa) > 30 else float("nan")
    print("\n[map warp] residual vectors (ground m) of DIFFERENT frames in the same 150 m cell: %d pairs, r = %+.2f (rule: fixed warp if >= 0.3) | same frame, same cell (two halves): r = %+.2f" % (len(pa), rr, rs))
else:
    print("\n[map warp] only %d cross-frame cell pairs (< 30): not testable" % len(pa))

# ---- 3. relief: smooth-field magnitude per frame vs relief under the matches
sm, rel, te = [], [], []
for r in HI:
    K = r["K"]; u = (r["img"][:, 0] - K[0, 2]) / K[0, 2]; v = (r["img"][:, 1] - K[1, 2]) / K[1, 2]
    B = np.c_[np.ones_like(u), u, v, u * u, u * v, v * v, u * (u * u + v * v), v * (u * u + v * v)]
    fit = np.zeros_like(r["res"])
    for a in (0, 1):
        cc, *_ = np.linalg.lstsq(B, r["res"][:, a], rcond=None); fit[:, a] = B @ cc
    sm.append(float(np.sqrt((fit ** 2).sum(1).mean()))); dz = np.array(r["dz"]); rel.append(float(np.percentile(dz, 95) - np.percentile(dz, 5)))
    te.append(float(np.hypot(*(np.array(r["tilt"]) - r["T"]))))
sp = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
print("\n[relief] GLO-30 relief under the matches: median %.1f m, p90 %.1f m | Spearman(smooth-field magnitude, relief) %+.2f | Spearman(|tilt error|, relief) %+.2f | Spearman(|tilt error|, smooth-field magnitude) %+.2f (rule: relevant if |rho| >= 0.2)" % (
    np.median(rel), np.percentile(rel, 90), sp(sm, rel), sp(te, rel), sp(te, sm)))
print("[relief] expected parallax of the measured relief at the frame edge: median %.2f px" % np.median([rl / r["h"] * r["K"][0, 0] * 0.8 for rl, r in zip(rel, HI)]))

# ---- 4. thermal-PAN displacement vs the sun: direction of the residual in ground coordinates
ang = []; mag = []
for r in HI:
    f = r["K"][0, 0]; s = r["h"] / f
    gv = s * (np.outer(r["res"][:, 0], r["Rm"][:2, 0]) + np.outer(r["res"][:, 1], r["Rm"][:2, 1]))
    ang.append(np.arctan2(gv[:, 1], gv[:, 0])); mag.append(np.hypot(gv[:, 0], gv[:, 1]))
ang = np.concatenate(ang); mag = np.concatenate(mag)
# axial statistics (a displacement along the shadow axis can point either way for raised vs sunken features): doubled angles
C, S_ = (mag * np.cos(2 * ang)).sum() / mag.sum(), (mag * np.sin(2 * ang)).sum() / mag.sum()
Rbar = math.hypot(C, S_); axis = (math.degrees(math.atan2(S_, C)) / 2) % 180
print("\n[sun] residual direction (ground, axial): mean resultant %.3f (rule: relevant if >= 0.2), axis azimuth %.0f deg (shadow axis 121.6 / 301.6 -> %.0f deg mod 180)" % (Rbar, axis, 121.6 % 180))
