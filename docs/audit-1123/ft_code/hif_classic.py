"""Model-free labels, a test: register a frame to its map with NO learned matcher. The frame is rectified north-up from its pose at the matching gsd (as the fine stage does) and slid
over a larger map window centred where the pose puts it; the shift is the peak of a masked normalised cross-correlation, of (a) gradient magnitudes, (b) intensities (sign-free: |ncc|).
Judged on GOOD-label frames: does the shift agree with the label's (stock LoFTR match gated by the flight-line audit)?
  hif_classic.py N [kinds] -> FT/classic.jsonl + a printed table.   CPU only."""
import json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL

RAD_M = float(os.environ.get("CL_RAD_M", 150.0))   # search radius on the ground
REF = {}                                            # frame file name -> RoMa vs LoFTR label distance, px (good frames RoMa also ran on)


def grad(a):
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.2)
    return cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3))


def cfog(a, nb=8):
    """channel features of oriented gradients (Ye et al., multimodal template matching): orientation mod 180 deg (sign-free, so a thermal edge matches an optical edge of
    either polarity) in nb channels weighted by magnitude, smoothed in space and across orientation, unit length per pixel -> H x W x nb"""
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy); ang = np.mod(np.arctan2(gy, gx), np.pi) / np.pi * nb
    F = np.zeros(a.shape + (nb,), np.float32)
    for k in range(nb):
        d = np.abs(ang - k); d = np.minimum(d, nb - d); F[..., k] = mag * np.clip(1.0 - d, 0, None)
    for k in range(nb):
        F[..., k] = cv2.GaussianBlur(F[..., k], (0, 0), 1.5)
    F = 0.25 * np.roll(F, 1, 2) + 0.5 * F + 0.25 * np.roll(F, -1, 2)
    return F / (np.linalg.norm(F, axis=2, keepdims=True) + 1e-3 * (mag.mean() + 1e-6))


def sub(s, v, u):
    """parabolic sub-pixel offset of a peak"""
    def p(a, b, c):
        d = a - 2 * b + c
        return 0.0 if not np.isfinite(d) or d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))
    du = p(s[v, u - 1], s[v, u], s[v, u + 1]) if 0 < u < s.shape[1] - 1 else 0.0
    dv = p(s[v - 1, u], s[v, u], s[v + 1, u]) if 0 < v < s.shape[0] - 1 else 0.0
    return du, dv


def peak(res, sign_free):
    s = np.abs(res) if sign_free else res
    s = np.where(np.isfinite(s), s, -1.0)
    v, u = np.unravel_index(int(np.argmax(s)), s.shape); top = float(s[v, u]); du, dv = sub(s, v, u)
    m = s.copy(); cv2.circle(m, (int(u), int(v)), 6, -1.0, -1)      # the best peak elsewhere
    return u + du, v + dv, top, float(m.max()), float((top - s.mean()) / (s.std() + 1e-9))


def one(a):
    r, = a
    try:
        M = HL.maps(); native, cam = HL.load_native(r)
        yaw, pitch, roll, h = float(r["yaw"]), float(r["pitch"]), float(r["roll"]), float(r["agl_m"])
        g = HL.matching_gsd(h, cam["f_px"]); rq = HL.rectify(native, cam, yaw, pitch, roll, h, g)
        q = rq.image; val = np.asarray(rq.valid, bool); qh, qw = q.shape
        if val.mean() < 0.3:
            return None
        val = cv2.erode(val.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        c_rect = np.array([[qw / 2.0, qh / 2.0]]); c_orig = rq.to_original(c_rect)
        ep, npo = HL.apply_h(HL.ho_pose(cam, yaw, pitch, roll, h), c_orig)[0]       # where the pose puts the rendering's centre
        el, nl = HL.apply_h(r["Ho"], c_orig)[0]                                      # where the label puts it
        rad = int(np.ceil(RAD_M / g))
        win = M.window(r["sat_map"], float(r["lat_gtruth"]), float(r["lon_gtruth"]), ep, npo, g, w=qw + 2 * rad, h=qh + 2 * rad)
        if (win > 0).mean() < 0.8:
            return None
        out = dict(name=r["filename"], site=r["site"], line=str(r["line_id"]), src=r["sat_source"], h=h, g=g, kind=r["kind"], rad=rad,
                   lab=[float((el - ep) / g), float(-(nl - npo) / g)])
        mask = val.astype(np.float32)
        for nm, tq, tw, sf in (("grad", grad(q), grad(win), False), ("int", q.astype(np.float32), win.astype(np.float32), True)):
            res = cv2.matchTemplate(tw, tq, cv2.TM_CCOEFF_NORMED, mask=mask)
            u, v, top, second, z = peak(res, sf)
            out[nm] = [float(u - rad), float(v - rad), top, second, z]
        Fq, Fw = cfog(q), cfog(win); res = 0
        for k in range(Fq.shape[2]):
            res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=mask)
        u, v, top, second, z = peak(res / Fq.shape[2], False)
        out["cfog"] = [float(u - rad), float(v - rad), top, second, z]
        if r["filename"] in REF:
            out["roma_px"] = REF[r["filename"]]
        return out
    except Exception as e:  # noqa: BLE001
        return dict(err=repr(e)[:200])


METHODS = ("grad", "int", "cfog")


def dist(x, nm):
    return float(np.hypot(x[nm][0] - x["lab"][0], x[nm][1] - x["lab"][1]))


def stats(d):
    d = np.asarray(d)
    return "med %4.1f, <=2 px %.2f, <=4 px %.2f, >10 px %.3f" % (np.median(d), (d <= 2).mean(), (d <= 4).mean(), (d > 10).mean())


def table(R):
    def row(tag, S):
        if len(S) < 5:
            return
        print("%-24s n %5d | " % (tag, len(S)) + " | ".join("%s %s" % (nm, stats([dist(s, nm) for s in S])) for nm in METHODS), flush=True)
    row("all", R)
    for s in sorted({x["src"] for x in R}):
        row("map " + s, [x for x in R if x["src"] == s])
    for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 4000)):
        row("height %d-%d" % (lo, hi), [x for x in R if lo <= x["h"] < hi])
    for k in sorted({x["kind"] for x in R}):
        row("label kind " + k, [x for x in R if x["kind"] == k])
    S = [x for x in R if "roma_px" in x]
    if S:
        print("THE BAR (same frames): RoMa vs this label, %d frames: %s" % (len(S), stats([x["roma_px"] for x in S])))
        row("  classic on those frames", S)
    for nm in METHODS:
        print("confidence gate peak / second peak, %s:" % nm)
        for t in (1.05, 1.1, 1.2, 1.35, 1.5, 2.0):
            S = [x for x in R if x[nm][2] / max(x[nm][3], 1e-6) >= t]
            if S:
                print("  ratio >= %.2f: kept %.2f | %s" % (t, len(S) / len(R), stats([dist(s, nm) for s in S])))
    for a, b in (("grad", "int"), ("cfog", "grad"), ("cfog", "int")):
        for tol in (1.0, 2.0):
            S = [x for x in R if np.hypot(x[a][0] - x[b][0], x[a][1] - x[b][1]) <= tol]
            if S:
                print("%s and %s agree within %.0f px: kept %.2f | %s: %s" % (a, b, tol, len(S) / len(R), a, stats([dist(s, a) for s in S])))
    lab = np.array([np.hypot(*x["lab"]) for x in R]); print("for scale: the label's own shift from the pose, px: median %.1f p90 %.1f" % (np.median(lab), np.percentile(lab, 90)))


if __name__ == "__main__":
    from multiprocessing import Pool
    n = int(sys.argv[1]); kinds = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("good",)
    splits = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("train", "val")
    import glob
    for f in glob.glob(HL.FT + "roma/frames.*.jsonl"):           # RoMa's own disagreement with the good (LoFTR) labels, the reference a new label source has to match
        for l in open(f):
            o = json.loads(l)
            if o.get("kind0") == "good" and o.get("de") is not None and o.get("gsd"):
                REF[os.path.basename(o["frame"])] = float(np.hypot(o["de"], o["dn"]) / o["gsd"])
    rows = HL.load_labels(splits, kinds); rng = np.random.default_rng(5); hp = HL.HifPairs(rows, 1)
    if os.environ.get("CL_REF_FIRST"):                               # every good frame RoMa also labelled, then a weighted sample of the rest
        ref = [i for i, r in enumerate(rows) if r["filename"] in REF]; rest = np.setdiff1d(np.arange(len(rows)), ref)
        pr = hp.p[rest] / hp.p[rest].sum(); k = max(0, min(n - len(ref), len(rest)))
        pick = np.r_[ref, rng.choice(rest, size=k, replace=False, p=pr)].astype(int)
    else:
        pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False, p=hp.p)
    print("rows", len(rows), "picked", len(pick), "with a RoMa reference", sum(rows[int(i)]["filename"] in REF for i in pick), flush=True)
    with Pool(int(os.environ.get("HIF_PROCS", 40))) as pool:
        R = pool.map(one, [(rows[int(i)],) for i in pick], chunksize=2)
    errs = [x["err"] for x in R if x and "err" in x]; R = [x for x in R if x and "err" not in x]
    print("frames", len(R), "errors", len(errs), errs[:3], flush=True)
    with open(HL.FT + "classic_%s_%s.jsonl" % ("_".join(kinds), "_".join(splits)), "w") as f:
        for x in R:
            f.write(json.dumps(x) + "\n")
    if R:
        table(R)
