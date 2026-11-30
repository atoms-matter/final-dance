"""Place posterior: which of the places the fine stage found is the true one, or none of them. Used to rescue frames the gate leaves
unanswered. Design, pass rules and reasons: docs/place-rescue.md.

The truth is always inside the 5 km circle, so a frame's wrong answers are look-alike places. The fine candidates are grouped into
places (8 sigma apart); each place scores u = theta . x(place) and "none of these places" scores a constant theta0, so
P = softmax(u_1 .. u_n, theta0). A conditional logit, fitted on which place was right in each frame: it learns from the comparisons
inside a frame and needs no off-target negatives. Decision: on a frame the gate leaves unanswered, answer the most probable place if
P * e_right - 20 * (1 - P) > 0, one threshold for every frame. Only distances between candidates are used, so the same code reads
logging records (offsets from the truth) and live records (map coordinates).
"""
import math

import numpy as np

MIN_INL = 12                        # least inliers for a candidate to count (best-ship's verify list starts at 12)
POSE_S, POSE_R, CLIP = 0.10, 10.0, 4.0   # pose units: 10 % scale, 10 degrees (the wrong-metadata arm's errors); clipped at 4 units
FEATS = ("li", "vz", "vz_missing", "pose_s", "pose_r", "support", "lrank", "move")
SIGNS = dict(li=1, vz=1, vz_missing=0, pose_s=-1, pose_r=-1, support=1, lrank=-1, move=-1)    # expected, reported beside the fit
RIDGE = 1.0
WRONG = -20.0
SWITCH_MARGIN = 0.3                 # exploratory switch arm only


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pose(a):
    hs, hr = a.get("h_scale"), a.get("h_rot")
    s = min(abs(math.log(hs)) / POSE_S, CLIP) if hs else CLIP
    r = min(abs(hr) / POSE_R, CLIP) if hr is not None else CLIP
    return s, r, hs is None or hr is None


def places(rec):
    """-> places, strongest first: dict(pos, x (FEATS order), n (members), inliers, pose_missing)."""
    sig = rec["sig"]
    near = 8.0 * sig
    cs = sorted((c for c in rec["fine"]["cands"] if c.get("ok") and c.get("pos") is not None and c.get("inliers", 0) >= MIN_INL),
                key=lambda c: -c["inliers"])
    groups = []
    for c in cs:
        g = next((g for g in groups if _d(g[0]["pos"], c["pos"]) <= near), None)
        if g is None:
            groups.append([c])
        else:
            g.append(c)
    out = []
    for g in groups:
        a = g[0]
        vzs = [c["vz"] for c in g if c.get("vz") is not None]
        ps, pr, miss = _pose(a)
        x = dict(li=math.log1p(a["inliers"]), vz=max(vzs) if vzs else 0.0, vz_missing=0.0 if vzs else 1.0, pose_s=ps, pose_r=pr,
                 support=math.log(len({(c["rank"], c["stage"]) for c in g})), lrank=math.log(max(min(c["rank"] for c in g), 1)),
                 move=math.log1p((a.get("move_m") or 0.0) / sig))
        out.append(dict(pos=list(a["pos"]), x=np.array([x[k] for k in FEATS]), n=len(g), inliers=a["inliers"], pose_missing=miss))
    return out


def label(rec, ps):
    """Index of the place nearest the truth if within 8 sigma, else len(ps) ("none"). Logging records only: positions are offsets
    from the truth."""
    if not ps:
        return 0
    d = [math.hypot(*p["pos"]) for p in ps]
    i = int(np.argmin(d))
    return i if d[i] <= 8.0 * rec["sig"] else len(ps)


def _Z(X):
    n, k = X.shape
    Z = np.zeros((n + 1, k + 1))
    Z[:n, :k] = X
    Z[n, k] = 1.0
    return Z


def fit(recs, points_fn, ridge=RIDGE, iters=100):
    """recs: logging records (fit population already chosen). points_fn(err_m, sig) -> contest points.
    -> model dict (theta, theta0, mu, sd, e_right, counts)."""
    data = [(ps, label(r, ps), r) for r in recs for ps in [places(r)] if ps]
    if not data:
        raise ValueError("no frame with a usable place to fit on")
    allx = np.concatenate([np.stack([p["x"] for p in ps]) for ps, _, _ in data])
    mu, sd = allx.mean(0), allx.std(0) + 1e-9
    k = len(FEATS)
    Zs = [(_Z((np.stack([p["x"] for p in ps]) - mu) / sd), y) for ps, y, _ in data]
    R = np.diag([ridge] * k + [1e-6])

    def obj(w):
        ll = 0.0
        for Z, y in Zs:
            u = Z @ w
            m = u.max()
            ll += u[y] - m - math.log(np.exp(u - m).sum())
        return ll - 0.5 * w @ R @ w

    w = np.zeros(k + 1)
    cur = obj(w)
    for _ in range(iters):
        g, H = -R @ w, -R.copy()
        for Z, y in Zs:
            u = Z @ w
            p = np.exp(u - u.max())
            p /= p.sum()
            zp = Z.T @ p
            g += Z[y] - zp
            H -= Z.T @ (Z * p[:, None]) - np.outer(zp, zp)
        step = np.linalg.solve(-H, g)
        t, nw, nv = 1.0, w, cur
        while t > 1e-6:
            nw = w + t * step
            nv = obj(nw)
            if nv >= cur - 1e-12:
                break
            t /= 2
        prev, w, cur = cur, nw, nv
        if abs(cur - prev) < 1e-9:
            break
    right = [points_fn(math.hypot(*ps[y]["pos"]), r["sig"]) for ps, y, r in data if y < len(ps)]
    return dict(feats=list(FEATS), theta=w[:k].tolist(), theta0=float(w[k]), mu=mu.tolist(), sd=sd.tolist(),
                e_right=float(np.mean(right)) if right else 0.0, n_frames=len(data), n_right=len(right),
                n_none=len(data) - len(right), loglik=float(cur), ridge=ridge,
                sign_ok={f: bool(SIGNS[f] == 0 or SIGNS[f] * t > 0) for f, t in zip(FEATS, w[:k])})


def posterior(model, rec):
    """-> (places, P over places + "none" as the last entry)."""
    ps = places(rec)
    if not ps:
        return ps, np.array([1.0])
    X = (np.stack([p["x"] for p in ps]) - np.array(model["mu"])) / np.array(model["sd"])
    u = np.r_[X @ np.array(model["theta"]), model["theta0"]]
    P = np.exp(u - u.max())
    return ps, P / P.sum()


def ev_of(model, p):
    return p * model["e_right"] + WRONG * (1.0 - p)


def rescue(rec, model, base):
    """base(rec) -> the gate's decision dict (pos None = no answer). Keeps every gate answer; adds one where the gate has none."""
    d = base(rec)
    if d["pos"] is not None:
        return dict(d, rescued=False)
    ps, P = posterior(model, rec)
    if not ps:
        return dict(d, rescued=False)
    i = int(np.argmax(P[:-1]))
    ev = ev_of(model, float(P[i]))
    if ev > 0:
        return dict(i=None, rule="place_rescue", pos=ps[i]["pos"], P=float(P[i]), ev=ev, rescued=True)
    return dict(d, P=float(P[i]), ev=ev, rescued=False)


def switch(rec, model, base, margin=SWITCH_MARGIN):
    """Exploratory, never judged: where the gate answers, move to another place more than 8 sigma away whose P is >= margin above
    the gate's place (0 when the gate's answer is no place, e.g. a coarse-only answer)."""
    d = base(rec)
    if d["pos"] is None:
        return dict(d, switched=False)
    ps, P = posterior(model, rec)
    if not ps:
        return dict(d, switched=False)
    near = 8.0 * rec["sig"]
    own = next((j for j, p in enumerate(ps) if _d(p["pos"], d["pos"]) <= near), None)
    p_own = float(P[own]) if own is not None else 0.0
    far = [j for j, p in enumerate(ps) if _d(p["pos"], d["pos"]) > near]
    if far:
        j = max(far, key=lambda j: P[j])
        if P[j] >= p_own + margin:
            return dict(i=None, rule="place_switch", pos=ps[j]["pos"], P=float(P[j]), switched=True)
    return dict(d, switched=False)


def census(rec, base):
    """Logging records only. -> (bucket name, gate answered?). Buckets say where the truth was relative to the fine candidates."""
    d = base(rec)
    near = 8.0 * rec["sig"]
    answered = d["pos"] is not None
    if answered and math.hypot(*d["pos"]) <= near:
        return ("right place" if math.hypot(*d["pos"]) > rec["sig"] else "within 1 sigma"), True
    ps = places(rec)
    if ps and label(rec, ps) < len(ps):
        b = "truth among usable places"
    elif any(c.get("pos") is not None and math.hypot(*c["pos"]) <= near for c in rec["fine"]["cands"]):
        b = "truth among filtered candidates"
    else:
        b = "truth never a fine candidate"
    return (("wrong; " if answered else "") + b), answered
