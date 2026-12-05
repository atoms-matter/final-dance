"""Replay a stop rule and a decision on an exhaustive fine log, with an estimate of the time each frame would take on the Jetson.

run_hytes.py --fine --fine-exhaustive --fine-cfg '{"early_exit": 0}' logs every candidate in the order the chain runs them, with its window
results. A runtime policy is the same chain cut short: by its stop rule (ship: an accepted candidate after the top-5 stage; EV: the
abstain.policy.stop_ev bound after any candidate), by the runtime early exit inside a crop, and by the deadline. So any policy can be
scored and timed offline from one logging run, on any constants:

    time = coarse time x coarse_mult + sum over candidates run (windows x ms_win + per_cand_ms) + verify-z calls x vz_ms

Windows are counted up to the runtime early exit (fine.minima: stop at the first window with >= early_exit inliers). The candidate's own
numbers stay those of the full crop: once a window reaches 60 inliers the full crop rarely gives a different place.
The defaults are the Orin NX emulation measured on an A100 at MPS 5% (2026-11-04): 278 ms per window eager, 124 with TensorRT; verify z
up to 3 s; coarse_mult is unknown until the coarse stage is timed under the same emulation (set it from that run).
"""
import copy
import math

from abstain import features as AF
from abstain import policy as AP

ORIN = dict(ms_win=278.0, per_cand_ms=150.0, vz_ms=3000.0, coarse_mult=4.0, deadline=26.0, early_exit=60)
STAGE_ORDER = ("top5", "two_pass", "regsd", "fallback", "centre")


def windows_run(c, early_exit):
    if c.get("stage") == "coarse":
        return 0
    ws = c.get("wins") or []
    if early_exit:
        hit = next((w[0] for w in sorted(ws, key=lambda w: w[0]) if w[1] >= early_exit), None)
        if hit is not None:
            return hit + 1
    return int(c.get("nwin") or 0)


def coarse_time(rec):
    return float((rec.get("t_total") or 0.0) + (rec.get("t_desc") or 0.0) + (rec.get("t_cfog") or 0.0))


def skipped(rec, model, min_n=20, min_gain=0.0):
    """Fine stages the model's stage-yield table says never paid in this frame's altitude band: fewer than min_gain points per frame that
    reached them, measured on at least min_n frames (abstain.model.EVModel.meta["stage_yield"], made by stage_yield below)."""
    from abstain.model import band_of
    tab = ((getattr(model, "meta", None) or {}).get("stage_yield") or {}).get(str(band_of(rec.get("alt") or 300.0))) or {}
    return {st for st, v in tab.items() if v["n"] >= min_n and v["gain"] <= min_gain}


def replay(rec, kind="ship", model=None, lam=0.0, const=None, ev_cfg=None, ship_cfg=None, skip=False):
    """-> dict(pos, rule, t (s, estimated on the Jetson), windows, n_cands, n_vz, cut). kind: "ship", "ship_ev" (ship's chain and verify
    pool, then decide_ship_ev on what ran) or "ev".
    skip: the EV chain also skips the stages in skipped(rec, model)."""
    k = {**ORIN, **(const or {})}
    fine = rec.get("fine") or {}
    cands = fine.get("cands") or []
    t = coarse_time(rec) * k["coarse_mult"]
    ran, last, cut, wins = [], 1.0, False, 0
    ctx = AF.context(rec, k["early_exit"]) if kind == "ev" else None
    drop = skipped(rec, model) if (skip and kind == "ev") else set()
    for c in cands:
        if c.get("stage") not in STAGE_ORDER or c.get("stage") in drop:
            continue
        if ran:
            if kind in ("ship", "ship_ev"):      # best-ship runs top 5 in full, unless the centre stage ran first (fine.stages centre_first)
                stop = (k.get("centre_first") or c["stage"] != "top5") and any(AP.accepted(x, ship_cfg, rec) for x in ran)
            else:
                stop = AP.stop_ev(ran, ctx, model, ev_cfg)
            if stop:
                break
        if k["deadline"] - t <= 1.5 * last + 0.5:              # fine.stages can_continue
            cut = True
            break
        n = windows_run(c, k["early_exit"])
        dt = (n * k["ms_win"] + k["per_cand_ms"]) / 1000.0
        t, last, wins = t + dt, dt, wins + n
        ran.append(c)
    sub = copy.deepcopy(rec)
    sub["fine"]["cands"] = copy.deepcopy(ran)
    sub["fine"]["timed_out"] = cut
    n_vz = 0
    if kind in ("ship", "ship_ev"):
        pool = sorted([c for c in sub["fine"]["cands"] if c.get("vz") is not None], key=lambda c: -c["inliers"])[:8]
        if k["deadline"] - t > 3.0:
            n_vz = len(pool)
        else:
            for c in sub["fine"]["cands"]:
                c.pop("vz", None)
        d = AP.decide(sub, ship_cfg) if kind == "ship" else AP.decide_ship_ev(sub, model, None, None, {**(ev_cfg or {}), "vz": "logged"})
    else:
        if k["deadline"] - t < k["vz_ms"] / 1000.0 + 0.5:
            for c in sub["fine"]["cands"]:
                c.pop("vz", None)
        d = AP.decide_ev(sub, model, lam, {**(ev_cfg or {}), "vz": "cascade"})
        n_vz = d.get("n_vz", 0)
    t += n_vz * k["vz_ms"] / 1000.0
    return dict(pos=d["pos"], rule=d["rule"], t=round(t, 2), windows=wins, n_cands=len(ran), n_vz=n_vz, cut=cut, rec=sub)


def runtime_view(rec, budget=15.0, ms_win=124.0, gate=None, max_rank=None, centre_first=False):
    """The record the runtime would have made from this exhaustive log: ship's chain cut at an answer or when `budget` seconds of fine
    matching at ms_win per window are spent; max_rank: only coarse ranks up to this get fine candidates (the team's pipeline matches 30).
    Off by default (the user's 9 Nov decisions, docs/FINAL_PIPELINE_DECISIONS.md in MVP_Orin-final, not in this repo), kept as options: gate = skip the heading search
    when z_reported >= gate; centre_first = the centre stage before the grids. Fit on these so the model sees the pools the Jetson will.
    ponytail: the fine candidates and the fused list stay the ones logged with the searched heading; exact only with new logs."""
    r = dict(rec)
    if gate is not None and (r.get("z_reported") or -1e9) >= gate and r.get("searched"):
        r.update(searched=[], z_searched=None, hyp=None)
    f = r.get("fine")
    if f and f.get("cands"):
        cs = [c for c in f["cands"] if not max_rank or (c.get("rank") or 0) <= max_rank]
        if centre_first:
            cs = sorted([c for c in cs if c.get("stage") == "centre"], key=lambda c: c.get("rank") or 0) + [c for c in cs if c.get("stage") != "centre"]
        r["fine"] = dict(f, cands=cs)
        r = replay(r, "ship", None, None, dict(ms_win=ms_win, coarse_mult=0.0, deadline=budget, centre_first=centre_first))["rec"]
    return r


def latency_summary(ts, deadline=26.0):
    ts = sorted(ts)
    if not ts:
        return dict(p50=None, p95=None, over=None)
    q = lambda p: ts[min(len(ts) - 1, int(math.ceil(p * len(ts))) - 1)]
    return dict(p50=round(q(0.5), 1), p95=round(q(0.95), 1), over=round(100 * sum(x > deadline for x in ts) / len(ts), 1))


def _pts(rec, pos):
    from abstain.model import points
    if pos is None:
        return 0
    if rec.get("negative") or (rec.get("fine") or {}).get("impostor"):
        return -20
    return points(math.hypot(*pos), rec.get("sig") or 10.0)


def stage_yield(recs, model, lam=0.0, ev_cfg=None):
    """Points each fine stage adds, per altitude band, on exhaustive logs: for every frame that has candidates of stage S, the EV decision
    on the chain cut just before S against the chain cut just after S. -> {band: {stage: dict(gain=points per frame, n=frames,
    s=seconds the stage took per frame)}}. Bands as abstain.model.BANDS, keys as strings (JSON)."""
    from abstain.model import band_of
    acc = {}
    for r in recs:
        cands = (r.get("fine") or {}).get("cands") or []
        b = str(band_of(r.get("alt") or 300.0))
        for j, st in enumerate(STAGE_ORDER):
            if not any(c.get("stage") == st for c in cands):
                continue
            pts = []
            for upto in (STAGE_ORDER[:j], STAGE_ORDER[:j + 1]):
                sub = copy.deepcopy(r)
                sub["fine"]["cands"] = [c for c in cands if c.get("stage") in upto]
                pts.append(_pts(r, AP.decide_ev(sub, model, lam, {**(ev_cfg or {}), "vz": "cascade"})["pos"]))
            a = acc.setdefault(b, {}).setdefault(st, dict(gain=0.0, n=0, s=0.0))
            a["gain"] += pts[1] - pts[0]
            a["n"] += 1
            a["s"] += sum(float(c.get("s") or 0.0) for c in cands if c.get("stage") == st)
    return {b: {st: dict(gain=round(v["gain"] / v["n"], 4), n=v["n"], s=round(v["s"] / v["n"], 3)) for st, v in d.items()} for b, d in acc.items()}


GRID = dict(p_stop=(0.9, 0.95, 0.97, 0.99), e_stop=(6.0, 7.0, 8.0, 9.0), rival_p8=(0.05, 0.1, 0.2))


def fit_stop(recs, model, lam=0.0, const=None, grid=None, log=print):
    """Stop-rule constants by grid search on the replay of exhaustive logs: the most points, with no more wrong answers than the shipped
    constants (EV_CFG) give and replayed p95 within the deadline; ties go to the lower mean time. -> {p_stop, e_stop, rival_p8}.
    The model is usually fitted on these same records, so its probabilities are in-sample here: keep the result only if the held-out
    report agrees."""
    import itertools
    g = {**GRID, **(grid or {})}
    k = {**ORIN, **(const or {})}

    def run(cfg):
        out = [replay(r, "ev", model, lam, k, cfg) for r in recs]
        pts = sum(_pts(r, o["pos"]) for r, o in zip(recs, out))
        wrong = sum(_pts(r, o["pos"]) == -20 for r, o in zip(recs, out))
        lat = latency_summary([o["t"] for o in out], k["deadline"])
        return pts, wrong, lat["p95"] or 0.0, sum(o["t"] for o in out) / max(len(out), 1)

    ref = run({kk: AP.EV_CFG[kk] for kk in g})
    best, best_key = {kk: AP.EV_CFG[kk] for kk in g}, (ref[0], -ref[3])
    for vals in itertools.product(*g.values()):
        cfg = dict(zip(g, vals))
        pts, wrong, p95, mean_t = run(cfg)
        if wrong <= ref[1] and p95 <= k["deadline"] and (pts, -mean_t) > best_key:
            best, best_key = cfg, (pts, -mean_t)
    log(f"stop rule: {best} ({best_key[0]} points, mean {-best_key[1]:.1f} s; shipped constants {ref[0]} points, {ref[1]} wrong, mean {ref[3]:.1f} s)")
    return best
