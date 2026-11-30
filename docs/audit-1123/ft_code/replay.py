"""Stage 1 replay simulator: the fine chain's decision rules (nadir/ir_engine.py Engine._pass, as configured by nadirx mvp.json + an arm) re-applied
to an exhaustive log (pipeline cfg exhaustive: every window of every candidate, logged after the clock). Scores any decision rule on CPU.

Copies, in order: top-k (grid, matching gsd) -> two-pass on the best valid near miss -> gsd_retry (top-k at each coarser gsd, stops at an accept)
-> fallback ranks (grid, NO stop at an accept: the highest-inlier accept wins) -> centre ranks (one centred window) -> verify z -> coarse
decision (last-answer rule) when fine has no answer. Window early exit by logged window order; thresholds as thr_of (incl. NADIR_LOWALT_THR);
deadline can_continue = remaining > 1.5 last_candidate_s + 0.5 with the logged per-window seconds (approximate: crop waits are not logged).
Not modelled (off in this pipeline; refused if on): ambiguity_rho, second_looks, dense_windows, weak_defer, early_stop_inl, deep_accept,
stage_order. Known approximations, counted per run: a verify accept of a gsd_retry candidate (the engine places it with the matching-gsd
rectifier: a quirk) and a near miss whose two-pass crop was not logged.

  replay.py TAG [--sets a,b] [--set-cfg key=value ...] [--budget 27] [--no-deadline] [--validate] [--out frames.jsonl]
  TAG = full_v results folder hif_p_<TAG> of an exhaustive run."""
import argparse, csv, json, math, os, sys
from collections import Counter, defaultdict

RES = "/scratch/yashm.iitp/full_v/eval/results/"
SETS = "/scratch/yashm.iitp/full_v/eval/sets/"
SIGMA_FLOOR_M, GSD_FACTOR, MIN_ALT_M, BANDS, FAR = 8.0, 3.0, 100.0, [(1, 10), (2, 6), (4, 3), (8, 0)], -20


def points(err, alt, fx):
    s = math.hypot(SIGMA_FLOOR_M, GSD_FACTOR * max(alt, MIN_ALT_M) / fx)
    return next((p for k, p in BANDS if err <= k * s), FAR)


def haversine(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def secs(wins, nw):
    """Seconds of the first nw windows. A run served from the engine's match cache (a duplicate spot -> the same crop bytes) carries the first
    call's timestamps, so its first window looks negative: it cost ~0 then, as it does in the timed chain (the cache hits there too)."""
    if wins and (wins[0][5] or 0.0) < 0:
        return 0.0
    return sum(max(0.0, w[5] or 0.0) for w in wins[:nw])


def chosen(wins, e):
    """match_candidate's result window with early exit e: the first strictly better window; stop once it has >= e inliers.
    -> (window row or None, windows run)."""
    b, n = None, 0
    for row in wins:
        n += 1
        if b is None or row[1] > b[1]:
            b = row
        if e and b[1] >= e:
            break
    return b, n


class Frame:
    def __init__(self, x):
        self.x, self.e = x, x["debug"]["exh"]
        self.runs = {(r["gsd"], r["policy"], r["rank"]): r for r in self.e["runs"]}
        self.n = len(self.e["cands"])


def replay(fr, P, budget=27.0, deadline=True, notes=None):
    """One frame -> dict(status, lat, lon, stage, rank, inl, why). P = the chain's settings (exh cfg + overrides)."""
    notes = notes if notes is not None else Counter()
    x, e = fr.x, fr.e
    for k in ("ambiguity_rho", "second_looks", "dense_windows", "weak_defer", "early_stop_inl", "deep_accept", "stage_order"):
        if P.get(k):
            raise ValueError("replay does not model %s" % k)
    E = int(P["early_exit"] or 0)
    alt = float(x["alt"])
    lo_ = P.get("lowalt")

    def thr_of(rank, st):
        if rank <= P["topk"] and st in ("top5", "regsd", "dense"):
            t = P["accept_thr"]
        elif st == "centre" and P.get("centre_accept_thr") is not None:
            t = P["centre_accept_thr"]
        else:
            t = P["fallback_accept_thr"]
        if lo_ and alt < float(lo_.split(":")[1]):  # the engine's _alt = height_agl_m = the record's alt
            t = int(round(t * float(lo_.split(":")[0])))
        return t
    # clock: remaining at the fine stage's first candidate = budget - (coarse + fine preprocessing/retrieval)
    st_ = e.get("stages") or {}
    ts = float(P.get("time_scale") or 1.0)     # E3 Orin gate: every logged second x this factor (coarse, preprocessing, windows, verify)
    t_used = [ts * (float(x["debug"].get("t_coarse") or 0.0) + float(st_.get("decode_preprocess") or 0.0) + float(st_.get("retrieval") or 0.0))]
    lcs = [float(e.get("lcs0") or 1.0)]
    remaining = lambda: budget - t_used[0] if deadline else 1e9
    can_continue = lambda: remaining() > 1.5 * lcs[0] + 0.5
    best, near, vc = dict(inl=-1), dict(inl=-1), []
    visited = []

    def candidate(rank, policy, st, gsd=1.0):
        nonlocal best
        r = fr.runs.get((gsd, policy, rank))
        if r is None:
            notes["missing_run"] += 1
            return
        b, nw = chosen(r["wins"], (0 if (P.get("no_early") or (P.get("no_early_top5") and st == "top5")) else E) if policy == "grid" else 0)
        if P.get("agree_sig") and policy == "grid":     # Stage 3 variant: every window run, evidence = inliers of the valid windows agreeing with the best one
            b, nw = chosen(r["wins"], 0)
            if b is not None and b[2] and b[3] is not None:
                lim = P["agree_sig"] * P["_sig"]
                tot = sum(w[1] for w in r["wins"] if w[2] and w[3] is not None and haversine(w[3], w[4], b[3], b[4]) <= lim)
                b = [b[0], tot] + list(b[2:])
        if P.get("pool") and policy == "grid" and r.get("pool") and not (E and b is not None and b[1] >= E and not P.get("no_early")):
            pr = r["pool"]     # cfg pool_ransac: the pooled fit replaces the best window when it has >= pool inliers and more than it
            if pr[0] >= P["pool"] and pr[0] > (b[1] if b is not None else 0) and pr[2] is not None:
                b = [-1, pr[0], pr[1], pr[2], pr[3], None] + ([pr[4]] if len(pr) > 4 else [])
        dt = ts * secs(r["wins"], nw)
        visited.append((gsd, policy, rank, nw))     # what the timed chain has actually matched (for features available at decision time)
        t_used[0] += dt
        lcs[0] = max(min(dt, 8.0), 0.5 * lcs[0])
        if b is None:
            return
        inl, ok = b[1], bool(b[2])
        thr = thr_of(rank, st)
        if P.get("verify_accept") and len(b) > 6 and inl >= 12:  # H exists (logged for >= 10 inliers)
            vc.append(dict(inl=inl, rank=rank, st=st, gsd=gsd, win=b[0], z=(r.get("z") or {}).get(str(b[0]), "nz"), lat=b[3], lon=b[4]))
        if ok and inl >= thr and inl > best["inl"]:
            best = dict(inl=inl, rank=rank, stage=st, lat=b[3], lon=b[4], gsd=gsd, win=b[0])
        elif st == "top5" and ok and P["two_pass_min"] <= inl < thr and inl > near["inl"]:
            near.update(inl=inl, rank=rank, win=b[0])

    k = P["topk"]
    for rank in range(1, min(k, fr.n) + 1):
        if not can_continue():
            break
        candidate(rank, "grid", "top5")
    if best["inl"] < 0 and P["two_pass"] and near["inl"] >= 0 and can_continue():
        tp = [t for t in e.get("two_pass", []) if t["rank"] == near["rank"] and t["win"] == near["win"]]
        if not tp:
            notes["two_pass_not_logged"] += 1
        elif not tp[0].get("skipped"):
            b, nw = chosen(tp[0]["wins"], E)
            t_used[0] += ts * secs(tp[0]["wins"], nw)
            if b is not None and b[2] and b[1] >= P["accept_thr"]:  # second_pass: the raw accept_thr (no low-altitude factor)
                best = dict(inl=b[1], rank=near["rank"], stage="two_pass", lat=b[3], lon=b[4], gsd=1.0)
    if best["inl"] < 0 and P.get("gsd_retry"):
        for mult in P["gsd_retry"]:
            if best["inl"] >= 0 or not can_continue():
                break
            for rank in range(1, min(k, fr.n) + 1):
                if best["inl"] >= 0 or not can_continue():
                    break
                candidate(rank, "grid", "regsd", float(mult))
    if best["inl"] < 0:
        lo, hi = P["fallback_ranks"]
        for rank in range(lo, min(hi, fr.n) + 1):
            if not can_continue():
                break
            candidate(rank, "grid", "fallback")
    if best["inl"] < 0 and P["centre_fallback"]:
        lo, hi = P["centre_ranks"]
        for rank in range(lo, min(hi, fr.n) + 1):
            if not can_continue():
                break
            candidate(rank, "center_only", "centre")
    va = P.get("verify_accept")
    if best["inl"] < 0 and va and vc and remaining() > 3.0:
        vtop = sorted(vc, key=lambda c: -c["inl"])[:8]  # stable, as Python's sort in the engine
        if any(c["z"] == "nz" for c in vtop):
            notes["verify_z_not_logged"] += 1
        zs = [c["z"] if isinstance(c["z"], (int, float)) else float("nan") for c in vtop]
        t_used[0] += ts * float(e.get("z_s") or 0.0) * len(vtop) / max(1, sum(len(r.get("z") or {}) for r in e["runs"]))
        ok_i = [i for i, c in enumerate(vtop) if c["inl"] >= va[0] and math.isfinite(zs[i])]
        if ok_i:
            b = max(ok_i, key=lambda i: zs[i])
            cen = fr.e["cands"]
            la0, lo0 = cen[vtop[b]["rank"] - 1]
            far = max([zs[i] for i, c in enumerate(vtop) if math.isfinite(zs[i]) and
                       math.hypot((cen[c["rank"] - 1][0] - la0) * 111320.0, (cen[c["rank"] - 1][1] - lo0) * 111320.0 * math.cos(math.radians(la0))) > 600.0] + [-9.0])
            if zs[b] >= va[1] and zs[b] >= far + va[2]:
                c = vtop[b]
                if c["gsd"] != 1.0:
                    notes["verify_regsd_quirk"] += 1
                best = dict(inl=c["inl"], rank=c["rank"], stage="verify", lat=c["lat"], lon=c["lon"], gsd=c["gsd"])
    if best["inl"] >= 0 and best.get("lat") is not None and P.get("recentre") and best["stage"] == "top5":
        # Stage 3 variant "re-centre every accepted candidate": the answer's crop matched again on a tight crop around its footprint (the logged
        # two-pass of that candidate and window); its placement replaces the answer's when valid with >= recentre x the answer's inliers
        tp = [t for t in e.get("two_pass", []) if t["rank"] == best["rank"] and t["win"] == best.get("win") and not t.get("skipped")]
        if tp:
            b2, _ = chosen(tp[0]["wins"], 0)
            notes["recentre_available"] += 1
            if b2 is not None and b2[2] and b2[3] is not None and b2[1] >= P["recentre"] * best["inl"]:
                best["lat"], best["lon"] = b2[3], b2[4]; notes["recentre_used"] += 1
    if best["inl"] >= 0 and best.get("lat") is not None and P.get("pos_median"):
        # Stage 3 variant: answer = median position of the valid windows (>= pos_median inliers) the chain ran that agree within 2 sigma with the best
        lim = 2 * P["_sig"]; seen = {(g, po, rk): nw for g, po, rk, nw in visited}; pts = []
        for r in e["runs"]:
            k_ = (r["gsd"], r["policy"], r["rank"])
            if k_ in seen and r["gsd"] == 1.0:
                pts += [(w[3], w[4]) for w in r["wins"][:seen[k_]] if w[2] and w[3] is not None and w[1] >= P["pos_median"] and haversine(w[3], w[4], best["lat"], best["lon"]) <= lim]
        if len(pts) >= 2:
            pts.sort(); best["lat"] = sorted(a for a, b in pts)[len(pts) // 2]; best["lon"] = sorted(b for a, b in pts)[len(pts) // 2]
    if best["inl"] >= 0 and best.get("lat") is not None:
        return dict(status="match", lat=best["lat"], lon=best["lon"], why="fine", stage=best["stage"], rank=best["rank"], inl=best["inl"], t=round(t_used[0], 2), visited=visited)
    cd = e.get("coarse_dec") or {}
    return dict(status=cd.get("status"), lat=cd.get("lat"), lon=cd.get("lon"), why=cd.get("why"), stage=None, t=round(t_used[0], 2))


# Stage 1.5 dev-A / dev-B (fixed before any replay result): HyTES sets by the site cluster's dev fold (stage0 frames_split_labels), tuav_val by site
# (city1 + nudt + city7 = A, village5 = B; a site never in both), P4_val300 by file index (0-149 = A, 150-299 = B).
FOLD_A = {"20150204t194631_ControlledRelease", "20150428t191950_ControlledRelease", "20150427t171046_MeteorCrater_tc", "mt_train_old_20150427171046_s0",
          "mt_train_old_20230622114838_s0", "mt_train_20210526t225210_ImperialCA_s0", "mt_train_20210824t104744_KirunaSE_s0"}
FOLD_B = {"20140703t172752_CanyonLands_tc", "mt_train_old_20140703172752_s0", "20190501t210017_YoloCA_tc", "20231109t121336_AgulhasBox5ZA_tc",
          "20231109t121532_AgulhasBox5ZA_tc", "mt_train_old_20231109121336_s0", "hif_SwartbergBox7ZA_tc"}


def fold_of(s, fn):
    if s in FOLD_A:
        return "A"
    if s in FOLD_B:
        return "B"
    if s == "tuav_val":
        return "B" if "village5" in fn else "A"
    if s == "P4_val300":
        return "A" if int(fn.split("_")[-1].split(".")[0]) < 150 else "B"
    return None


def load_meta(s):
    return {r["filename"]: r for r in csv.DictReader(open(SETS + s + "/metadata.csv"))}


def score(d, m):
    if d["status"] != "match" or d.get("lat") is None:
        return None, 0
    err = haversine(d["lat"], d["lon"], float(m["lat_gtruth"]), float(m["lon_gtruth"]))
    return err, points(err, float(m["alt"]), float(m["cam_fx"]))


def frames(tag, s):
    f = RES + "hif_p_%s/%s_exact.jsonl" % (tag, s)
    import lustre_safe as LS
    if not LS.ok(f):
        print("replay.frames: SKIP locked or missing file %s" % f, file=sys.stderr)
        return
    for l in open(f):
        yield json.loads(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--sets"); ap.add_argument("--set-cfg", nargs="*", default=[])
    ap.add_argument("--budget", type=float, default=27.0); ap.add_argument("--no-deadline", action="store_true")
    ap.add_argument("--validate", action="store_true", help="compare with the run's own (timed) answers")
    ap.add_argument("--out"); ap.add_argument("--fold", choices=["A", "B"], help="only dev-A or dev-B frames")
    a = ap.parse_args()
    over = {}
    for kv in a.set_cfg:
        k, v = kv.split("=", 1)
        over[k] = json.loads(v)
    sets = a.sets.split(",") if a.sets else sorted(f[:-12] for f in os.listdir(RES + "hif_p_" + a.tag) if f.endswith("_exact.jsonl"))
    out = open(a.out, "w") if a.out else None
    tot = defaultdict(lambda: [0, 0.0, 0.0, 0, 0, 0])  # n, replay pts, run pts, same answer, wrong (-20), no exh
    notes, mism = Counter(), []
    for s in sets:
        meta = load_meta(s)
        for x in frames(a.tag, s):
            if a.fold and fold_of(s, x["filename"]) != a.fold:
                continue
            ex = (x.get("debug") or {}).get("exh")
            T = tot[s]
            T[0] += 1
            T[2] += (x.get("points") or 0) / 10
            if not ex or ex.get("error"):
                notes["no_exh" if not ex else "exh_error"] += 1
                T[1] += (x.get("points") or 0) / 10; T[5] += 1
                continue
            P = dict(ex["cfg"], lowalt=ex.get("lowalt")); P.update(over)
            d = replay(Frame(x), P, a.budget, not a.no_deadline, notes)
            err, p = score(d, meta[x["filename"]])
            T[1] += p / 10; T[4] += p == FAR
            # same answer: the same status and points and the same position (1 frame = 0.5 m); a no_match's guess label (coarse_guess /
            # flat_guard / fallback_guess: the 86-version search after fine, not replayed) scores 0 either way
            same = (d["status"] == x["status"]) and (p == x["points"]) and ((err is None and x["err_m"] is None) or (err is not None and x["err_m"] is not None and abs(err - x["err_m"]) < 0.5) or (d["status"] != "match" and x["status"] != "match"))
            T[3] += same
            if a.validate and not same:
                fa = ((x["debug"].get("fine") or {}).get("answer") or {})
                mism.append((s, x["filename"], x["status"], x["why"], fa.get("stage"), fa.get("rank"), fa.get("inliers"), x["points"], round(x["seconds"], 1),
                             d["status"], d["why"], d.get("stage"), d.get("rank"), d.get("inl"), p, d["t"]))
            if out:
                out.write(json.dumps(dict(set=s, filename=x["filename"], alt=x["alt"], err=err, points=p, run_points=x["points"], **d)) + "\n")
    print("%-42s %5s %8s %8s %7s %5s" % ("set", "n", "replay", "run", "same%", "wrong"))
    N = R = Q = SM = 0
    for s in sets:
        n, r, q, sm, w, ne = tot[s]
        print("%-42s %5d %8.4f %8.4f %6.1f%% %5d%s" % (s[:42], n, r / max(n, 1), q / max(n, 1), 100 * sm / max(1, n - ne), w, " noexh %d" % ne if ne else ""))
        N += n; R += r; Q += q; SM += sm
    print("%-42s %5d %8.4f %8.4f %6.1f%%" % ("ALL", N, R / max(N, 1), Q / max(N, 1), 100 * SM / max(1, N - sum(t[5] for t in tot.values()))))
    print("notes:", dict(notes))
    if a.validate:
        print("mismatches (set, file, run: status why stage rank inl pts s | replay: status why stage rank inl pts t):")
        for m in mism[:60]:
            print(" ", *m)


if __name__ == "__main__":
    main()
