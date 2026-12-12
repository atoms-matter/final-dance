"""Fine section, analysis 4: the shipped build's own logs (confirm9 control arm).

What the logs are: param-logs/exhaustive/confirm9/full/control/*.jsonl = the shipped config (the_chosen_one_final.json) on main
9cd7c2d, PARAM A100, 6 Dec, with an "exhaustive" log: after the decision, every window of up to 30 candidate places is still matched
and logged (debug.exh.runs[*].wins = [window, inliers, geometry ok 0/1, lat, lon, ...]). confirm9 README validity check 3: this arm
gives the same status and position (within 1 m) as the team's own 9cd7c2d benchmark on all 2,368 real frames.
Sets: d1 500, dev2 500, HyTES 780 (13 held-out flights, synthetic), Thermal-UAV 588 (real, 159-330 m); and TRUTH-MASKED copies of
HyTES (780) and Thermal-UAV (588): the true area is removed from every map store out to a radius rho, so every candidate place on a
masked copy is a wrong place and any answer is a look-alike (-20).

Labels:
  - masked copies: every candidate is a wrong place (README validity check 2: no window with >= 12 inliers within 8 sigma of truth).
  - d1 / dev2 real frames: each candidate's photo-centre point (glat/glon) is moved to the drone with the metadata attitude
    (decision-model/build_tables.py attitude_offset; median residual 0.23 sigma) and compared with the truth in sigma.
    Right <= 2 sigma, wrong > 8 sigma.
  - HyTES / Thermal-UAV real frames: no truth file here, so only the ANSWER's inliers on frames scored +10 or +6 (right answers).
Usage: python3 -I fine_shipped_build.py <Main Work folder>
"""
import csv, json, math, statistics as st, sys, collections

MW = sys.argv[1].rstrip("/") + "/"
C = MW + "param-logs/exhaustive/confirm9/full/control/"
META = MW + "reports/final-dance-audit-2026-12-02/truth-metadata/"


def load(f):
    return [json.loads(l) for l in open(C + f) if l.strip()]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def bar(alt):
    return 218 if alt < 1000 else 145


def wrap(a):
    return (a + 180) % 360 - 180


def attitude_offset(m):  # copy of decision-model/build_tables.py
    alt, yaw, p, ro = float(m["alt"]), math.radians(wrap(float(m["yaw"]))), math.radians(wrap(float(m["pitch"]))), math.radians(wrap(float(m["roll"])))
    fwd, rt, y = alt * math.tan(ro), alt * math.tan(p), yaw + math.radians(270)
    return fwd * math.cos(y) - rt * math.sin(y), fwd * math.sin(y) + rt * math.cos(y)


def dist_m(lat0, lon0, lat1, lon1):
    return math.hypot((lat1 - lat0) * 111320.0, (lon1 - lon0) * 111320.0 * math.cos(math.radians(lat0)))


def fine(r):
    return ((r.get("debug") or {}).get("fine") or {})


def dec_cands(r):
    """candidates the decision saw (with the accepted two-pass result added, as build_tables.py does)"""
    fi = fine(r)
    cs = list(fi.get("candidates") or [])
    tp, ans = fi.get("two_pass"), fi.get("answer") or {}
    if tp and tp.get("accepted") and ans.get("stage") == "two_pass":
        cs.append(dict(stage="two_pass", rank=tp["rank"], inliers=tp["second"], ok=True, glat=ans.get("ground_lat"), glon=ans.get("ground_lon")))
    return cs


def exh_windows(r):
    out = []
    for run in (((r.get("debug") or {}).get("exh") or {}).get("runs") or []):
        for w in run.get("wins") or []:
            out.append(dict(rank=run.get("rank"), gsd=run.get("gsd"), inl=w[1], ok=w[2] == 1, lat=w[3], lon=w[4]))
    return out


D = {s: load(s + ".jsonl") for s in ["d1", "dev2", "hytes", "tuav", "hytes_masked", "tuav_masked"]}
NAME = {"d1": "d1", "dev2": "dev2", "hytes": "HyTES", "tuav": "Thermal-UAV", "hytes_masked": "HyTES masked", "tuav_masked": "Thermal-UAV masked"}

print("==== 1. Outcome and fine-stage time per set (shipped build, A100)")
for s, R in D.items():
    tf = [(r.get("debug") or {}).get("t_fine") for r in R]
    tf = [t for t in tf if t is not None]
    print(f"{NAME[s]:<20} frames {len(R):>4} | answered {sum(r['status'] == 'match' for r in R):>4} | points {sum(r['points'] for r in R):>5} | "
          f"wrong (-20) {sum(r['points'] == -20 for r in R):>2} | look-alike answers {sum(bool(r['lookalike']) for r in R):>2} | "
          f"fine time s: median {st.median(tf):.2f} p95 {q(tf, .95):.2f} max {max(tf):.2f} (frames with fine {len(tf)})")

print("\n==== 2. Every wrong answer (beyond 8 sigma) on the shipped build, real and masked")
for s, R in D.items():
    for r in R:
        if r["points"] == -20:
            print(f"  {NAME[s]:<20} {r['case']:<52} {r['filename'][:28]:<28} alt {r['alt']:>7.0f} m | why {r['why']:<12} | "
                  f"error {('%.0f m' % r['err_m']) if r.get('err_m') is not None else 'n/a (masked: truth removed)'} | "
                  f"answer inliers {(fine(r).get('answer') or {}).get('inliers')}")

print("\n==== 3. Wrong places: truth-masked copies (every candidate is a wrong place)")
print("    A = candidates the decision saw that passed the geometry checks; B = every logged window that passed them (exhaustive log)")
for s in ["hytes_masked", "tuav_masked"]:
    R = D[s]
    for lab, cond in (("below 1 km", lambda a: a < 1000), ("1 km and above", lambda a: a >= 1000)):
        RR = [r for r in R if cond(r["alt"])]
        if not RR:
            continue
        A = [(c["inliers"], r) for r in RR for c in dec_cands(r) if c.get("ok")]
        B = [(w["inl"], r) for r in RR for w in exh_windows(r) if w["ok"]]
        b = bar(RR[0]["alt"])
        fr_bar = [r for r in RR if any(c.get("ok") and c["inliers"] >= bar(r["alt"]) for c in dec_cands(r))]
        fr_322 = [r for r in RR if any(w["ok"] and w["inl"] >= 322 for w in exh_windows(r))]
        ans = sum(r["status"] == "match" for r in fr_bar)
        rev = sum(r["status"] != "match" and fine(r).get("revoked") is not None for r in fr_bar)
        print(f"{NAME[s]:<20} {lab:<15} frames {len(RR):>4} | A: n {len(A):>5} p99 {q([a for a, _ in A], .99)} max {max([a for a, _ in A], default=None)} "
              f">= own bar {b}: {sum(a >= b for a, _ in A)} >= 322: {sum(a >= 322 for a, _ in A)} | B: windows {len(B):>6} max {max([a for a, _ in B], default=None)} "
              f">= 322: {sum(a >= 322 for a, _ in B)} (on {len(fr_322)} frames)")
        print(f"{'':<36} frames with a decision candidate >= own bar: {len(fr_bar)} -> answered (look-alike) {ans}, "
              f"withdrawn after an early answer by the ambiguity veto {rev}, not answered for another reason {len(fr_bar) - ans - rev}")
print("-- per masked flight: largest look-alike inliers (decision candidates, geometry ok), its height, look-alike answers")
for s in ["hytes_masked", "tuav_masked"]:
    by = collections.defaultdict(list)
    for r in D[s]:
        by[r["case"]].append(r)
    for case, RR in sorted(by.items(), key=lambda kv: -max([c["inliers"] for r in kv[1] for c in dec_cands(r) if c.get("ok")], default=0)):
        A = [c["inliers"] for r in RR for c in dec_cands(r) if c.get("ok")]
        alts = [r["alt"] for r in RR]
        print(f"  {NAME[s]:<20} {case:<52} heights {min(alts):>5.0f}-{max(alts):<5.0f} m | max {max(A, default=None)} | p99 {q(A, .99)} | "
              f">= own bar {sum(c['inliers'] >= bar(r['alt']) for r in RR for c in dec_cands(r) if c.get('ok'))} | look-alikes {sum(bool(r['lookalike']) for r in RR)}")

print("\n==== 4. Right places: inliers of answers scored +10 or +6 (real frames)")
for s in ["d1", "dev2", "hytes", "tuav"]:
    for lab, cond in (("below 1 km", lambda a: a < 1000), ("1 km and above", lambda a: a >= 1000)):
        v = [(fine(r).get("answer") or {}).get("inliers") for r in D[s] if cond(r["alt"]) and r["why"] == "fine" and r["points"] >= 6]
        v = [x for x in v if x is not None]
        if v:
            print(f"{NAME[s]:<12} {lab:<15} right answers {len(v):>4} | inliers p1 {q(v, .01)} p10 {q(v, .1)} median {st.median(v):.0f} | "
                  f"under 322: {sum(x < 322 for x in v)} ({100 * sum(x < 322 for x in v) / len(v):.0f} %) | reached 322 (early stop fired): {sum(x >= 322 for x in v)}")

print("\n==== 5. d1 and dev2: right vs wrong candidate places, labelled with the metadata attitude (decision candidates, geometry ok)")
allr, allw = [], []
n_both = beat = 0
lose = []
for s in ["d1", "dev2"]:
    meta = {m["filename"]: m for m in csv.DictReader(open(META + s + "/metadata.csv"))}
    R_, W_ = [], []
    for r in D[s]:
        m = meta[r["filename"]]
        t = float(m["lat_gtruth"]), float(m["lon_gtruth"])
        sg = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
        off = attitude_offset(m)
        rr, ww = [], []
        for c in dec_cands(r):
            if not c.get("ok") or c.get("glat") is None:
                continue
            nlat = c["glat"] - off[0] / 111320.0
            nlon = c["glon"] - off[1] / (111320.0 * math.cos(math.radians(c["glat"])))
            d = dist_m(t[0], t[1], nlat, nlon) / sg
            if d <= 2:
                rr.append(c["inliers"])
            elif d > 8:
                ww.append(c["inliers"])
        R_ += rr
        W_ += ww
        if rr and ww:
            n_both += 1
            beat += max(rr) > max(ww)
            if max(rr) <= max(ww):
                lose.append((s, r["filename"][:12], max(rr), max(ww)))
    allr += R_
    allw += W_
    print(f"{s:<5} right places {len(R_):>5} median {st.median(R_):.0f} p10 {q(R_, .1)} | wrong places {len(W_):>4} median {st.median(W_) if W_ else None} "
          f"p99 {q(W_, .99)} max {max(W_, default=None)} | wrong >= 145: {sum(w >= 145 for w in W_)} >= 218: {sum(w >= 218 for w in W_)} >= 322: {sum(w >= 322 for w in W_)}")
print(f"frames with both a right and a wrong place: {n_both}; right place has more inliers on {beat}; exceptions: {lose}")

print("\n==== 6. All wrong places on the shipped build together (d1/dev2 labelled + both masked copies), against the bars")
mw = [c["inliers"] for s in ["hytes_masked", "tuav_masked"] for r in D[s] for c in dec_cands(r) if c.get("ok")]
W = allw + mw
print(f"wrong places {len(W)} | median {st.median(W):.0f} p99 {q(W, .99)} max {max(W)} | >= 145: {sum(w >= 145 for w in W)} | >= 218: {sum(w >= 218 for w in W)} | >= 322: {sum(w >= 322 for w in W)}")
print(f"right places (d1/dev2 labelled) {len(allr)} | median {st.median(allr):.0f} p10 {q(allr, .1)}")

print("\n==== 7. d1 and dev2: right places that FAILED the geometry checks, and what the frame scored")
for s in ["d1", "dev2"]:
    meta = {m["filename"]: m for m in csv.DictReader(open(META + s + "/metadata.csv"))}
    nright = nfail = 0
    nfailall = sum(1 for r in D[s] for c in dec_cands(r) if not c.get("ok"))
    hit = []
    for r in D[s]:
        m = meta[r["filename"]]
        t = float(m["lat_gtruth"]), float(m["lon_gtruth"])
        sg = math.hypot(8, 3 * max(float(m["alt"]), 100) / float(m["cam_fx"]))
        off = attitude_offset(m)
        for c in dec_cands(r):
            if c.get("glat") is None:
                continue
            nlat = c["glat"] - off[0] / 111320.0
            nlon = c["glon"] - off[1] / (111320.0 * math.cos(math.radians(c["glat"])))
            if dist_m(t[0], t[1], nlat, nlon) / sg <= 2:
                nright += 1
                if not c.get("ok"):
                    nfail += 1
                    if c["inliers"] >= bar(r["alt"]):
                        hit.append((r["filename"][:12], c["inliers"], r["points"]))
    print(f"{s}: candidates that failed the checks {nfailall} (their placed point is logged); right-place candidates {nright}, of them failed the checks {nfail}; of those at or above the bar: {len(hit)} -> frame points {[h[2] for h in hit]} (inliers {[h[1] for h in hit]})")

import bisect
print("CALIB")
ed=[0,50,75,100,125,145,170,200,322,10**9]
for a,b in zip(ed,ed[1:]):
    R=sum(a<=x<b for x in allr);Wd=sum(a<=x<b for x in allw);M=sum(a<=x<b for x in mw)
    print(a,b,"right",R,"wrong d1d2",Wd,"share",round(R/max(R+Wd,1),3),"masked wrong",M)
