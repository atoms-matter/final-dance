"""Replay of the fine-stage schedule levers on the Orin-emulation per-call log (columns mode,arm,chunk,filename,kind,t_start_s,dt_s,thread,nwin,inliers).

  python tools/v2/replay_fine.py --csv orin_sim_calls.csv [--frames orin_sim_frames.csv] [--json out.json]

The log has one row per fine.match_candidate call: the windows run and the BEST inliers over them. It has NO per-window inliers, no coarse match counts M and
no crop sizes. So every figure is tagged:
  exact       : arithmetic on the log (counts, seconds)
  replay      : a rule applied to the logged call sequence (approximate where the engine's stage / accept state is not in the log; says how)
  upper bound : needs a per-window quantity the log does not have; shown as a sensitivity over the unknown
  not replayable: A4 (M), A6 (crop size), A7 (live clock) need data this log lacks (a match_dump run)
Frames whose total time reaches --bound seconds (default 27, the supervisor's answer time) are DEADLINE-BOUND: saved windows there are spent on deeper
ranks, not returned as time, so ms saved per frame is reported for the other frames only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOP5 = 5            # top-5 stage = the first 5 calls of a frame (the engine runs ranks 1..5 first; two-pass / centre calls come after, so this is a replay approximation)
ACCEPT = 27         # accept_thr of the config


def load(csv, frames=None):
    d = pd.read_csv(csv)
    d = d[d.kind == "fine.match_candidate"].dropna(subset=["nwin"]).copy()
    d["nwin"] = d.nwin.astype(int)
    d["inliers"] = d.inliers.astype(int)
    d = d.sort_values(["arm", "chunk", "filename", "t_start_s"])
    d["rank"] = d.groupby(["arm", "chunk", "filename"]).cumcount() + 1
    d["spw"] = d.dt_s / d.nwin
    if frames:
        f = pd.read_csv(frames, usecols=["arm", "chunk", "filename", "seconds"])
        d = d.merge(f, on=["arm", "chunk", "filename"], how="left")
    return d


def frame_view(d, bound):
    key = ["arm", "chunk", "filename"]
    d = d.copy()
    d["bound"] = (d.seconds >= bound) if "seconds" in d else False
    return d, key


def basics(d, arm):
    a = d[d.arm == arm]
    nf = a.groupby(["chunk", "filename"]).ngroups
    hop = a[a.inliers < 10]
    return dict(frames=nf, calls=len(a), windows=int(a.nwin.sum()), sec=round(a.dt_s.sum(), 1), s_per_window=round(a.dt_s.sum() / a.nwin.sum(), 4),
                windows_per_frame=round(a.nwin.sum() / nf, 2), hopeless_call_share=round(len(hop) / len(a), 3), hopeless_window_share=round(hop.nwin.sum() / a.nwin.sum(), 3),
                hopeless_sec_share=round(hop.dt_s.sum() / a.dt_s.sum(), 3), nwin_hist={int(k): int(v) for k, v in a.nwin.value_counts().head(6).items()},
                )


def a3(d, arm, stop, bound):
    """early_stop_inl = stop: the top-5 stage ends after the first candidate whose inliers >= stop (and >= the accept threshold). The engine also needs that candidate to pass the
    geometry gate (not logged here), so this is an upper bound on what the rule saves."""
    a, key = frame_view(d[d.arm == arm], bound)
    sw = ss = swb = ssb = 0
    nf = a.groupby(["chunk", "filename"]).ngroups
    for _, g in a.groupby(["chunk", "filename"]):
        t5 = g[g["rank"] <= TOP5]
        hit = t5[(t5.inliers >= max(stop, ACCEPT))]
        if len(hit):
            r = int(hit["rank"].iloc[0])
            cut = t5[t5["rank"] > r]
            if bool(g.bound.iloc[0]):
                swb += int(cut.nwin.sum())
                ssb += float(cut.dt_s.sum())
            else:
                sw += int(cut.nwin.sum())
                ss += float(cut.dt_s.sum())
    return dict(stop=stop, windows_saved=sw + swb, windows_saved_per_frame=round((sw + swb) / nf, 2), sec_saved_per_frame_unbound=round(ss / nf, 3), windows_saved_in_bound_frames=swb,
                label="replay (upper bound: gate not logged; top-5 = first 5 calls)")


def a1(d, arm, bound, tau_hopeless=10):
    """A1 candidate cut after the first probe window. Unknown from the log: p = share of candidates ending < 10 inliers that the probe window already shows as empty (cut), and
    q = share of candidates ending >= 27 inliers that the probe wrongly cuts. Sensitivity over p, q. Two probes:
      grid   : the first grid window (no extra window). On a 2 x 2 layout the footprint is split over the windows, so p is lowest here.
      centre : one extra centre window first (+1 window for every candidate not cut), then the grid windows only if it is not empty."""
    a, key = frame_view(d[d.arm == arm], bound)
    nf = a.groupby(["chunk", "filename"]).ngroups
    hop = a[a.inliers < tau_hopeless]
    good = a[a.inliers >= ACCEPT]
    rest = a[(a.inliers >= tau_hopeless) & (a.inliers < ACCEPT)]
    ub = a[~a.bound] if "bound" in a else a
    nfu = ub.groupby(["chunk", "filename"]).ngroups
    out = []
    spw = a.spw.mean()
    hop_u = ub[ub.inliers < tau_hopeless]
    for p in (0.5, 0.7, 0.9):
        # grid probe: a cut hopeless candidate runs 1 window instead of nwin
        grid = p * (hop.nwin - 1).sum()
        # centre probe: cut -> 1 window (the centre one) instead of nwin; kept -> nwin + 1
        cen = p * (hop.nwin - 1).sum() - ((1 - p) * len(hop) + len(rest) + len(good))
        for q in (0.0, 0.02, 0.05):
            out.append(dict(p=p, q=q, grid_windows_saved_per_frame=round(grid / nf, 2), centre_net_windows_saved_per_frame=round(cen / nf, 2),
                            grid_pct_of_windows=round(100 * grid / a.nwin.sum(), 1), centre_pct_of_windows=round(100 * cen / a.nwin.sum(), 1),
                            lost_accepts_per_100_frames=round(100 * q * len(good) / nf, 2),
                            grid_sec_saved_per_frame_unbound=round(p * float((hop_u.nwin - 1).mul(hop_u.spw).sum()) / nf, 3)))
    be = float(len(a) / hop.nwin.sum()) if hop.nwin.sum() else float("nan")      # centre probe nets zero windows when p * sum(hopeless windows) = all calls
    return dict(hopeless_calls_per_frame=round(len(hop) / nf, 2), hopeless_windows_per_frame=round(hop.nwin.sum() / nf, 2), good_calls_per_frame=round(len(good) / nf, 2),
                mean_s_per_window=round(spw, 4), centre_probe_breakeven_p=round(be, 3), table=out,
                label="upper bound / sensitivity: per-window inliers are not in the log")


def a2_tie(d, arm):
    """How often A2 (coverage order) can matter at all: a candidate with a 2 x 2 (or 2 x 3) layout and a centred footprint has equal overlap in every window."""
    a = d[d.arm == arm]
    return dict(share_calls_nwin4=round(float((a.nwin == 4).mean()), 3), share_windows_in_nwin4_calls=round(float(a[a.nwin == 4].nwin.sum() / a.nwin.sum()), 3),
                label="exact counts; A2 alone changes the window order, not the set, so it saves only at the early exit (about one window on the 7.8 % of candidates that exit)")


def early_exit_share(d, arm):
    a = d[d.arm == arm]
    ee = a[a.inliers >= 60]
    return dict(calls_ge60=round(len(ee) / len(a), 3), mean_windows_of_those=round(float(ee.nwin.mean()), 2), windows_per_call_all=round(float(a.nwin.mean()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--bound", type=float, default=27.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    d = load(a.csv, a.frames)
    if "seconds" not in d:
        print("no --frames given: no frame is treated as deadline-bound")
    res = {}
    for arm in sorted(d.arm.unique()):
        dd, _ = frame_view(d, a.bound)
        r = dict(basics=basics(d, arm), early_exit=early_exit_share(d, arm), a2=a2_tie(d, arm), a3=[a3(d, arm, s, a.bound) for s in (60, 100, 150)], a1=a1(d, arm, a.bound))
        if "seconds" in d:
            x = dd[dd.arm == arm]
            r["bound_frames"] = dict(share_of_frames=round(float(x.groupby(["chunk", "filename"]).bound.first().mean()), 3),
                                     share_of_windows=round(float(x[x.bound].nwin.sum() / x.nwin.sum()), 3))
        res[arm] = r
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
