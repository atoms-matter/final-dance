"""Tier-1 runner (build plan 7.1): the whole pipeline in-process on dev frames, with the deadline clock, scored with the organisers' rule.
The 5 km search-centre offset and the error signs are hashed from the FILE NAME only. One JSON line per frame.
  tests/env.sh python tools/run_local.py --config cfg.json --metadata eval_d1/metadata.csv --images eval_d1/images --out run.jsonl [--n 20] [--wrong]"""
import argparse, csv, json, math, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT)]
from coarse.common import PRIOR_M
from nadirx import config as C
from nadirx import frame as FR

SIGMA_FLOOR_M, GSD_FACTOR, MIN_ALT_M, BANDS, FAR = 8.0, 3.0, 100.0, [(1, 10), (2, 6), (4, 3), (8, 0)], -20     # team_kit harness/score.py


def points(err, alt, fx):
    s = math.hypot(SIGMA_FLOOR_M, GSD_FACTOR * max(alt, MIN_ALT_M) / fx)
    return next((p for k, p in BANDS if err <= k * s), FAR)


def haversine(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def _rss_gb():
    """Resident memory of this process in GB; Linux reads /proc, elsewhere (Windows, macOS) psutil if installed, else -1."""
    try:
        return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (OSError, AttributeError, ValueError):
        try:
            import psutil
            return psutil.Process().memory_info().rss / 1e9
        except ImportError:
            return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--metadata", required=True); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000000); ap.add_argument("--wrong", action="store_true", help="heading 10 deg, scale 10 %"); ap.add_argument("--budget", type=float, default=27.0)
    ap.add_argument("--err", nargs=2, type=float, metavar=("YAW_DEG", "SCALE"), help="like --wrong with these sizes (e.g. 5 0.3); signs hashed per file as --wrong")
    ap.add_argument("--keys", help="file with one file name per line: only these")
    ap.add_argument("--no-warm", action="store_true", help="skip Pipeline.warm (serve runs it at start-up)")
    ap.add_argument("--mask-truth-m", type=float, default=0, help="impostor test: drop every coarse spot within this many m of the truth (best-ship HN120: 1000)")
    ap.add_argument("--arm", help="JSON overlay merged over the config (tools/param/arms/*.json)")
    ap.add_argument("--prior-sc", action="store_true", help="search centre = the row's lat_sc / lon_sc (eval sets with their own priors, e.g. HN120)")
    ap.add_argument("--abstain-log", help="write one abstention training record per frame here (positions as offsets from the truth)")
    ap.add_argument("--abstain-model", help="run the abstention layer with this ev.json (default: config abstain_model, normally off)")
    ap.add_argument("--rescue", action="store_true", help="with the layer on: let it answer frames left unanswered")
    ap.add_argument("--negative", action="store_true", help="search centre moved 5.5-7.5 km from the truth: the true spot is out of reach and "
                    "every answer is wrong (the layer's off-target frames)")
    a = ap.parse_args()
    import torch
    from nadirx.pipeline import Pipeline
    cfg = C.load(a.config); cfg["images"] = a.images
    if a.arm:
        arm = json.load(open(a.arm)); arm.pop("_comment", None)
        for k_, v_ in (arm.pop("env", None) or {}).items():  # audit 19 Nov: the arm carries its own env switches (read at call time), so the arm alone reproduces a run
            os.environ[str(k_)] = str(v_)
        if "fine_over" in arm:
            cfg["fine_over"] = {**cfg.get("fine_over", {}), **arm.pop("fine_over")}
        cfg.update(arm)
    cfg.update({k: v for k, v in dict(abstain_log=a.abstain_log, abstain_model=a.abstain_model).items() if v})
    if a.rescue:
        cfg["rescue"] = True
    rows = list(csv.DictReader(open(a.metadata)))
    if a.keys:
        keep = set(open(a.keys).read().split()); rows = [r for r in rows if r["filename"] in keep]
    rows = sorted(rows, key=lambda r: FR.u01(r["filename"], "pick"))[:a.n]
    pl = Pipeline(cfg, "cuda" if torch.cuda.is_available() else "cpu", lambda m: print(m, file=sys.stderr))
    if not a.no_warm:
        pl.warm()           # as serve does at start-up
    from nadirx import mem_probe as MP      # MEM_PROBE=<path> (default off): memory readings, nadirx/mem_probe.py
    MP.sample("after_warmup", 0)
    err = dict(yaw_err_deg=a.err[0], scale_err=a.err[1]) if a.err else dict(yaw_err_deg=10.0, scale_err=0.1) if a.wrong else None
    out, tot, n_ans, n_wrong = open(a.out, "w"), 0.0, 0, 0
    for i, r in enumerate(rows):
        m = FR.parse(r); k = m["filename"]
        x, y = pl.coarse.scene.to_map([m["lat_gtruth"]], [m["lon_gtruth"]]); gx, gy = float(x[0]), float(y[0])
        rr, th = (5500.0 + 2000.0 * FR.u01(k, "r")) if a.negative else PRIOR_M * math.sqrt(FR.u01(k, "r")), 2 * math.pi * FR.u01(k, "t")
        prior = None if a.prior_sc else (gx + rr * math.sin(th), gy + rr * math.cos(th))     # None: Pipeline.run uses lat_sc / lon_sc
        t0 = time.monotonic(); deadline = t0 + a.budget; msgs = []
        MP.frame, MP.key = i + 1, k
        final, dbg = pl.run(r, lambda: max(0.0, deadline - time.monotonic()), msgs.append, err=err, key=k, prior_xy=prior,
                           mask=(m["lat_gtruth"], m["lon_gtruth"], a.mask_truth_m) if a.mask_truth_m else None,
                           truth_xy=(gx, gy) if a.abstain_log else None, negative=a.negative)
        MP.sample("after_run", i + 1, seconds=round(time.monotonic() - t0, 3), why=(final or {}).get("why"))
        completed = time.monotonic()                          # wall clock when run() returned (logged only: result_seconds / timed_out for tools/orin/ab_read.py)
        dt = dbg.get("t_total", completed - t0)       # A4: pipeline time only; job B's shadow arms run after it and must not count
        d = msgs[-1] if dt > a.budget and msgs else final        # what the supervisor would have answered
        e = haversine(d["lat"], d["lon"], m["lat_gtruth"], m["lon_gtruth"]) if d.get("lat") is not None else None
        sa = float(r["alt_true"]) if r.get("alt_true") else m["alt"]      # wrong-height sets: the pipeline sees alt, the score uses the true height
        physical_points = points(e, sa, m["cam_fx"]) if d["status"] == "match" else 0     # as fast-candidate 222e83c, but the answer picked above is unchanged
        p = (FAR if a.negative else physical_points) if d["status"] == "match" else 0
        tot += p; n_ans += d["status"] == "match"; n_wrong += p == FAR
        r1 = (dbg.get("coarse") or {}).get("r1_ll")      # Q1 rank 1: what the last-answer rule would answer (gate sweep)
        dbg["coarse_r1_err_m"] = haversine(r1[0], r1[1], m["lat_gtruth"], m["lon_gtruth"]) if r1 else None
        dbg["coarse_r1_points"] = points(dbg["coarse_r1_err_m"], sa, m["cam_fx"]) if r1 else 0
        for arm, sd in (dbg.get("shadow") or {}).items():
            sd["err_m"] = haversine(sd["lat"], sd["lon"], m["lat_gtruth"], m["lon_gtruth"]) if sd.get("lat") is not None else None
            sd["points"] = points(sd["err_m"], sa, m["cam_fx"]) if sd["status"] == "match" else 0
        out.write(json.dumps(dict(filename=k, alt=m["alt"], alt_true=sa, status=d["status"], why=d["why"], conf=d["conf"], err_m=e, points=p, seconds=dt, over=dt > 30,
                                  lat=d.get("lat"), lon=d.get("lon"), physical_points=physical_points,
                                  result_seconds=min(completed, deadline) - t0, timed_out=completed > deadline,
                                  meta_err=err, debug=dbg), default=float) + "\n"); out.flush()
        print(f"{i + 1}/{len(rows)} {k[:12]} alt {m['alt']:.0f} {d['status']} {d['why']} err {e if e is None else round(e, 1)} pts {p} {dt:.1f}s | "
              f"acc {tot / 10 / (i + 1):.4f} answered {n_ans} wrong {n_wrong}"
              + (f" | mem gpu_reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB rss {_rss_gb():.2f} GB" if torch.cuda.is_available() else ""), flush=True)   # audit 19 Nov: memory growth per frame
    print(json.dumps(dict(frames=len(rows), accuracy=tot / 10 / max(1, len(rows)), answered=n_ans, wrong=n_wrong)))


if __name__ == "__main__":
    main()
