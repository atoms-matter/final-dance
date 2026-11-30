"""Abstention v4 replayed on the logs of an end-to-end run, through the run-time code (nadirx.final_rules.apply). No GPU.

  python eval/v4_replay.py RESULTS_ROOT --tag ag_e20 --metadata-root SETS_ROOT --c1 C1_DIR [--arms ag_e21 ag_e20_switch ag_v4] [--vs reg_famlook2]

Every frame of the logged run is rebuilt (eval/corro_safe_e2e.frec + jack_m) and decided again from the gate's own decision:
  gate answer from a fine match   the logged candidate whose distance to the truth equals the logged err_m (found for 1,230 of 1,231)
  gate answer from coarse         kept as logged
  unanswered / logged rescue      asked again (rescue, consensus)
then the arm's switch. Exact when the arm's rescue is the logged run's or stricter (e21 on an e20 run) because the switch only chooses among
logged candidates: nothing new is matched. Truth-masked runs: any answer is a false accept.
Honest switch model per set: a HyTES set whose site is a fit site is scored by a model fitted WITHOUT that ground (its twin flight line left out too; tools/fit_switch.py);
d1raw / HN120raw / P4_test300 / hif sets are not fit sites and use the shipped configs/switch_v4.json.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval"), str(ROOT / "tools")]
import corro_safe_e2e as E  # noqa: E402
from nadirx import final_rules as FR  # noqa: E402

RESCUE_WHY = ("corroborate", "corro_safe", "corro_consensus")
HELD = ("P4_test300", "20150204t194631_ControlledRelease", "20150427t171046_MeteorCrater", "20150428t191950_ControlledRelease",
        "20231012t161514_BrazoriaTX", "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA")
BANDS = [(0, 150), (150, 300), (300, 1000), (1000, 2000), (2000, 1e9)]
ident = lambda a, b: (a, b)


def points(err, sig):
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if err <= k * sig:
            return p
    return -20


def sign_p(b, w):
    n, k = b + w, min(b, w)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def record(r, fx, proj):
    if (r.get("debug") or {}).get("fine_s"):      # FoggyMIND: the fallback replaced the shipped chain's output; the layer reads the chain's own
        r = dict(r, debug=dict(r["debug"], fine=r["debug"]["fine_s"]))
    if not ((r.get("debug") or {}).get("coarse") or {}).get("r1_ll"):      # truth mask removed every coarse spot: nothing to rebuild
        return None
    built = E.frec(r, fx, proj)
    if built is None:
        return None
    rec, xy = built
    fd = (r["debug"].get("fine_s") or r["debug"].get("fine")) or {}
    for c, d in zip(rec["fine"]["cands"], fd.get("candidates") or []):       # same order; the two-pass candidate is appended after them
        c["jack_m"] = d.get("jack_m")
    if len(rec["fine"]["cands"]) > len(fd.get("candidates") or []):
        rec["fine"]["cands"][-1]["jack_m"] = (fd.get("two_pass") or {}).get("jack_m")
    return rec, xy


def gate_final(r, rec, t):
    """The gate's decision in map metres (lat / lon hold x / y), or None when a fine answer cannot be tied to a logged candidate."""
    if r["status"] != "match" or r.get("why") in RESCUE_WHY:
        return dict(status="no_match", lat=None, lon=None, conf=None, why="fallback_guess")
    if r.get("why") != "fine":
        return dict(status="match", lat=None, lon=None, conf=None, why=r.get("why"))
    cs = [c for c in rec["fine"]["cands"] if c.get("pos") is not None]
    c = min(cs, key=lambda c: abs(math.hypot(c["pos"][0] - t[0], c["pos"][1] - t[1]) - r["err_m"]), default=None)
    if c is None or abs(math.hypot(c["pos"][0] - t[0], c["pos"][1] - t[1]) - r["err_m"]) > FR.SAME_M:      # run time ties an answer to its candidate within 2 m
        return None
    return dict(status="match", lat=c["pos"][0], lon=c["pos"][1], conf=None, why="fine")


def replay(root, tag, meta, arms, models):
    """-> rows: dict(set, kind, file, alt, base points, {arm: points}, {arm: switched}). models(set) -> switch model for that set."""
    proj, rows, untied = E.Proj(), [], 0
    for kind, d in (("exact", Path(root) / tag), ("masked", Path(root) / f"{tag}_masked")):
        for f in sorted(d.glob("*_exact.jsonl")):
            s = f.name[: -len("_exact.jsonl")]
            with open(Path(meta) / s / "metadata.csv") as fh:
                gt = {g["filename"]: g for g in csv.DictReader(fh)}
            model = models(s)
            for r in map(json.loads, open(f)):
                g = gt[r["filename"]]
                row = dict(set=s, kind=kind, file=r["filename"], alt=r.get("alt_true") or r["alt"], why=r.get("why"), base=int(r.get("points") or 0), base_ans=r["status"] == "match", new={}, sw={},
                           ans={})
                built = record(r, float(g["cam_fx"]), proj)
                gf = None
                if (r.get("debug") or {}).get("fine_s") and r["status"] == "match" and r.get("why") == "fine":
                    built = None                    # FoggyMIND's fallback answered: run time skips the layer, every arm keeps it
                if built is not None:
                    rec, xy = built
                    t = xy(float(g["lat_gtruth"]), float(g["lon_gtruth"]))
                    gf = gate_final(r, rec, t)
                if gf is None:                      # cannot rebuild: every arm keeps the logged result
                    untied += 1
                    for a in arms:
                        row["new"][a], row["sw"][a], row["ans"][a] = row["base"], False, row["base_ans"]
                    rows.append(row)
                    continue
                gate_pts = int(r.get("points") or 0) if gf["status"] == "match" else 0
                ssig = E.sigma(r["alt_true"], float(g["cam_fx"])) if r.get("alt_true") else rec["sig"]     # wrong-height sets: rules see alt, the score uses the truth
                for a, cfg in arms.items():
                    if cfg.get("switch_model"):
                        FR._SWITCH[cfg["switch_model"]] = model
                    d2, info = FR.apply(cfg, gf, rec, ident, ident)
                    if d2 is gf or d2["lat"] is None:
                        pts = gate_pts
                    else:
                        pts = points(math.hypot(d2["lat"] - t[0], d2["lon"] - t[1]), ssig)
                    row["new"][a], row["sw"][a], row["ans"][a] = pts, bool(info.get("switch")), d2["status"] == "match"
                rows.append(row)
    return rows, untied


def table(rows, arm, other=None):
    """Frame by frame: arm against the logged run (other None) or against another run's logged points {(set, file): points}."""
    def cmp(sel):
        t = dict(n=0, base=0, new=0, better=0, worse=0, wb=0, wn=0, sw=0)
        for r in rows:
            if r["kind"] != "exact" or not sel(r):
                continue
            b = r["base"] if other is None else other.get((r["set"], r["file"]))
            if b is None:
                continue
            n = r["new"][arm]
            t["n"] += 1; t["base"] += b; t["new"] += n; t["better"] += n > b; t["worse"] += n < b; t["wb"] += b == -20; t["wn"] += n == -20; t["sw"] += r["sw"][arm]
        return t
    out = ["| sets | frames | baseline | arm | change | better / worse (sign p) | wrong | switched |", "|---|---|---|---|---|---|---|---|"]
    groups = [("all sets", lambda r: True), ("held out", lambda r: r["set"] in HELD), ("d1raw", lambda r: r["set"] == "d1raw"), ("hif (10 sites)", lambda r: r["set"].startswith("hif_"))]
    groups += [(f"all {lo}-{hi:g} m", lambda r, lo=lo, hi=hi: lo <= r["alt"] < hi) for lo, hi in BANDS]
    groups += [(s, lambda r, s=s: r["set"] == s) for s in sorted({r["set"] for r in rows if r["kind"] == "exact"})]
    for name, sel in groups:
        t = cmp(sel)
        if t["n"]:
            out.append(f"| {name} | {t['n']} | {t['base'] / 10 / t['n']:.4f} | {t['new'] / 10 / t['n']:.4f} | {(t['new'] - t['base']) / 10 / t['n']:+.4f} | "
                       f"{t['better']} / {t['worse']} ({sign_p(t['better'], t['worse']):.3f}) | {t['wb']} -> {t['wn']} | {t['sw']} |")
    return "\n".join(out)


def masked(rows, arm):
    fa = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r["kind"] == "masked":
            a = fa[r["set"]]
            a[0] += 1; a[1] += r["base_ans"]; a[2] += r["ans"][arm]
    return "\n".join(["| truth-masked set | frames | false accepts, logged run | arm |", "|---|---|---|---|"] +
                     [f"| {s} | {a[0]} | {a[1]} | {a[2]} |" for s, a in sorted(fa.items())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--metadata-root", required=True)
    ap.add_argument("--c1", help="C1 records: fit a leave-one-site-out switch model for sets whose site is a fit site")
    ap.add_argument("--arms", nargs="*", default=["ag_e21", "ag_e20_switch", "ag_v4"])
    ap.add_argument("--vs", nargs="*", default=[], help="other logged runs to compare against, frame by frame")
    a = ap.parse_args()
    arms = {n: {k: v for k, v in json.load(open(ROOT / "tools" / "param" / "arms" / f"{n}.json")).items() if k != "_comment"} for n in a.arms}
    shipped = json.load(open(ROOT / "configs" / "switch_v4.json"))
    cache = {}
    if a.c1:
        import fit_switch as FS
        fr = FS.frames(a.c1, shipped["radius"])
        fit_sites = {f["site"] for f in fr}

    def models(s):
        if not a.c1 or s not in fit_sites:
            return shipped
        g = FS.group(s)                     # twin flight lines over the same ground are left out together
        if g not in cache:
            cache[g] = FS.export(FS.fit([f for f in fr if FS.group(f["site"]) != g], shipped["radius"]), shipped["margin"], shipped["radius"])
        return cache[g]

    rows, untied = replay(a.root, a.tag, a.metadata_root, arms, models)
    print(f"# v4 replay on the logs of `{a.tag}` ({sum(r['kind'] == 'exact' for r in rows)} exact frames, {sum(r['kind'] == 'masked' for r in rows)} truth-masked; "
          f"{untied} frames could not be rebuilt and keep the logged result)\n")
    for arm in arms:
        print(f"## {arm} against the logged run `{a.tag}`\n\n{table(rows, arm)}\n\n{masked(rows, arm)}\n")
        for v in a.vs:
            other = {}
            for f in (Path(a.root) / v).glob("*_exact.jsonl"):
                for r in map(json.loads, open(f)):
                    other[(f.name[: -len("_exact.jsonl")], r["filename"])] = int(r.get("points") or 0)
            print(f"## {arm} against the logged run `{v}`\n\n{table(rows, arm, other)}\n")


if __name__ == "__main__":
    main()
