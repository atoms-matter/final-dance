"""corro_safe variants replayed on an END-TO-END run of the corroboration rescue (the final_corro arm, job 808167), no GPU.

  python eval/corro_safe_e2e.py RESULTS_ROOT --tag final_corro --metadata-root SETS_ROOT [--md out.md]

RESULTS_ROOT/<tag>/<set>_exact.jsonl and RESULTS_ROOT/<tag>_masked/<set>_exact.jsonl are the pipeline's per-frame results (merged_score.sbatch);
SETS_ROOT/<set>/metadata.csv gives cam_fx for sigma. Every frame the run rescued (why == "corroborate") is rebuilt into the record
nadirx/final_rules.py read at run time (fine candidates from debug.fine with their lat/lon turned back into map metres, the coarse rankers'
lists, z_sweep, z_reported, alt, sigma) and each variant is asked again through final_rules.rescue. corro_safe only ever removes rescues, so:
  - exact sets: a dropped rescue loses that frame's points (results give them: + for a right rescue, -20 for a wrong one);
  - truth-masked sets: every rescue is a false accept; a dropped one is one false accept fewer.
Check column: the team's own rule (corroborate_t 0.98) must reproduce every logged rescue; if it does not, the rebuild is wrong for that frame.
Needs pyproj (map CRS is UTM; the zone is taken from each frame and checked against the logged coarse rank 1).
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nadirx import final_rules as FR  # noqa: E402

T = 0.98
LOGGED_MASKED = False     # --masked-logged-points: score masked rescues by their logged points (high altitude: a 1 km mask can leave the truth in reach)
RANKERS = ("boq", "megaloc", "desc", "cfog_fine", "cfog_coarse", "struct")       # as nadirx/abstain_rec.RANKERS; plus "reported" from debug.coarse.reported
def variants():
    """The team's rule (the rebuild check) + every tools/param/arms/cs_*.json + a few diagnostic single checks."""
    out = {"corro (team, check)": dict(corroborate_t=T)}
    for f in sorted((ROOT / "tools" / "param" / "arms").glob("cs_*.json")):
        c = json.load(open(f))
        c.pop("_comment", None)
        out[f.stem] = c
    out["diag: reach z 4.5 only"] = dict(corroborate_t=T, corro_safe=True, corro_need=0)
    out["diag: verify z >= 1.5 only"] = dict(corroborate_t=T, corro_safe=True, corro_need=0, corro_reach_z="off", corro_vz_min=1.5)
    out["diag: pose only"] = dict(corroborate_t=T, corro_safe=True, corro_need=1, corro_reach_z="off", corro_checks=["pose"])
    return out


VARIANTS = variants()


def sigma(alt, fx):
    return math.hypot(8.0, 3.0 * max(float(alt), 100.0) / float(fx))


class Proj:
    """lat/lon -> map metres in the frame's UTM zone, the zone confirmed by the logged coarse rank 1 (debug.coarse.r1_ll vs q1[0])."""
    def __init__(self):
        from pyproj import Transformer
        self.T, self.cache = Transformer, {}

    def tr(self, epsg):
        if epsg not in self.cache:
            self.cache[epsg] = self.T.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        return self.cache[epsg]

    def for_frame(self, co):
        la, lo = co["r1_ll"]
        q = co["q1"][0]
        zone = int((lo + 180) // 6) + 1
        for z in (zone, zone - 1, zone + 1):
            epsg = (32700 if la < 0 else 32600) + z
            x, y = self.tr(epsg).transform(lo, la)
            if math.hypot(x - q[0], y - q[1]) < 5.0:
                t = self.tr(epsg)
                return lambda a, b, t=t: tuple(t.transform(b, a))
        return None


def candidates(fd, q1, xy):
    """Port of nadirx/abstain_rec.candidates (positions in map metres, no truth offset)."""
    out = []
    for d in fd.get("candidates") or []:
        rank = int(d["rank"])
        spot = q1[rank - 1] if 0 < rank <= len(q1) else None
        pos = list(xy(d["lat"], d["lon"])) if d.get("lat") is not None else None
        c = dict(rank=rank, stage=d["stage"], look=d.get("look"), inliers=int(d["inliers"]), ok=bool(d["ok"]) and pos is not None, pos=pos,
                 spot=spot, h_scale=d.get("h_scale"), h_rot=d.get("h_rot"), hull=d.get("hull"), spread=d.get("spread"))
        if pos is not None and spot is not None:
            c["move_m"] = round(math.hypot(pos[0] - spot[0], pos[1] - spot[1]), 2)      # rounded as the live builder
        out.append(c)
    v = fd.get("verify") or {}
    for (rank, stage, look), z in zip(v.get("cands") or [], v.get("z") or []):
        hit = next((c for c in out if c["rank"] == rank and c["stage"] == stage and c.get("look") == look and "vz" not in c), None)
        if hit is not None and z is not None:
            hit["vz"] = float(z)
    tp = fd.get("two_pass") or {}
    if tp.get("second") is not None and tp.get("lat") is not None:
        rank = int(tp["rank"])
        pos = list(xy(tp["lat"], tp["lon"]))
        spot = q1[rank - 1] if 0 < rank <= len(q1) else None
        c = dict(rank=rank, stage="two_pass", look=None, inliers=int(tp["second"]), ok=bool(tp.get("ok")), pos=pos,
                 spot=spot, h_scale=tp.get("h_scale"), h_rot=tp.get("h_rot"),
                 spread=tp.get("hull", tp.get("spread")))      # as nadirx/abstain_rec.candidates (19 Nov fix: the port had dropped spread
        if spot is not None:                                   # and move_m, which the switch model reads; v5's ivw weights depend on them)
            c["move_m"] = round(math.hypot(pos[0] - spot[0], pos[1] - spot[1]), 2)
        out.append(c)
    return out


def frec(r, fx, proj):
    dbg = r["debug"]
    co, fd = dbg["coarse"], dbg.get("fine") or {}
    xy = proj.for_frame(co)
    if xy is None:
        return None
    q1 = co["q1"]
    rec = dict(alt=float(r["alt"]), sig=sigma(r["alt"], fx), z_sweep=co.get("z_sweep"), z_reported=co.get("z_reported"),
               reported=co.get("reported") or [], fine=dict(cands=candidates(fd, q1, xy), coarse_spots=q1))
    for k in RANKERS:
        rec[k] = (co.get("lists") or {}).get(k) or []
    return rec, xy


def load_fx(root, s):
    with open(Path(root) / s / "metadata.csv") as fh:
        return {row["filename"]: float(row["cam_fx"]) for row in csv.DictReader(fh)}


def main(argv):
    root, tag = Path(argv[0]), argv[argv.index("--tag") + 1] if "--tag" in argv else "final_corro"
    meta = argv[argv.index("--metadata-root") + 1]
    global LOGGED_MASKED
    LOGGED_MASKED = "--masked-logged-points" in argv
    proj = Proj()
    res = {k: dict(exact_pts=0, exact_drop_right=0, exact_drop_wrong=0, masked_fa=0, masked_pts=0) for k in VARIANTS}
    base = dict(exact_pts=0, exact_right=0, exact_wrong=0, masked_fa=0, frames_exact=0, frames_masked=0)
    check_fail, per_set = 0, {}
    for kind, d in (("exact", root / tag), ("masked", root / f"{tag}_masked")):
        for f in sorted(d.glob("*_exact.jsonl")):
            s = f.name[: -len("_exact.jsonl")]
            fx = load_fx(meta, s)
            ps = per_set.setdefault((kind, s), dict(frames=0, rescues=0, kept={k: 0 for k in VARIANTS}, pts={k: 0 for k in VARIANTS}))
            for line in open(f):
                r = json.loads(line)
                base["frames_" + kind] += 1
                ps["frames"] += 1
                if r.get("why") != "corroborate":
                    continue
                pts = int(r.get("points") or 0) if (kind == "exact" or LOGGED_MASKED) else -20
                ps["rescues"] += 1
                if kind == "exact":
                    base["exact_pts"] += pts
                    base["exact_right" if pts > -20 else "exact_wrong"] += 1
                elif pts == -20:
                    base["masked_fa"] += 1
                built = frec(r, fx[r["filename"]], proj)
                for k, cfg in VARIANTS.items():
                    keep = False
                    if built is not None:
                        p, _ = FR.rescue(cfg, built[0])
                        keep = p is not None
                    if k.startswith("corro (team") and not keep:
                        check_fail += 1
                    if keep:
                        ps["kept"][k] += 1
                        ps["pts"][k] += pts
                        if kind == "exact":
                            res[k]["exact_pts"] += pts
                        else:
                            res[k]["masked_pts"] += pts
                            res[k]["masked_fa"] += pts == -20
                    elif kind == "exact":
                        res[k]["exact_drop_right" if pts > -20 else "exact_drop_wrong"] += 1
    out = [f"# corro_safe variants on the end-to-end run `{tag}` ({base['frames_exact']} exact frames, {base['frames_masked']} truth-masked)", "",
           f"Logged rescues: exact {base['exact_right']} right + {base['exact_wrong']} wrong = {base['exact_pts']:+d} points; "
           f"truth-masked false accepts {base['masked_fa']}. Rebuild check: the team's rule reproduces {base['exact_right'] + base['exact_wrong'] + base['masked_fa'] - check_fail} "
           f"of {base['exact_right'] + base['exact_wrong'] + base['masked_fa']} logged rescues.", "",
           "| variant | exact rescue points kept | right rescues dropped | wrong rescues dropped | masked false accepts | masked rescue points | net vs corro on exact (points) |",
           "|---|---|---|---|---|---|---|"]
    for k, v in res.items():
        out.append(f"| {k} | {v['exact_pts']:+d} | {v['exact_drop_right']} | {v['exact_drop_wrong']} | {v['masked_fa']} of {base['frames_masked']} | {v['masked_pts']:+d} | {v['exact_pts'] - base['exact_pts']:+d} |")
    out += ["", "## Per set (rescues kept / points of kept rescues)", "", "| set | kind | frames | rescues | " + " | ".join(k.split(" (")[0] for k in VARIANTS) + " |",
            "|---|---|---|---|" + "---|" * len(VARIANTS)]
    for (kind, s), v in sorted(per_set.items()):
        if v["rescues"]:
            out.append(f"| {s} | {kind} | {v['frames']} | {v['rescues']} | " + " | ".join(f"{v['kept'][k]} ({v['pts'][k]:+d})" for k in VARIANTS) + " |")
    text = "\n".join(out)
    print(text)
    if "--md" in argv:
        Path(argv[argv.index("--md") + 1]).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
