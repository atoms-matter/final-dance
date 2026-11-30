"""Stage 0, open item 1: corrected truth for the HyTES pipeline sets, and past runs re-scored against it.
Truth rule (as the training labels): per set, line shift = median over clear frames (CFOG best / second >= 1.2); a set is CORRECTED only if it has >= 20 clear frames and >= 0.6
of them within 5 px of the line shift; then each frame's truth moves by its own shift if clear and within 5 px, else by the line shift. Sets failing that keep the raw truth and
are flagged. Writes eval/sets/<set>_tc/ (same images via symlink, metadata.csv with corrected lat_gtruth / lon_gtruth, truth_fix.json).
Re-scoring: each answered frame's position is rebuilt from its debug block (the fine answer's used position: ray or pnp); the rebuild must reproduce the logged err_m against the
raw truth (checked and reported); then points are recomputed against the corrected truth with the harness's own points().
  stage0_truthfix.py write | rescore TAG ..."""
import glob, json, math, os, sys
import numpy as np, pandas as pd
B = "/scratch/yashm.iitp/full_v/eval/"; W = "/scratch/yashm.iitp/hif_fine_v1/stage0/"
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/repo_bench/tools")


def write():
    R = pd.concat([pd.DataFrame([json.loads(l) for l in open(f)]) for f in sorted(glob.glob(W + "offset_pipeline_sets*.jsonl"))], ignore_index=True)   # all measured sets, same rule
    R = R[R.skip.isna()] if "skip" in R else R
    R["clear"] = R.top / R.second >= 1.2; rep = {}
    for s, d in R.groupby("set"):
        q = d[d.clear]
        if len(q) < 20:
            rep[s] = dict(status="raw truth kept: %d clear frames" % len(q)); continue
        me, mn = q.de_m.median(), q.dn_m.median(); dist = np.hypot(q.de_m - me, q.dn_m - mn) / q.g
        if (dist <= 5).mean() < 0.6:
            rep[s] = dict(status="raw truth kept: only %.2f within 5 px" % (dist <= 5).mean()); continue
        own = d.clear & (np.hypot(d.de_m - me, d.dn_m - mn) / d.g <= 5)
        d = d.assign(se=np.where(own, d.de_m, me), sn=np.where(own, d.dn_m, mn), how=np.where(own, "frame", "line")).set_index("name")
        M = pd.read_csv(B + "sets/%s/metadata.csv" % s); lat0 = np.radians(M.lat_gtruth)
        se = M.filename.map(d.se).fillna(me); sn = M.filename.map(d.sn).fillna(mn)
        M["lat_gtruth"] = M.lat_gtruth + sn / 111320.0; M["lon_gtruth"] = M.lon_gtruth + se / (111320.0 * np.cos(lat0))
        o = B + "sets/%s_tc/" % s; os.makedirs(o, exist_ok=True)
        if not os.path.exists(o + "images"):
            os.symlink(B + "sets/%s/images" % s, o + "images")
        M.to_csv(o + "metadata.csv", index=False)
        sj = json.load(open(B + "sets/%s/set.json" % s)); sj.setdefault("map", s); sj["truth_fix"] = "stage0 CFOG shift on the pipeline map"; json.dump(sj, open(o + "set.json", "w"), indent=1)
        rep[s] = dict(status="corrected", line_e_m=float(me), line_n_m=float(mn), frames_own=int(own.sum()), frames_line=int(len(M) - own.sum()))
        json.dump(rep[s], open(o + "truth_fix.json", "w"), indent=1)
    for s, r in rep.items():
        print("%-36s %s" % (s, r))
    json.dump(rep, open(W + "truth_fix_report.json", "w"), indent=1)


def hav(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c); dp, dl = p2 - p1, math.radians(d - b)
    return 2 * 6371000.0 * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def rescore(tags):
    from run_local import points
    rep = json.load(open(W + "truth_fix_report.json"))
    for tag in tags:
        line = "%-22s" % tag.replace("hif_p_", "").replace("hif_", ""); chk = []
        for s, r in sorted(rep.items()):
            if r["status"] != "corrected":
                continue
            f = B + "results/%s/%s_exact.jsonl" % (tag, s)
            if not os.path.exists(f):
                continue
            raw = pd.read_csv(B + "sets/%s/metadata.csv" % s).set_index("filename"); tc = pd.read_csv(B + "sets/%s_tc/metadata.csv" % s).set_index("filename")
            p0, p1 = [], []
            for x in map(json.loads, open(f)):
                a = (((x.get("debug") or {}).get("fine") or {}).get("answer") or {})
                pos = a.get(a.get("used") or "ray") if x.get("status") == "match" else None
                m0, m1 = raw.loc[x["filename"]], tc.loc[x["filename"]]
                if x.get("status") == "match" and pos and "lat" in pos and x.get("why") == "fine":
                    e0 = hav(pos["lat"], pos["lon"], m0.lat_gtruth, m0.lon_gtruth); chk.append(abs(e0 - (x.get("err_m") or 0)))
                    p0.append(points(e0, m0.alt, m0.cam_fx)); p1.append(points(hav(pos["lat"], pos["lon"], m1.lat_gtruth, m1.lon_gtruth), m1.alt, m1.cam_fx))
                else:   # unanswered or not a fine answer: keep the logged points (truth shift ignored for coarse-only answers; reported separately)
                    p0.append(x.get("points") or 0); p1.append(x.get("points") or 0)
            line += " | %s %.3f -> %.3f" % (s.split("_")[1][:10], np.mean(p0) / 10, np.mean(p1) / 10)
        print(line + " | rebuild check: max |err - logged| %.2f m over %d answers" % (max(chk) if chk else float("nan"), len(chk)))


if __name__ == "__main__":
    write() if sys.argv[1] == "write" else rescore(sys.argv[2:])
