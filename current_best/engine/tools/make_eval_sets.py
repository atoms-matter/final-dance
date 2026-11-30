"""Eval sets for the full_v PARAM run: each Nadir-format set (queries.json + gt.json or truth.json) -> <out>/sets/<set>/metadata.csv
(the organisers' columns, lat_sc / lon_sc = the set's own prior; run with run_local.py --prior-sc) + images/ (symlinks), and one
<out>/maps/<map>/config.json per map (preprocess settings + run settings). d1 rows (d1, HN120) come from the d1 metadata.csv with only the
prior replaced, so camera and distortion stay exactly as in the laptop checks.
  python tools/make_eval_sets.py --out /scratch/yashm.iitp/full_v/eval --d1 /scratch/yashm.iitp/full_v/eval_d1 --weights /scratch/yashm.iitp/full_v/weights"""
import argparse, csv, json, os
from pathlib import Path

E = "/scratch/yashm.iitp/eval_testing"
R = "/scratch/yashm.iitp/fine_retrieval_fine_tuning/refs"
HY = ["20150204t194631_ControlledRelease", "20150428t191950_ControlledRelease", "20150427t171046_MeteorCrater", "20231012t161514_BrazoriaTX",
      "20231109t121336_AgulhasBox5ZA", "20231109t121532_AgulhasBox5ZA"]
SEEN = ["20190501t210017_YoloCA", "20140703t172752_CanyonLands", "20231108t114246_HytesTestBoxZA"]     # split_v2: train / train / val for boq_main, megaloc_main
# map -> (fine ref folder holding reference_map/<map_name>/ref.tif, map_name)
MAPS = {"d1": (f"{E}/cartosat/ref_full", "d1"), "p4": (f"{E}/p4/ref_b", "p4"), **{s: (f"{R}/{s}", "d1") for s in HY + SEEN}}
# set -> (folder, map, group)
SETS = {"d1": (f"{E}/queries/q_prior5km", "d1", "d1 (tuned here)"), "HN120": (f"{E}/cartosat/halves/HN120", "d1", "d1 (tuned here)"),
        "P4_val300": (f"{E}/p4/halves/val300", "p4", "P4 (partly held out)"), "P4_test300": (f"{E}/cartosat/halves/H_P4_test300", "p4", "held out"),
        **{s: (f"{E}/cartosat/halves/H_{s}", s, "held out") for s in HY},
        **{s: (f"{E}/hytes_eval/in/{s}", s, "seen by coarse training") for s in SEEN}}
COLS = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy",
        "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]


def truth(d):
    if (d / "gt.json").exists():
        return {k: (v["gt_lat"], v["gt_lon"]) for k, v in json.load(open(d / "gt.json")).items()}
    return {k: (v["lat"], v["lon"]) for k, v in json.load(open(d / "truth.json")).items()}


def rows_of(d, d1rows):
    gt = truth(d)
    for q in json.load(open(d / "queries.json")):
        img = Path(q["image"]) if os.path.isabs(q["image"]) else d / q["image"]
        fn = img.name
        if d1rows is not None:      # d1 frame: the laptop row, own prior
            r = dict(d1rows[fn])
            r.update(lat_sc=q["prior_lat"], lon_sc=q["prior_lon"])
            yield r, d1_img / fn
            continue
        c, a = q["camera"], q["attitude_deg"]
        k = list(c.get("dist") or []) + [0.0] * 5       # OpenCV order k1, k2, p1, p2, k3
        la, lo = gt[q["name"]]
        yield dict(filename=fn, lat_sc=q["prior_lat"], lon_sc=q["prior_lon"], lat_gtruth=la, lon_gtruth=lo, alt=q["height_takeoff_m"],
                   alt_takeoff_pt_dem=0, yaw=a["yaw"], pitch=a["pitch"], roll=a["roll"], cam_fx=c["f_px"], cam_fy=c.get("f_py", c["f_px"]),
                   cam_cx=c["cx"], cam_cy=c["cy"], cam_k1=k[0], cam_k2=k[1], cam_k3=k[4], cam_p1=k[2], cam_p2=k[3]), img


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--d1", required=True, help="folder with the laptop d1 metadata.csv + images/")
ap.add_argument("--weights", required=True); ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
a = ap.parse_args()
out, d1_img = Path(a.out), Path(a.d1) / "images"
d1rows = {r["filename"]: r for r in csv.DictReader(open(Path(a.d1) / "metadata.csv"))}
span = {}
for s, (folder, m, group) in SETS.items():
    sd = out / "sets" / s
    (sd / "images").mkdir(parents=True, exist_ok=True)
    rows = list(rows_of(Path(folder), d1rows if m == "d1" else None))
    assert len({r["filename"] for r, _ in rows}) == len(rows), f"{s}: duplicate file names"
    with open(sd / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore"); w.writeheader()
        for r, img in rows:
            assert img.exists(), f"{s}: missing image {img}"
            ln = sd / "images" / r["filename"]
            if not ln.is_symlink():
                ln.symlink_to(img)
            w.writerow(r)
    json.dump(dict(map=m, group=group, frames=len(rows), source=folder), open(sd / "set.json", "w"), indent=1)
    alts = [float(r["alt"]) for r, _ in rows]; fxs = [(float(r["cam_fx"]) + float(r["cam_fy"])) / 2 for r, _ in rows]
    p = span.get(m, (1e9, 0, 1e9, 0))
    span[m] = (min(p[0], *alts), max(p[1], *alts), min(p[2], *fxs), max(p[3], *fxs))
    print(f"{s}: {len(rows)} frames, map {m}, alt {min(alts):.0f}-{max(alts):.0f} m, f {min(fxs):.1f}-{max(fxs):.1f} px, {group}")
W = a.weights
for m, (ref, name) in MAPS.items():
    a0, a1, f0, f1 = span[m]
    tif = f"{ref}/reference_map/{name}/ref.tif"
    assert os.path.exists(tif), tif
    cfg = {"preprocess": str(out / "maps" / m / "pre"), "map": tif, "maplora": f"{a.repo}/token-search-final/ckpt.pt", "heads_dir": f"{W}/stock_heads",
           "boq_ckpt": f"{W}/boq_main.pt", "mega_ckpt": f"{W}/megaloc_main.pt", "s250": f"{W}/minima_loftr_ft_s250.ckpt", "minima_repo": f"{W}/MINIMA",
           "fine_over": {"fine_map_optional": True, "map_name": name},
           "preprocess_cfg": {"alt_range": [a0 * 0.9, a1 * 1.1], "fx_range": [f0, f1], "map_name": name, "fine_ref": ref, "workers": 20}}
    (out / "maps" / m).mkdir(parents=True, exist_ok=True)
    json.dump(cfg, open(out / "maps" / m / "config.json", "w"), indent=1)
print(f"{len(SETS)} sets, {len(MAPS)} maps -> {out}")
