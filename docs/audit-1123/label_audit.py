"""Label audit of hif_fine_v1: how far is each flight line's truth (lat_gtruth, lon_gtruth, from HyTES georeferencing) from where its satellite map says the frame is?

Per sampled frame, with the run-time geometry of the fine stage (repo_v4 fine_bs): undistort -> rectify north-up with yaw / pitch / roll at the matching gsd -> match with STOCK
MINIMA-LoFTR against a north-up grey crop of the frame's own map, centred on the optical-axis ground point the truth predicts -> camera position through the homography
(position_ray) -> offset = that position minus the truth (east, north, metres), plus the homography's local scale and rotation.
Per line (as scripts/pan_ft/calib_pairs.py): frames with >= MIN_INL inliers and a sane homography are kept; median offset, MAD of the offset, median rotation and scale;
status ok when >= 8 kept, |rot| <= 0.5 deg, |scale - 1| <= 0.03 and MAD <= 0.7 sigma(median height); inconsistent when >= 8 kept and a limit fails; else unverified.

  label_audit.py frames SHARD K OUT.jsonl     one shard of the sampled frames (needs a GPU)
  label_audit.py summary OUT_DIR              per-line table (audit_lines.csv) and manifest_audited.csv
Reads only; writes only under hif_fine_v1/audit."""
import json, math, os, sys
os.environ.setdefault("GTIFF_MAX_CUMULATED_MEM_USAGE", "4000000000")
import numpy as np, pandas as pd

R = "/scratch/yashm.iitp/"; D = R + "ideaforge_hytes_finetune/"; O = R + "hif_fine_v1/"; REPO = R + "full_v/repo_v4"
PER_LINE, MIN_INL, SEED = 80, 50, 0


def sample():
    d = pd.read_csv(O + "manifest.csv", low_memory=False)
    out = []
    for _, g in d.groupby("line_id"):
        g = g[~g.low_contrast] if (~g.low_contrast).sum() >= 20 else g
        out.append(g.sample(min(len(g), PER_LINE), random_state=SEED))
    return pd.concat(out).sort_values("frame").reset_index(drop=True)


def frames(shard, K, out):
    import cv2, rasterio, torch
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    for p in (REPO, REPO + "/fine_bs", REPO + "/fine_bs/scripts"):
        sys.path.insert(0, p)
    from nadirx import frame as FR
    from nadir import ir_engine as IE, oblique as OB, uav_position as UP
    from nadir.geo import offset_latlon, homography_ok
    import match_minima as mm
    os.environ.pop("NADIR_MINIMA_CKPT", None)
    cwd = os.getcwd()
    match = mm.load_matcher(os.environ["MINIMA_REPO"], "loftr", 0.2)
    os.chdir(cwd)
    if torch.cuda.is_available():
        mm.autocast_fp16(match)
    conv = OB.Convention(0.0, "abs_pitch", "ps")
    s = sample(); s = s.iloc[shard::K]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["frame"] for l in open(out)}
    scratch = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"hif_audit_{os.getpid()}")
    maps = {}
    fo = open(out, "a")
    for i, r in enumerate(s.itertuples()):
        if r.frame in done:
            continue
        rec_out = dict(frame=r.frame, line_id=r.line_id, site=r.site, agl_m=float(r.agl_m), sat_source=r.sat_source)
        try:
            m = FR.parse({k: getattr(r, k) for k in ("filename", "lat_sc", "lon_sc", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy",
                                                     "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2", "lat_gtruth", "lon_gtruth")})
            m["alt"] = float(r.agl_m)                                 # the true height above ground: this audit is about registration, not the height reference
            rec = FR.fine_record(m, D + r.frame, scratch)
            cam = rec["camera"]
            g = float(np.clip(rec["height_agl_m"] / cam["f_px"] / 1.5, 0.5, 8.0))
            fov = 2 * np.degrees(np.arctan(cam["width"] / 2 / cam["f_px"]))
            shape = UP.Preprocess((cam["width"], cam["height"]), rec["height_agl_m"], (rec["attitude_deg"]["yaw"] + 180.0) % 360.0, g, fov).shape
            native = IE.read_native(rec["image"], "percentile")
            rq = OB.Rectified(native, rec, conv, g, shape)
            q = rq.image
            n, e = OB.optical_ne(rec, conv)
            clat, clon = offset_latlon(m["lat_gtruth"], m["lon_gtruth"], e, n)
            side_m = max(q.shape) * g + 2 * max(150.0, 24 * g)
            px = int(round(side_m / g)); side_m = px * g
            if r.sat_map not in maps:
                maps[r.sat_map] = rasterio.open(D + r.sat_map)
            ds = maps[r.sat_map]
            crs = f"+proj=tmerc +lat_0={clat} +lon_0={clon} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
            dst = np.zeros((3, px, px), np.float32)
            reproject(rasterio.band(ds, [1, 2, 3]), dst, dst_transform=from_origin(-side_m / 2, side_m / 2, g, g), dst_crs=crs,
                      resampling=Resampling.average if g > 1.5 * ds.res[0] else Resampling.bilinear, dst_nodata=0)
            gray = dst.mean(0); v = gray[gray > 0]
            if v.size < 0.75 * gray.size:
                raise ValueError("map crop under 75 % valid")
            lo, hi = np.percentile(v, (1, 99))
            gray = np.where(gray > 0, np.clip((gray - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255), 0).astype(np.uint8)
            la0, lo0 = offset_latlon(clat, clon, -side_m / 2, -side_m / 2); la1, lo1 = offset_latlon(clat, clon, side_m / 2, side_m / 2)
            tile = dict(lat_min=float(la0), lat_max=float(la1), lon_min=float(lo0), lon_max=float(lo1))
            res, nwin = mm.match_candidate(match, "loftr", q, gray, 0, "grid")
            rec_out.update(inliers=int(res["inliers"]), gsd=g, map_res=float(ds.res[0]), nwin=nwin, valid=float(rq.valid_fraction))
            if res["H"] is not None and homography_ok(res["H"], q.shape[1], q.shape[0], gray.shape[1], gray.shape[0]):
                pos = OB.position_ray(res["H"], rq, tile, gray.shape, 1.0)
                mlat = 111320.0
                sc, rot = IE.homography_similarity(res["H"], q.shape[1], q.shape[0])
                rec_out.update(east_m=float((pos["lon"] - m["lon_gtruth"]) * mlat * math.cos(math.radians(m["lat_gtruth"]))), north_m=float((pos["lat"] - m["lat_gtruth"]) * mlat),
                               scale=float(sc), rot=float(rot))
        except Exception as exc:  # noqa: BLE001
            rec_out["error"] = f"{type(exc).__name__}: {exc}"[:200]
        fo.write(json.dumps(rec_out) + "\n"); fo.flush()
        if i % 50 == 0:
            print(shard, i, len(s), rec_out.get("inliers"), rec_out.get("error"), flush=True)
    print("shard done", shard, flush=True)


def summary(od):
    import glob
    x = pd.DataFrame([json.loads(l) for f in glob.glob(od + "/frames.*.jsonl") for l in open(f)])
    for c in ("inliers", "east_m", "north_m", "scale", "rot", "error"):
        if c not in x:
            x[c] = np.nan
    x["kept"] = (x.inliers >= MIN_INL) & x.east_m.notna()
    rows = []
    for line, g in x.groupby("line_id"):
        k = g[g.kept]; h = float(g.agl_m.median()); sig = math.hypot(8.0, 3.0 * max(h, 100.0) / 200.27)
        row = dict(line_id=line, site=g.site.iloc[0], sat_source=g.sat_source.iloc[0], alt_p50=round(h, 1), sigma_m=round(sig, 2), n_checked=len(g), n_kept=len(k),
                   n_error=int(g.error.notna().sum()), inliers_p50=float(g.inliers.median()) if g.inliers.notna().any() else np.nan)
        if len(k) >= 8:
            e, n = k.east_m.median(), k.north_m.median()
            mad = float(np.median(np.hypot(k.east_m - e, k.north_m - n)))
            rot, sc = float(k.rot.median()), float(k.scale.median())
            ok = abs(rot) <= 0.5 and abs(sc - 1) <= 0.03 and mad <= 0.7 * sig
            row.update(off_east_m=round(float(e), 2), off_north_m=round(float(n), 2), off_m=round(float(math.hypot(e, n)), 2), mad_m=round(mad, 2), mad_sigma=round(mad / sig, 3),
                       rot_deg=round(rot, 3), scale=round(sc, 4), status="ok" if ok else "inconsistent")
        else:
            row["status"] = "unverified"
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(["status", "off_m"]); t.to_csv(od + "/audit_lines.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(t.to_string(index=False)); print(t.status.value_counts().to_dict(), "frames", len(x), "errors", int(x.error.notna().sum()))
    d = pd.read_csv(O + "manifest.csv", low_memory=False)
    a = t.set_index("line_id")
    for c in ("status", "off_east_m", "off_north_m", "mad_m", "rot_deg", "scale"):
        d["audit_" + c] = d.line_id.map(a[c]) if c in a else np.nan
    ok = d.audit_status.eq("ok")
    mlat = 111320.0
    d["lat_fixed"] = np.where(ok, d.lat_gtruth + d.audit_off_north_m / mlat, np.nan)       # truth moved onto the map: where the map says the camera was
    d["lon_fixed"] = np.where(ok, d.lon_gtruth + d.audit_off_east_m / (mlat * np.cos(np.radians(d.lat_gtruth))), np.nan)
    d["fine_pos_ok_audited"] = d.ref_ok & ~d.low_contrast & ok
    d.to_csv(od + "/manifest_audited.csv", index=False)
    print("fine_pos_ok_audited by split", d[d.fine_pos_ok_audited].split.value_counts().to_dict())


if __name__ == "__main__":
    if sys.argv[1] == "frames":
        frames(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        summary(sys.argv[2])
