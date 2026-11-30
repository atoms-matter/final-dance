"""Stage A of the fine-matcher training set: a label for EVERY usable frame of hif_fine_v1 (ref_ok, not low contrast, flight line audited ok).
  hif_refine.py frames SHARD K OUT.jsonl   match each frame with stock MINIMA-LoFTR against its own map (as label_audit.py) and keep the homography (needs a GPU)
  hif_refine.py labels                     -> FT/labels.csv (kind good / hard + Ho), FT/pan_limits.json
A frame is GOOD when its match has >= 80 inliers and agrees with its flight line's audited registration: position within max(2.5 x the line's MAD, 1.5 px) of the line's median offset,
scale within 0.03 and rotation within 1 deg of the line's. Its Ho is the matched one. Every other frame is HARD: Ho from the pose, moved by the line's median offset."""
import json, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL

LIMIT = int(os.environ.get("HIF_LIMIT", "0"))


def eligible():
    d = pd.read_csv(HL.O + "audit/manifest_audited.csv", low_memory=False)
    d = d[d.fine_pos_ok_audited].sort_values("frame").reset_index(drop=True)
    if LIMIT:
        d = pd.concat([g.sample(min(len(g), max(2, LIMIT // 12)), random_state=0) for _, g in d.groupby("split")]).sort_values("frame").reset_index(drop=True)
    return d


def frames(shard, K, out):
    import cv2, torch
    from nadir import ir_engine as IE
    from nadir.geo import homography_ok
    import match_minima as mm
    os.environ.pop("NADIR_MINIMA_CKPT", None)
    cwd = os.getcwd(); match = mm.load_matcher(os.environ["MINIMA_REPO"], "loftr", 0.2); os.chdir(cwd)
    if torch.cuda.is_available():
        mm.autocast_fp16(match)
    s = eligible().iloc[shard::K]
    done = {json.loads(l)["frame"] for l in open(out)} if os.path.exists(out) else set()
    M = HL.Maps(limits=False); fo = open(out, "a")
    for i, r in enumerate(s.to_dict("records")):
        if r["frame"] in done:
            continue
        o = dict(frame=r["frame"])
        try:
            native, cam = HL.load_native(r)
            h = float(r["agl_m"]); g = HL.matching_gsd(h, cam["f_px"])
            rq = HL.rectify(native, cam, r["yaw"], r["pitch"], r["roll"], h, g)
            q = rq.image; n, e = rq.axis_ne
            side = max(q.shape) * g + 2 * max(150.0, 24 * g); px = int(round(side / g))
            pan, valid = M.window(r["sat_map"], float(r["lat_gtruth"]), float(r["lon_gtruth"]), e, n, g, px, px, raw=True)
            o["ho_pose"] = HL.ho_pose(cam, r["yaw"], r["pitch"], r["roll"], h).ravel().tolist(); o["gsd"] = g
            if valid.mean() < 0.75:
                raise ValueError("map crop under 75 % valid")
            lo, hi = np.percentile(pan[valid], (1, 99))
            gray = np.where(valid, np.clip((pan - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255), 0).astype(np.uint8)
            res, _ = mm.match_candidate(match, "loftr", q, gray, 0, "grid")
            o["inliers"] = int(res["inliers"])
            if res["H"] is not None and homography_ok(res["H"], q.shape[1], q.shape[0], px, px):
                Ho = HL.ho_match(rq, res["H"], px, g)
                c = HL.apply_h(Ho, [[cam["cx"], cam["cy"]]])[0]; c0 = HL.apply_h(np.array(o["ho_pose"]).reshape(3, 3), [[cam["cx"], cam["cy"]]])[0]
                sc, rot = IE.homography_similarity(res["H"], q.shape[1], q.shape[0])
                o.update(ho_match=Ho.ravel().tolist(), east_m=float(c[0] - c0[0]), north_m=float(c[1] - c0[1]), scale=float(sc), rot=float(rot))
        except Exception as exc:  # noqa: BLE001
            o["error"] = f"{type(exc).__name__}: {exc}"[:200]
        fo.write(json.dumps(o) + "\n"); fo.flush()
        if i % 200 == 0:
            print(shard, i, len(s), o.get("inliers"), o.get("error"), flush=True)
    print("shard done", shard, flush=True)


def labels():
    import glob
    from multiprocessing import Pool
    d = eligible()
    x = pd.DataFrame([json.loads(l) for f in glob.glob(HL.FT + "refine/frames.*.jsonl") for l in open(f)]).drop_duplicates("frame")
    for c in ("inliers", "east_m", "north_m", "scale", "rot", "ho_match", "ho_pose", "error"):
        if c not in x:
            x[c] = np.nan
    d = d.merge(x, on="frame", how="inner")
    d = d[d.ho_pose.notna()].reset_index(drop=True)
    mad = np.maximum(2.5 * d.audit_mad_m, 1.5 * d.gsd)
    ok = (d.inliers >= 80) & d.east_m.notna() & (np.hypot(d.east_m - d.audit_off_east_m, d.north_m - d.audit_off_north_m) <= mad) \
        & ((d.scale - d.audit_scale).abs() <= 0.03) & ((d.rot - d.audit_rot_deg).abs() <= 1.0)
    d["kind"] = np.where(ok, "good", "hard")
    H = []
    for r in d.itertuples():
        if r.kind == "good":
            H.append(np.array(r.ho_match, float))
        else:
            Hp = np.array(r.ho_pose, float).reshape(3, 3)
            H.append((np.array([[1, 0, r.audit_off_east_m], [0, 1, r.audit_off_north_m], [0, 0, 1.0]]) @ Hp).ravel())
    H = np.array(H)
    for i in range(9):
        d["ho%d" % i] = H[:, i]
    d["hband"] = pd.cut(d.agl_m, [0, 500, 1000, 1500, 2000, 2500, 3001], labels=["300-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"]).astype(str)
    d.drop(columns=["ho_match", "ho_pose"]).to_csv(HL.FT + "labels.csv", index=False)
    pd.set_option("display.width", 200)
    print("frames", len(d), "errors", int(d.error.notna().sum()), "| kind", d.kind.value_counts().to_dict())
    print(pd.crosstab([d.split, d.kind], d.hband)); print(pd.crosstab(d.split, d.sat_source))
    g = d[d.kind == "good"]; print("good: |residual to the line offset| m, median %.2f p90 %.2f; in px of the matching gsd, median %.2f p90 %.2f" % (
        np.median(np.hypot(g.east_m - g.audit_off_east_m, g.north_m - g.audit_off_north_m)), np.percentile(np.hypot(g.east_m - g.audit_off_east_m, g.north_m - g.audit_off_north_m), 90),
        np.median(np.hypot(g.east_m - g.audit_off_east_m, g.north_m - g.audit_off_north_m) / g.gsd), np.percentile(np.hypot(g.east_m - g.audit_off_east_m, g.north_m - g.audit_off_north_m) / g.gsd, 90)))
    with Pool(12) as pool:
        lim = dict(pool.map(HL.pan_limits, sorted(d.sat_map.unique())))
    json.dump(lim, open(HL.FT + "pan_limits.json", "w"), indent=0); print("pan limits for", len(lim), "maps")


if __name__ == "__main__":
    if sys.argv[1] == "frames":
        frames(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "labels":
        labels()
    elif sys.argv[1] == "val":
        for sp in sys.argv[2:]:
            HL.build_val(sp, n_pos=int(os.environ.get("HIF_NPOS", 400)), n_neg=int(os.environ.get("HIF_NNEG", 600)), procs=int(os.environ.get("HIF_PROCS", 32)))
    elif sys.argv[1] == "sheet":   # contact sheet of training pairs: the query canvas warped by its label over the map window (alignment check by eye)
        import cv2
        rows = HL.load_labels(("train",)); ds = HL.HifPairs(rows, 64, seed=5, frac_neg=0.0)
        tiles = []
        for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 8):
            p = ds[i]
            w = cv2.warpPerspective(p["img0"], p["H"], (HL.CW, HL.CH)); m = cv2.warpPerspective(p["valid0"].astype(np.uint8), p["H"], (HL.CW, HL.CH)) > 0
            chk = p["img1"].copy(); yy, xx = np.mgrid[0:HL.CH, 0:HL.CW]; sel = m & (((yy // 60) + (xx // 60)) % 2 == 0); chk[sel] = w[sel]
            row = np.hstack([p["img0"], p["img1"], chk]); cv2.putText(row, "%s %s %.0fm g%.2f %s" % (p["meta"]["site"], p["meta"]["lab"], p["meta"]["h_t"], p["gsd"], p["meta"]["src"]), (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
            tiles.append(row)
        cv2.imwrite(HL.FT + "sheet.jpg", np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80]); print("sheet", len(tiles))
