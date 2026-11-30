"""Stage 0.3a: how far is each frame's TRUTH from the satellite map? (model-free, CPU only)
The frames are rendered from HyTES's own per-pixel geolocation, so pose and truth are exact relative to HyTES; what separates "put the truth on the map" from a perfect
training pair is HyTES's georeference vs the map's. Measured per frame: the frame is rendered north-up from its truth pose at the matching gsd (as the fine stage does), a map
window is cut around where the truth puts it (search radius RAD_M), and the shift that best aligns the two is found by CFOG (channel features of oriented gradients:
polarity-free, no learned model) with a sub-pixel peak. Output per frame: shift east / north in metres (map position minus truth position), peak value, second peak, z.
  hif_offset.py OUT.jsonl [N_PER_SOURCE] [SOURCE ...]     (manifest of ideaforge_hytes_finetune, 128,457 frames, 204 flight segments)"""
import json, os, re, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from hif_classic import cfog, peak

RAD_M = float(os.environ.get("OFF_RAD_M", 150.0))
MAN = HL.D + "manifest.csv"


def stretch(pan, valid):
    v = pan[valid]
    if v.size < 100:
        return None
    lo, hi = np.percentile(v, (0.5, 99.5))
    return np.where(valid, np.clip((pan - lo) / max(hi - lo, 1e-6) * 254 + 1, 1, 255), 0).astype(np.uint8)


def one(r):
    try:
        M = HL.maps(); native, cam = HL.load_native(r)
        yaw, pitch, roll, h = float(r["yaw"]), float(r["pitch"]), float(r["roll"]), float(r["agl_m"])
        g = HL.matching_gsd(h, cam["f_px"]); rq = HL.rectify(native, cam, yaw, pitch, roll, h, g)
        q = rq.image; val = np.asarray(rq.valid, bool); qh, qw = q.shape
        if val.mean() < 0.3:
            return dict(name=r["filename"], source=r["source"], skip="query valid < 0.3")
        val = cv2.erode(val.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        c_orig = rq.to_original(np.array([[qw / 2.0, qh / 2.0]]))
        ep, npo = HL.apply_h(HL.ho_pose(cam, yaw, pitch, roll, h), c_orig)[0]          # where the truth pose puts the rendering's centre (m from the camera foot)
        rad = int(np.ceil(RAD_M / g))
        pan, mv = M.window(r["sat_map"], float(r["lat_gtruth"]), float(r["lon_gtruth"]), ep, npo, g, w=qw + 2 * rad, h=qh + 2 * rad, raw=True)
        win = stretch(pan, mv)
        if win is None or mv.mean() < 0.8:
            return dict(name=r["filename"], source=r["source"], skip="map valid < 0.8")
        Fq, Fw = cfog(q), cfog(win); res = 0
        for k in range(Fq.shape[2]):
            res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=val.astype(np.float32))
        u, v, top, second, z = peak(res / Fq.shape[2], False)
        du, dv = u - rad, v - rad                                                         # px: query content found at +du (east), +dv (south) of the truth placement
        # Is a pure shift enough? Register the four quarters of the query separately (search +-S px around the global shift) and fit rotation + scale to their shifts.
        S_ = 4; P, Q = [], []
        for y0, y1 in ((0, qh // 2), (qh // 2, qh)):
            for x0, x1 in ((0, qw // 2), (qw // 2, qw)):
                mk = val[y0:y1, x0:x1]
                if mk.mean() < 0.5:
                    continue
                ax, ay = int(round(rad + du)) + x0 - S_, int(round(rad + dv)) + y0 - S_
                if ax < 0 or ay < 0 or ax + (x1 - x0) + 2 * S_ > Fw.shape[1] or ay + (y1 - y0) + 2 * S_ > Fw.shape[0]:
                    continue
                rq_ = 0
                for k in range(Fq.shape[2]):
                    rq_ = rq_ + cv2.matchTemplate(np.ascontiguousarray(Fw[ay:ay + (y1 - y0) + 2 * S_, ax:ax + (x1 - x0) + 2 * S_, k]), np.ascontiguousarray(Fq[y0:y1, x0:x1, k]),
                                                  cv2.TM_CCOEFF_NORMED, mask=mk.astype(np.float32))
                uu, vv, *_ = peak(rq_ / Fq.shape[2], False)
                c = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0]); P.append(c); Q.append(c + [ax + uu - x0 - rad, ay + vv - y0 - rad])
        quad = {}
        if len(P) >= 3:
            P, Q = np.array(P), np.array(Q); pc, qc_ = P - P.mean(0), Q - Q.mean(0)
            a = (pc * qc_).sum() / (pc ** 2).sum(); b = (pc[:, 0] * qc_[:, 1] - pc[:, 1] * qc_[:, 0]).sum() / (pc ** 2).sum()
            fit = qc_ - np.c_[a * pc[:, 0] - b * pc[:, 1], b * pc[:, 0] + a * pc[:, 1]]
            quad = dict(n_quad=len(P), rot_deg=float(np.degrees(np.arctan2(b, a))), scale=float(np.hypot(a, b)), quad_resid_px=float(np.sqrt((fit ** 2).sum(1)).max()),
                        quad_spread_px=float(np.sqrt((((Q - P) - (Q - P).mean(0)) ** 2).sum(1)).max()))
        return dict(name=r["filename"], source=r["source"], site=r["site"], idx=r["_idx"], h=h, g=g, sat=r["sat_source"], origin=r["origin"],
                    de_m=float(du * g), dn_m=float(-dv * g), du=float(du), dv=float(dv), top=float(top), second=float(second), z=float(z),
                    edge=bool(min(u, v, res.shape[1] - 1 - u, res.shape[0] - 1 - v) < 2), qvalid=float(val.mean()), **quad)
    except Exception as e:  # noqa: BLE001
        return dict(name=r.get("filename"), source=r.get("source"), skip="error: %s" % str(e)[:120])


if __name__ == "__main__":
    import pandas as pd
    from multiprocessing import Pool
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24
    only = set(sys.argv[3:])
    m = pd.read_csv(MAN, low_memory=False)
    m["_idx"] = m.filename.str.extract(r"_(\d+)\.png$", expand=False).astype(float).fillna(-1).astype(int)
    jobs = []
    for s, d in m.groupby("source"):
        if only and s not in only:
            continue
        d = d.sort_values("_idx")
        pick = np.unique(np.linspace(0, len(d) - 1, min(n, len(d))).round().astype(int))     # evenly along the line: drift along the line becomes visible
        jobs += d.iloc[pick].to_dict("records")
    print("frames to measure", len(jobs), "sources", len({j["source"] for j in jobs}), flush=True)
    with Pool(int(os.environ.get("OFF_PROCS", 40))) as pool, open(out, "w") as f:
        for i, rec in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            f.write(json.dumps(rec) + "\n")
            if (i + 1) % 500 == 0:
                print(i + 1, "done", flush=True)
    print("done", flush=True)
