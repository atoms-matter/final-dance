"""Thermal-UAV model-free labels (Stage 5 data, 16 Nov): register each TRAIN-split frame (ftlow role train / val; the valid and test splits and the
drop_* buffer frames are never touched) to the Changsha map with CFOG (channel features of oriented gradients: polarity-free, no learned model), so
the labels do not depend on which frames a matcher can already align (ftlow's labels came from the stock matcher on every 3rd frame).
Geometry exactly as ftlow/code/label_frames.py: the query rendered at h_t = 110 m, no jitter (lowlib.query_canvas), against the pan map at 0.5 m
around the frame's GPS point. Search: 4-DOF (rotation x scale grid, coarse then fine) x translation (+-RAD px) by masked CFOG correlation.
Output per frame (same affine convention as ftlow: canvas px -> window px, window centred on the frame's GPS point): a0..a5, rot, scale, offset,
CFOG peak, second peak, z.
  tuav_cfog_label.py MODE OUT.csv [SHARD k/n] [PROCS]     MODE = validate (the 505 fused-label frames) | all (every eligible train-split frame)"""
import csv, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, "/scratch/yashm.iitp/thermal_uav/ftlow/code"); sys.path.insert(0, "/scratch/yashm.iitp/nadir-param/code/Nadir-arch-bake/scripts")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
import lowlib as L
from hif_classic import cfog, peak

H_T = 110.0
RAD = int(os.environ.get("RAD_PX", "40"))                          # +-20 m at 0.5 m / px (the good labels' offsets: p99 15 px)
ROT0 = np.arange(-8.0, 4.01, 2.0); SC0 = np.arange(0.97, 1.171, 0.05)    # coarse grid (good labels: rot -7..+3.5 deg, scale 0.98..1.16)
FD = "/scratch/yashm.iitp/thermal_uav/ftlow/"
_M = None


def score(Fw, can, val, rot, sc):
    A = cv2.getRotationMatrix2D((L.CW / 2.0, L.CH / 2.0), float(rot), float(sc))       # canvas px -> warped canvas px
    q = cv2.warpAffine(can, A, (L.CW, L.CH), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(val.astype(np.uint8), A, (L.CW, L.CH), flags=cv2.INTER_NEAREST, borderValue=0)
    m = (cv2.erode(m, np.ones((7, 7), np.uint8)) > 0).astype(np.float32)
    if m.mean() < 0.2:
        return None
    Fq = cfog(q); res = 0
    for k in range(Fq.shape[2]):
        res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=m)
    u, v, top, second, z = peak(res / Fq.shape[2], False)
    return top, second, z, u - RAD, v - RAD, A


def one(r):
    global _M
    try:
        if _M is None:
            _M = L.MapReader()
        s = L.load_src(r)
        can, val, (qh, qw), nat = L.query_canvas(r, s, H_T, None, jitter=False)
        win = _M.window(float(r["x"]), float(r["y"]), w=L.CW + 2 * RAD, h=L.CH + 2 * RAD)
        if (win > 0).mean() < 0.8 or np.asarray(val).mean() < 0.2:
            return dict(name=r["name"], status="skip")
        Fw = cfog(win)
        best = None
        for rot in ROT0:                                                  # coarse
            for sc in SC0:
                o = score(Fw, can, val, rot, sc)
                if o and (best is None or o[0] > best[0][0]):
                    best = (o, rot, sc)
        if best is None:
            return dict(name=r["name"], status="skip")
        (_, rot0, sc0) = best
        for rot in rot0 + np.array([-1.0, 0.0, 1.0]):                    # fine, around the coarse winner
            for sc in sc0 + np.array([-0.025, 0.0, 0.025]):
                o = score(Fw, can, val, rot, sc)
                if o and o[0] > best[0][0]:
                    best = (o, rot, sc)
        (top, second, z, du, dv, A), rot, sc = best
        Aw = A.copy(); Aw[0, 2] += du; Aw[1, 2] += dv                     # canvas px -> window px (window centred on the GPS point, CW x CH)
        c = Aw @ np.array([L.CW / 2.0, L.CH / 2.0, 1.0])
        return dict(name=r["name"], status="ok", rot=round(float(rot), 3), scale=round(float(sc), 4), ox_px=round(float(c[0] - L.CW / 2.0), 2),
                    oy_px=round(float(c[1] - L.CH / 2.0), 2), peak=round(top, 4), second=round(second, 4), z=round(z, 2),
                    **{"a%d" % i: float(x) for i, x in enumerate(Aw.ravel())})
    except Exception as e:  # noqa: BLE001
        return dict(name=r["name"], status="err", err=repr(e)[:160])


def main():
    mode, out = sys.argv[1], sys.argv[2]
    k, n = (int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    rows = [r for r in L.frames_csv() if r.get("split") == "train" and r["role"] in ("train", "val")]
    if mode == "validate":
        fused = {r["name"] for r in csv.DictReader(open(FD + "labels_fused.csv"))}
        rows = [r for r in rows if r["name"] in fused]
    rows = rows[k::n]
    print("frames", len(rows), "mode", mode, "shard", k, n, flush=True)
    keys = ["name", "status", "rot", "scale", "ox_px", "oy_px", "peak", "second", "z"] + ["a%d" % i for i in range(6)] + ["err"]
    t0 = time.time()
    with open(out, "w", newline="") as fh, Pool(procs) as pool:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for i, d in enumerate(pool.imap_unordered(one, rows, chunksize=2)):
            w.writerow(d)
            if i % 50 == 0:
                fh.flush(); print(i, "frames", round(time.time() - t0), "s", flush=True)
    print("CFOG_LABEL_DONE", len(rows), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
