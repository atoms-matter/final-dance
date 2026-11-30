"""Stage 2: CFOG (model-free, polarity-free, translation-only) as a matcher on the stage-0 dev pairs, in the hif_cmp.py output schema so stage2_report.py scores it the same way.
For a pair: the query's valid bounding box (img0) is slid over the whole map window (img1) by masked CFOG correlation; the peak gives the query centre's position in the window.
'n' (what the accept bar thresholds) = round(1000 x peak correlation) for fit "homog" and round(100 x best / second peak) for fit "sim" (two scores, not two fits).
Known limit (stated before running): no rotation / scale search, so run-time yaw / height errors hurt it.
  hif_cfog_pairs.py PAIRS.pkl OUT.json"""
import json, os, pickle, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL
from hif_classic import cfog, peak
C = np.array([[HL.CW / 2, HL.CH / 2]])


def one(p):
    v = np.asarray(p["valid0"], bool); ys, xs = np.nonzero(v)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    q = p["img0"][y0:y1, x0:x1]; m = cv2.erode(v[y0:y1, x0:x1].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
    if q.shape[0] >= HL.CH - 4 or q.shape[1] >= HL.CW - 4:   # query fills the window: keep the central part so there is a search range
        cy, cx = q.shape[0] // 2, q.shape[1] // 2; hh, hw = min(q.shape[0], HL.CH - 64) // 2, min(q.shape[1], HL.CW - 64) // 2
        q, m = q[cy - hh:cy + hh, cx - hw:cx + hw], m[cy - hh:cy + hh, cx - hw:cx + hw]; y0, x0 = y0 + cy - hh, x0 + cx - hw
    Fq, Fw = cfog(q), cfog(p["img1"]); res = 0
    for k in range(Fq.shape[2]):
        res = res + cv2.matchTemplate(np.ascontiguousarray(Fw[..., k]), np.ascontiguousarray(Fq[..., k]), cv2.TM_CCOEFF_NORMED, mask=m)
    u, v_, top, second, z = peak(res / Fq.shape[2], False)
    pred = C[0] + np.array([u - x0, v_ - y0])
    err = float("inf") if p["neg"] or p.get("H") is None else float(np.hypot(*(pred - HL.apply_h(p["H"], C)[0])) * float(p["gsd"]))
    h = float(p["meta"].get("h_t", 110.0))
    return dict(neg=bool(p["neg"]), h=h, nm=0, sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), site=p["meta"].get("site"), name=p["meta"].get("name"),
                lab=p["meta"].get("lab"), kind=p["meta"].get("kind"), band=p["meta"].get("band"), cluster=p["meta"].get("cluster"), status=p["meta"].get("status"),
                perturbed=p["meta"].get("perturbed"), gsd=float(p.get("gsd") or 0), homog=(int(round(1000 * top)), err), sim=(int(round(100 * top / max(second, 1e-6))), err))


if __name__ == "__main__":
    from multiprocessing import Pool
    P = pickle.load(open(sys.argv[1], "rb")); t0 = time.time()
    with Pool(int(os.environ.get("PROCS", 46))) as pool:
        R = pool.map(one, P, chunksize=8)
    json.dump(dict(dev=R, ms_per_pair=1000 * (time.time() - t0) * int(os.environ.get("PROCS", 46)) / len(P)), open(sys.argv[2], "w"))
    print("cfog pairs", len(R), "done", flush=True)
