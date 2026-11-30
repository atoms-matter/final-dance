"""Round 4: impostors the matcher itself finds hardest. Random impostor windows of the TRAIN sites are matched with a checkpoint; the ones with the most RANSAC inliers are kept
as (frame, seed, kind) and replayed in training (hiflib.HifPairs, env HIF_HARDNEG), since make_pair is deterministic in its seed.
  hif_mine.py CKPT N KEEP_FRAC -> FT/hardneg.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_exp3 as E3


def _one(a):
    i, seed, kind = a
    try:
        p = HL.make_pair(ROWS[i], seed, kind, ROWS, perturb=True, jitter=True)
        return (i, seed, p["meta"]["kind"], p["img0"], p["img1"])
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    from multiprocessing import Pool
    ckpt, n, keep = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    ROWS = HL.load_labels(("train",)); hn = HL.HifPairs(ROWS, 1); rng = np.random.default_rng(4040)
    jobs = [(int(rng.choice(len(ROWS), p=hn.p)), int(rng.integers(1 << 30)), "negA" if k % 2 == 0 else "negB") for k in range(n)]
    out = []
    with Pool(int(os.environ.get("HIF_PROCS", 40))) as pool:   # forked before CUDA is initialised
        model, torch = E3.load(ckpt)
        for k, r in enumerate(pool.imap(_one, jobs, chunksize=4)):
            if r is None:
                continue
            i, seed, kind, im0, im1 = r
            mk0, mk1, mc, conf = E3.forward(model, torch, im0, im1)
            nin, _, _ = E3.fit(mk0, mk1, dict(neg=True))
            out.append(dict(name=ROWS[i]["filename"], seed=seed, kind=kind, n=nin, h=float(ROWS[i]["agl_m"]), site=ROWS[i]["site"]))
            if k % 500 == 0:
                print("mined", k, flush=True)
    nn = np.array([o["n"] for o in out]); thr = float(np.quantile(nn, 1 - keep)); hard = [o for o in out if o["n"] >= thr]
    print("impostors", len(out), "inliers median %.0f p90 %.0f p99 %.0f max %d; kept %d with inliers >= %.0f" % (np.median(nn), *np.percentile(nn, [90, 99]), nn.max(), len(hard), thr))
    for kd in ("negA", "negB"):
        s = nn[[o["kind"] == kd for o in out]]; print("  %s: n %d median %.0f p99 %.0f; share of kept %.2f" % (kd, len(s), np.median(s), np.percentile(s, 99), np.mean([o["kind"] == kd for o in hard])))
    hh = np.array([o["h"] for o in hard]); print("  kept by height: <500 %.2f, 500-1000 %.2f, >=1000 %.2f" % ((hh < 500).mean(), ((hh >= 500) & (hh < 1000)).mean(), (hh >= 1000).mean()))
    json.dump(hard, open(HL.FT + "hardneg.json", "w"))
