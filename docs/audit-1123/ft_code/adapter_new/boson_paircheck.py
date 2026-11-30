"""boson_paircheck.py N: stage0_pairs.py's end-to-end check on N rendered boson TRAINING pairs (hiflib.make_pair, boson rows, run-time metadata errors on half, training jitter).
Gate 1d: median remaining shift <= 1 px and <= 2 % of pairs > 8 px (clear CFOG peaks)."""
import os, sys, numpy as np
sys.path.insert(0, "/scratch/yashm.iitp/hif_fine_v1/ft_code")
import hiflib as HL, stage0_pairs as SP
if __name__ == "__main__":
    from multiprocessing import Pool
    import pandas as pd
    rows = HL.load_boson(); rng = np.random.default_rng(5); n = int(sys.argv[1])
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    jobs = [(rows[i], int(rng.integers(1 << 30)), bool(k % 2)) for k, i in enumerate(pick)]
    with Pool(int(os.environ.get("PROCS", 46))) as p:
        out = p.map(SP._check, jobs, chunksize=4)
    D = pd.DataFrame([o for o in out if "skip" not in o]); print("pairs", len(D), "skipped", sum("skip" in o for o in out), {o["skip"] for o in out if "skip" in o})
    D.to_csv("/scratch/yashm.iitp/hif_fine_v1/adapter_new_1122/boson_pair_check.csv", index=False)
    q = D[D.ratio >= 1.2]
    print("clear pairs %d | remaining shift median %.2f px p90 %.2f | > 8 px %.3f | <= 2 px %.3f" % (len(q), q.res_px.median(), q.res_px.quantile(.9), (q.res_px > 8).mean(), (q.res_px <= 2).mean()))
    for k, d in q.groupby("perturbed"):
        print("  perturbed %-5s n %4d median %.2f >8px %.3f" % (k, len(d), d.res_px.median(), (d.res_px > 8).mean()))
    print("GATE_PAIRS", "PASS" if q.res_px.median() <= 1.0 and (q.res_px > 8).mean() <= 0.02 else "FAIL")
