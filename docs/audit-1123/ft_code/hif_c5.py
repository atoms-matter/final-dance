"""Round 5 helpers.
  hif_c5.py labels SRC_FT DST_FT  : 'classic' labels. Hard-label frames whose CFOG shift (hif_classic.py, classic_hard_train_val.jsonl in SRC_FT) passes the confidence gate
                                    (peak / second peak >= 1.2) and the same gate as RoMa labels (within max(2.5 x line MAD, 1.5 px) of the flight line's audited position)
                                    become kind 'classic': the label's Ho moved by the shift (translation only). DST_FT gets the new labels.csv + links to the val pairs.
  hif_c5.py audit FT              : the val / test labels (good, roma) checked by CFOG: how many disagree by > 4 px, overall and among the val / test pair positives.
  hif_c5.py test NAME=CKPT ...    : the fixed blind test pairs (FT/val_test.pkl), summarised as the validation is."""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL

GATE_RATIO = float(os.environ.get("CL_GATE", 1.2))


def read(f):
    return [json.loads(l) for l in open(f)]


def labels(src, dst):
    import pandas as pd
    os.makedirs(dst, exist_ok=True)
    for f in ("pan_limits.json", "val_val.pkl", "val_test.pkl", "pairs_train.pkl"):
        if not os.path.exists(dst + f):
            os.symlink(src + f, dst + f)
    d = pd.read_csv(src + "labels.csv", low_memory=False)
    C = {x["name"]: x for x in read(src + "classic_hard_train_val.jsonl")}
    n_ok = n_conf = 0
    for i in np.flatnonzero((d.kind == "hard").values):
        x = C.get(d.at[i, "filename"])
        if x is None:
            continue
        c = x["cfog"]
        if c[2] / max(c[3], 1e-6) < GATE_RATIO:
            continue
        n_conf += 1
        g = x["g"]; dx, dy = c[0] - x["lab"][0], c[1] - x["lab"][1]       # px of the rendering, from the hard label to the CFOG position
        if np.hypot(dx, dy) * g > max(2.5 * float(d.at[i, "audit_mad_m"]), 1.5 * float(d.at[i, "gsd"])):
            continue
        Ho = np.array([d.at[i, "ho%d" % k] for k in range(9)], float).reshape(3, 3)
        Ho = np.array([[1, 0, dx * g], [0, 1, -dy * g], [0, 0, 1]], float) @ Ho
        for k in range(9):
            d.at[i, "ho%d" % k] = Ho.flat[k] / Ho[2, 2]
        d.at[i, "kind"] = "classic"; n_ok += 1
    d.to_csv(dst + "labels.csv", index=False)
    print("hard frames with a CFOG result %d, confident (ratio >= %.2f) %d, within the line gate -> classic %d" % (sum((d.kind.isin(["hard", "classic"])) & d.filename.isin(C)), GATE_RATIO, n_conf, n_ok))
    pd.set_option("display.width", 200); print(pd.crosstab([d.split, d.kind], d.hband))


def audit(ft):
    import pandas as pd
    X = read(ft + "classic_good_roma_val_test.jsonl")
    sp = pd.read_csv(ft + "labels.csv", usecols=["filename", "split", "site"], low_memory=False).set_index("filename").split.to_dict()
    mv = [s for s in os.environ.get("HIF_VAL_SITES", "").split(",") if s]
    for x in X:
        x["split"] = "val" if x["site"] in mv else sp.get(x["name"], "?"); x["d"] = float(np.hypot(x["cfog"][0] - x["lab"][0], x["cfog"][1] - x["lab"][1]))
        x["conf"] = x["cfog"][2] / max(x["cfog"][3], 1e-6) >= GATE_RATIO
    print("CFOG check of the held-out labels (d = CFOG vs label at the rendering centre, px; 'confident' = peak ratio >= %.2f)" % GATE_RATIO)
    for s in ("val", "test"):
        for k in ("good", "roma"):
            S = [x for x in X if x["split"] == s and x["kind"] == k]
            if S:
                d = np.array([x["d"] for x in S]); c = np.array([x["conf"] for x in S])
                print("  %-4s %-5s n %4d | > 4 px %3d (%.3f), of them CFOG confident %3d | > 8 px %3d" % (s, k, len(S), (d > 4).sum(), (d > 4).mean(), ((d > 4) & c).sum(), (d > 8).sum()))
    by = {x["name"]: x for x in X}
    for split in ("val", "test"):
        P = [p for p in pickle.load(open(ft + "val_%s.pkl" % split, "rb")) if not p["neg"]]
        S = [by[p["meta"]["name"]] for p in P if p["meta"]["name"] in by]
        d = np.array([x["d"] for x in S]); c = np.array([x["conf"] for x in S])
        print("  %s pair positives: %d, checked %d, > 4 px %d (confident %d), > 8 px %d" % (split, len(P), len(S), (d > 4).sum(), ((d > 4) & c).sum(), (d > 8).sum()))
        bad = sorted([x for x in S if x["d"] > 4], key=lambda x: -x["d"])[:12]
        for x in bad:
            print("     %5.1f px  %-5s %-22s h %4.0f  peak ratio %.2f  %s" % (x["d"], x["kind"], x["site"], x["h"], x["cfog"][2] / max(x["cfog"][3], 1e-6), x["name"][:60]))


def test(specs):
    import hif_exp3 as E3
    P = pickle.load(open(HL.FT + "val_test.pkl", "rb")); out = {}
    print("blind test pairs", len(P), "positives", sum(not p["neg"] for p in P))
    print("%-14s | %3s %6s %4s | %7s %6s %5s | %6s %6s %6s %6s" % ("ckpt", "T", "impp99", "max", "correct", "passT", "inl", "<1000", ">=1000", "good", "roma"))
    for spec in specs:
        import hif_geo as G
        name, ckpt = spec.split("=", 1); model, torch = E3.load(ckpt); res = {"homog": [], "sim+gate": []}
        for p in P:
            mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"]); h = float(p["meta"]["h_t"]); F = G.fits(mk0, mk1, p)
            for v in res:
                n, err = F[v]
                res[v].append(dict(neg=bool(p["neg"]), n=n, err=err, sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), h=h, kind=p["meta"]["kind"], lab=p["meta"].get("lab")))
        for v in res:
            s = HL.summarise(res[v]); out[name + " " + v] = s; c = lambda k: (s.get(k) or {}).get("correct", float("nan"))
            print("%-14s | %3d %6.0f %4d | %7.3f %6.3f %5.0f | %6.3f %6.3f %6.3f %6.3f" % (name + (" sim" if v != "homog" else ""), s["T"], s["imp_p99"], s["imp_max"], s["pos"]["correct"], s["pos"]["passT"], s["pos"]["median_inl"],
                                                                                       c("pos_lt1000"), c("pos_ge1000"), c("pos_good"), c("pos_roma")), flush=True)
        del model
    json.dump(out, open(HL.FT + "test_result.json", "w"), indent=1)


if __name__ == "__main__":
    {"labels": lambda: labels(*sys.argv[2:4]), "audit": lambda: audit(sys.argv[2]), "test": lambda: test(sys.argv[2:])}[sys.argv[1]]()
