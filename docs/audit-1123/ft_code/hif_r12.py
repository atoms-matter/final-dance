"""Round 12 (no training), pair level on cmp_pairs (hif_val, bench, near-shift, tuav_val); same record format as hif_r11.py (r12_<NAME>.json, read by r11_report.py with prefix r12_).
  cos<c>  : layer-8 mutual nearest neighbours whose cosine similarity is >= c (an absolute floor; brute force today keeps every MNN), similarity fit 8 px
  ens     : MNN on the MEAN of two checkpoints' cosine-similarity matrices (s250 + a second checkpoint), similarity fit 8 px; + ens with cos floors
  hif_r12.py NAME=CKPT[+CKPT2] ...   (with +CKPT2: ensemble variants too)"""
import json, os, pickle, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_r11 as R11

COS = (0.2, 0.3, 0.4, 0.5, 0.6)


def sim(model, torch, p):
    import hif_layers as LY
    dev = next(model.parameters()).device
    F, (hc, wc) = LY.feats(model, torch, p["img0"], p["img1"])
    f0 = torch.nn.functional.normalize(F["t8"][0].float(), dim=-1); f1 = torch.nn.functional.normalize(F["t8"][1].float(), dim=-1)
    return f0 @ f1.t(), hc, wc


def mnn(S, v0, torch):
    S = S.clone(); S[~v0] = -2.0
    j = S.argmax(1); i = S.argmax(0); ii = torch.arange(S.shape[0], device=S.device); keep = (i[j] == ii) & v0
    return ii[keep].cpu().numpy(), j[keep].cpu().numpy(), S[ii[keep], j[keep]].cpu().numpy()


def run(specs):
    import hif_exp3 as E3
    D = pickle.load(open(HL.FT + "cmp_pairs.pkl", "rb"))
    for spec in specs:
        name, cks = spec.split("=", 1); cks = cks.split("+")
        models = [E3.load(c) for c in cks]; torch = models[0][1]; out = {}; t0 = time.time()
        for k in ("hif_val", "bench", "near", "tuav_val"):
            Rs = []
            for p in D[k]:
                Ss = [sim(m, torch, p) for m, _ in models]; S0, hc, wc = Ss[0]
                v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).to(S0.device)
                h = float(p["meta"].get("h_t", 110.0))
                rec = dict(neg=bool(p["neg"]), h=h, sig=float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)), site=p["meta"].get("site"), lab=p["meta"].get("lab"))
                for tag, S in (("a", S0),) + ((("ens", sum(s[0] for s in Ss) / len(Ss)),) if len(Ss) > 1 else ()):
                    i, j, s = mnn(S, v0, torch)
                    p0 = np.c_[i % wc, i // wc] * 8.0 + 4.0; p1 = np.c_[j % wc, j // wc] * 8.0 + 4.0
                    rec["%s/sim" % tag] = R11.fit(p0, p1, p, 8.0, "sim"); rec["%s/homog" % tag] = R11.fit(p0, p1, p, 8.0, "homog")
                    for c in COS:
                        m = s >= c; rec["%s_cos%.1f/sim" % (tag, c)] = R11.fit(p0[m], p1[m], p, 8.0, "sim")
                Rs.append(rec)
            out[k] = Rs; print(name, k, len(Rs), "done %.0f s" % (time.time() - t0), flush=True)
        json.dump(out, open(HL.FT + "r12_%s.json" % name, "w")); del models


if __name__ == "__main__":
    run(sys.argv[1:])
