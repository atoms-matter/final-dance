"""Round 8: WHY do brute-force mutual nearest neighbours on the layer-8 features beat the shipped matcher, and is the result real? No training.
 A. Confidence of the matches. For every mutual-NN match of a true pair: LoFTR's own dual-softmax confidence, and whether the match agrees with the label (within 8 px = one cell).
    Per confidence bin: matches per pair and the share that is right. (If right matches sit under 0.2, the shipped cut-off throws them away.) Same count for impostor pairs.
 B. Artefact checks. (1) correct by how far the window is shifted from the footprint (a position-encoding shortcut would only help centred windows);
    (2) on impostors, the share of mutual-NN matches that join a cell to the SAME cell (position encoding alone); (3) the same comparison on a second pair set with
    run-time-like metadata errors (pairs_train.pkl; train sites, so in-sample for the fine-tuned checkpoint, out-of-sample for s250 / stock).
 C. Translation voting instead of RANSAC: the images are north-up at a known scale, so every right match has (nearly) the same displacement. Histogram of displacements
    (one cell bins, 3 x 3 peak); score = votes in the peak, position = mean displacement of the peak's matches; also peak / second peak as the accept score.
  hif_why.py NAME=CKPT ..."""
import json, os, pickle, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hiflib as HL, hif_exp3 as E3, hif_layers as LY

BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.01]


def vote(p0, p1, p):
    """-> votes in the best 3 x 3 displacement peak, second peak, err m (inf for impostors)"""
    if len(p0) < 4:
        return 0, 0, float("inf")
    d = np.round((p1 - p0) / 8.0).astype(int); off = 100
    Hh = np.zeros((2 * off + 1, 2 * off + 1), np.float32); np.add.at(Hh, (d[:, 1] + off, d[:, 0] + off), 1.0)
    S = cv2.boxFilter(Hh, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    v, u = np.unravel_index(int(S.argmax()), S.shape); top = float(S[v, u])
    S2 = S.copy(); S2[max(v - 3, 0):v + 4, max(u - 3, 0):u + 4] = 0; second = float(S2.max())
    err = float("inf")
    if not p["neg"]:
        m = (np.abs(d[:, 0] + off - u) <= 1) & (np.abs(d[:, 1] + off - v) <= 1); t = (p1[m] - p0[m]).mean(0)
        c = np.array([HL.CW / 2, HL.CH / 2]); tr = HL.apply_h(p["H"], [c])[0]
        err = float(np.hypot(*(c + t - tr)) * float(p["gsd"]))
    return top, second, err


def summ(rows, key=1):
    neg = np.array([r[0] for r in rows]); n = np.array([r[key] for r in rows], float); e = np.array([r[3] for r in rows]); s = np.array([r[4] for r in rows])
    sn = np.sort(n[neg])[::-1]; T = sn[int(np.floor(0.01 * len(sn)))]
    ok = (n > T) & (e <= 2 * s); ok1 = (n > T) & (e <= s)
    return T, ok, ok1, neg


def run(name, model, torch, P, tag):
    cm = model.coarse_matching; temp = float(getattr(cm, "temperature", 0.1)); dev = next(model.parameters()).device
    A = {k: np.zeros((len(BINS) - 1, 2)) for k in ("pos", "neg")}; npair = dict(pos=0, neg=0)
    R = {k: [] for k in ("full", "mnn_ransac", "mnn_vote")}; shift = []; same = []
    for p in P:
        h = float(p["meta"]["h_t"]); sig = float(np.hypot(8.0, 3.0 * max(h, 100.0) / 200.2749481)); neg = bool(p["neg"])
        mk0, mk1, mc, conf = E3.forward(model, torch, p["img0"], p["img1"]); f = LY.fit2(mk0, mk1, p, 3.0)["sim"]
        R["full"].append((neg, f[0], 0, f[1], sig))
        F, (hc, wc) = LY.feats(model, torch, p["img0"], p["img1"])
        v0 = torch.from_numpy((cv2.resize(p["valid0"].astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0).reshape(-1)).to(dev)
        f0, f1 = F["t8"]; i, j, s = LY.mnn(f0, f1, torch, v0)
        p0 = np.c_[i % wc, i // wc] * 8.0 + 4.0; p1 = np.c_[j % wc, j // wc] * 8.0 + 4.0
        C = f0.shape[-1]; sim = (f0.float() / C ** 0.5) @ (f1.float() / C ** 0.5).t() / temp
        cf = (torch.softmax(sim, 0) * torch.softmax(sim, 1))[torch.from_numpy(i).to(dev), torch.from_numpy(j).to(dev)].cpu().numpy()
        k = "neg" if neg else "pos"; npair[k] += 1; b = np.digitize(cf, BINS) - 1
        if neg:
            np.add.at(A[k][:, 0], b, 1); same.append(float((i == j).mean()) if len(i) else 0.0)
        else:
            good = np.hypot(*(HL.apply_h(p["H"], p0) - p1).T) <= 8.0
            np.add.at(A[k][:, 0], b, 1); np.add.at(A[k][:, 1], b, good)
            c = np.array([HL.CW / 2, HL.CH / 2]); shift.append(float(np.hypot(*(HL.apply_h(p["H"], [c])[0] - c))))
        f = LY.fit2(p0, p1, p)["sim"]; R["mnn_ransac"].append((neg, f[0], 0, f[1], sig))
        top, second, err = vote(p0, p1, p); R["mnn_vote"].append((neg, top, top / max(second, 1.0), err, sig))
    print("== %s on %s: %d true pairs, %d impostors (LoFTR temperature %.3f)" % (name, tag, npair["pos"], npair["neg"], temp))
    print(" A. mutual-NN matches by LoFTR confidence   | true pairs: per pair, share right | impostors: per pair")
    for q in range(len(BINS) - 1):
        a = A["pos"][q]; print("    conf %.2f-%.2f | %7.1f  %.3f | %7.1f" % (BINS[q], min(BINS[q + 1], 1), a[0] / npair["pos"], a[1] / max(a[0], 1), A["neg"][q, 0] / npair["neg"]))
    lo = A["pos"][:4].sum(0); hi = A["pos"][4:].sum(0)
    print("    right matches per true pair: %.0f above the shipped 0.2 cut-off, %.0f below it (%.0f %% of all right matches are thrown away)" % (hi[1] / npair["pos"], lo[1] / npair["pos"], 100 * lo[1] / max(lo[1] + hi[1], 1)))
    print(" B. impostors: share of mutual-NN matches joining a cell to the same cell: median %.3f (position-encoding shortcut if large)" % np.median(same))
    shift = np.array(shift); out = {}
    for k in R:
        T, ok, ok1, negm = summ(R[k]); pos = ~negm; line = " %s %-10s T %4.0f correct %.3f within 1 sigma %.3f" % ("C." if k == "mnn_vote" else "  ", k, T, ok[pos].mean(), ok1[pos].mean())
        okp = ok[pos]
        line += " | by window shift px: <60 %.3f (n %d), 60-160 %.3f (n %d), >160 %.3f (n %d)" % (okp[shift < 60].mean() if (shift < 60).any() else np.nan, (shift < 60).sum(), okp[(shift >= 60) & (shift < 160)].mean(), ((shift >= 60) & (shift < 160)).sum(), okp[shift >= 160].mean() if (shift >= 160).any() else np.nan, (shift >= 160).sum())
        print(line, flush=True); out[k] = dict(T=float(T), correct=float(ok[pos].mean()), correct1=float(ok1[pos].mean()))
    T, ok, ok1, negm = summ(R["mnn_vote"], key=2)
    print("    mnn_vote accepted by peak / second peak (cut %.2f at 1 %% impostors): correct %.3f within 1 sigma %.3f" % (T, ok[~negm].mean(), ok1[~negm].mean()), flush=True)
    return out


if __name__ == "__main__":
    VAL = pickle.load(open(HL.FT + "val_val.pkl", "rb")); TR = pickle.load(open(HL.FT + "pairs_train.pkl", "rb")); allr = {}
    for spec in sys.argv[1:]:
        name, ckpt = spec.split("=", 1); model, torch = E3.load(ckpt)
        allr[name] = dict(val=run(name, model, torch, VAL, "validation"), pert=run(name, model, torch, TR, "metadata-error pairs (train sites)"))
        del model
    json.dump(allr, open(HL.FT + "why.json", "w"), indent=1)
