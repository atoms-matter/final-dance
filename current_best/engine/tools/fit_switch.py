"""Fit and check the switch model (abstain/switch.py) on the C1 records. Laptop / CPU only (numpy, scikit-learn); the run time needs neither.

  python tools/fit_switch.py C1_DIR --loso                 leave-one-site-out report on the fit sites (the only numbers used to choose)
  python tools/fit_switch.py C1_DIR --out configs/switch_v4.json     fit on all fit sites and export the trees

Fit sites: every C1 site except d1_east / d1_west / HN120 / P4_test300 (test sets: never fitted, never printed here). Rows: every member
(geometry ok, >= 12 inliers, within `radius` sigma of the gate's fine answer) of frames the gate answered from a fine match, exact and
wrong-metadata modes; target = the member's true error / sigma, capped at 8.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from abstain import switch as SW  # noqa: E402
from abstain.policy import gate  # noqa: E402

TEST_SITES = ("d1_east", "d1_west", "HN120", "P4_test300")
HP = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, random_state=0)


def group(site):
    """Two flight lines over the same ground (20150204 / 20150428 ControlledRelease, the two AgulhasBox5ZA lines) are ONE group: leaving
    out one line while fitting on its twin is not held out."""
    return site.split("_", 1)[1] if site[:4].isdigit() and "_" in site else site


def points(err, sig):
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if err <= k * sig:
            return p
    return -20


def frames(c1, radius):
    """-> [dict(site, mode, sig, alt, base points, cands, ans)] for fit-site frames the gate answered from a fine match."""
    out = []
    for dd in sorted(Path(c1).iterdir()):
        site, _, mode = dd.name.partition("__")
        if site in TEST_SITES or mode not in ("exact", "wrong") or not (dd / "frames.jsonl").exists():
            continue
        for line in open(dd / "frames.jsonl"):
            r = json.loads(line)
            if "fine" not in r:
                continue
            g = gate(r)
            if g["pos"] is None or g.get("rule") != "inliers":
                continue
            out.append(dict(site=site, mode=mode, sig=r["sig"], alt=r["alt"], base=points(math.hypot(*g["pos"]), r["sig"]), cands=r["fine"]["cands"],
                            ans=g["pos"]))
    return out


def rows(fr, radius):
    X, y = [], []
    for f in fr:
        ms = SW.members(f["cands"], f["ans"], f["sig"], radius)
        if len(ms) < 2:
            continue
        for c in ms:
            X.append(SW.feats(c, f["sig"]))
            y.append(min(math.hypot(*c["pos"]) / f["sig"], 8.0))       # C1 positions are offsets from the truth
    return np.array(X), np.array(y)


def fit(fr, radius):
    X, y = rows(fr, radius)
    return HistGradientBoostingRegressor(monotonic_cst=list(SW.MONO), **HP).fit(X, y)


def export(m, margin, radius):
    trees = []
    for (p,) in m._predictors:
        trees.append([[int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]), float(n["value"]), bool(n["is_leaf"])]
                      for n in p.nodes])
    return dict(feats=list(SW.FEATS), base=float(np.ravel(m._baseline_prediction)[0]), trees=trees, margin=margin, radius=radius)


def loso(fr, margin, radius):
    tot = defaultdict(lambda: dict(n=0, base=0, new=0, better=0, worse=0, wrong=0))
    for g in sorted({group(f["site"]) for f in fr}):
        model = export(fit([f for f in fr if group(f["site"]) != g], radius), margin, radius)
        for f in (f for f in fr if group(f["site"]) == g):
            s = f["site"]
            new = f["base"]
            c, _ = SW.pick(model, f["cands"], f["ans"], f["sig"])
            if c is not None:
                new = points(math.hypot(*c["pos"]), f["sig"])
            band = "<300 m" if f["alt"] < 300 else "300-1000 m" if f["alt"] < 1000 else ">=1000 m"
            for k in (f"ALL {f['mode']}", f"{s[:34]} {f['mode']}", f"band {band} {f['mode']}"):
                t = tot[k]
                t["n"] += 1; t["base"] += f["base"]; t["new"] += new
                t["better"] += new > f["base"]; t["worse"] += new < f["base"]; t["wrong"] += new == -20 and f["base"] > -20
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("c1")
    ap.add_argument("--loso", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--radius", type=float, default=8.0)
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    fr = frames(a.c1, a.radius)
    if a.loso:
        tot = loso(fr, a.margin, a.radius)
        print(f"margin {a.margin} sigma, radius {a.radius} sigma, {len(fr)} frames on {len({f['site'] for f in fr})} fit sites, leave-one-ground-out (twin flight lines grouped)")
        print("| set | frames | gate | switch | change | better / worse | new wrong |\n|---|---|---|---|---|---|---|")
        for k, t in sorted(tot.items()):
            if a.detail or k.startswith(("ALL", "band")):
                print(f"| {k} | {t['n']} | {t['base'] / 10 / t['n']:.4f} | {t['new'] / 10 / t['n']:.4f} | {(t['new'] - t['base']) / 10 / t['n']:+.4f} | "
                      f"{t['better']} / {t['worse']} | {t['wrong']} |")
    if a.out:
        m = fit(fr, a.radius)
        model = export(m, a.margin, a.radius)
        X, _ = rows(fr, a.radius)
        err = max(abs(SW.predict(model, list(x)) - p) for x, p in zip(X[:2000], m.predict(X[:2000])))
        assert err < 1e-6, f"exported trees disagree with sklearn by {err}"
        model["fit"] = dict(sites=sorted({f["site"] for f in fr}), frames=len(fr), rows=int(len(X)), hp=HP, mono=list(SW.MONO))
        Path(a.out).write_text(json.dumps(model, separators=(",", ":")))
        print(f"wrote {a.out}: {len(model['trees'])} trees, {len(X)} rows, export check max diff {err:.2e}")


if __name__ == "__main__":
    main()
