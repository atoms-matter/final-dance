"""Self-check of the v3 abstention pieces on synthetic records, numpy only (no torch, no MINIMA, no map): token-z and edge-z features, the
second coarse candidate, Platt with altitude terms, the selection-aware map, label-shift rows, the ship-anchored policy, best-ship's
coarse fallback, the stage-yield table, the fitted stop rule, the thin-band lambda rule, and abstain_report.py end to end.
tests/check_fine.py covers the real pipeline (needs torch).

  python tests/check_abstain.py      -> "check_abstain ok"
"""
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from abstain import features as AF  # noqa: E402
from abstain import model as AM  # noqa: E402
from abstain import policy as AP  # noqa: E402
from abstain import replay as RP  # noqa: E402

STAGES = ("top5", "top5", "top5", "two_pass", "regsd", "fallback", "fallback", "centre")


def cand(rng, rank, stage, pos, inl):
    pos = [float(pos[0]), float(pos[1])]
    return dict(rank=rank, stage=stage, policy="grid", g=0.5, spot=[pos[0] + rng.normal(0, 20), pos[1] + rng.normal(0, 20)], inliers=int(inl),
                raw=int(inl * 3 + 40), ratio=round(min(inl / (inl * 3 + 40), 1.0), 3), conf=round(float(rng.random()), 3), magsac=0.3, ok=True,
                pos=pos, nwin=6, s=0.9, wins=[[int(inl), 0, 0.0, 0.0]], move_m=20.0, in_near=True, rival_crop=int(inl * 0.3), spread=0.3,
                resid=1.0, res_p90=2.0, elong=0.5, jack_m=1.0, t=1.0)


def record(rng, k, kind, alt):
    """kind: easy (strong true match), hard (weak true match, confident token search), neg (truth outside the circle)."""
    sig = math.sqrt(64 + (3 * alt / 200.0) ** 2)
    far = lambda: rng.normal(0, 1500, 2)
    true = rng.normal(0, 0.6 * sig, 2)
    cands = []
    for j, st in enumerate(STAGES):
        if kind == "easy" and j == 0:
            cands.append(cand(rng, 1, st, true, rng.integers(60, 200)))
        elif kind == "hard" and j in (0, 5):
            cands.append(cand(rng, 1 + j, st, true, rng.integers(14, 33)))
        else:
            cands.append(cand(rng, 1 + j, st, far(), rng.integers(5, 30)))
    if kind == "neg":
        cands = [cand(rng, 1 + j, st, far(), rng.integers(5, 40)) for j, st in enumerate(STAGES)]
    tok = [list(true + rng.normal(0, 5, 2))] if kind != "neg" else [list(far())]
    ztok = float(rng.uniform(6, 9) if kind == "hard" else rng.uniform(3, 8) if kind == "easy" else rng.uniform(1, 4.5))
    fused = [list(np.asarray(tok[0]) + (0 if rng.random() < 0.7 else rng.normal(0, 900, 2)))] + [list(far()) for _ in range(5)]
    return dict(key=f"k{k}", site=f"s{k % 6}", line=f"s{k % 6}", alt=alt, gsd=alt / 200.0, sig=sig, negative=kind == "neg",
                reported=tok + [list(far())], z_reported=ztok, searched=tok + [list(far())], z_searched=ztok + 0.2,
                hyp=dict(dyaw=float(rng.normal(0, 3)), dscale=1.0, inverted=False, z_map=3.0),
                cfog_fine=[list(np.asarray(tok[0]) + 3)], z_cfog_fine=float(rng.uniform(2, 6)), z_fused=float(rng.random()),
                t_total=2.0, t_desc=0.2, t_cfog=0.5, info_frac=0.5 if k % 7 == 0 else 0.97,
                fine=dict(cands=cands, near=max(128.0, 8 * sig), wide=256.0, coarse_spots=fused, timed_out=False, sig=sig))


def records(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        kind = ("easy", "easy", "hard", "neg")[k % 4]
        out.append(record(rng, seed * 10000 + k, kind, float(rng.choice([110.0, 200.0, 400.0, 900.0]))))
    return out


def main():
    F, S = records(1, 480), records(2, 240)

    # features: token z only where the token search's rank 1 is; a second coarse candidate when fusion put its rank 1 elsewhere
    r = F[2]
    ctx = AF.context(r)
    v_true = AF.cand_vector(r["fine"]["cands"][0], r["fine"]["cands"], ctx)
    v_far = AF.cand_vector(r["fine"]["cands"][1], r["fine"]["cands"], ctx)
    assert v_true["ztok"] > 5 and v_far["ztok"] == 0.0 and v_true["ztok_c"] == 0.0, "ztok counts at the token spot only, ztok_c on coarse only"
    assert v_true["zedge"] > 0 and v_far["zedge"] == 0.0
    two = [x for x in F if math.hypot(*np.subtract(x["fine"]["coarse_spots"][0], x["searched"][0])) > AF.context(x)["near"]]
    assert two and all(len(AF.coarse_cands(AF.context(x))) == 2 for x in two), "token spot elsewhere -> its own coarse candidate"
    assert {i for _, i in AM.candidates(two[0])} >= {-1, -2}
    # full_v: the reported rank 1 is a third coarse candidate only where no other coarse candidate is
    x0 = two[0]
    far_rep = [list(np.add(x0["fine"]["coarse_spots"][0], [5000.0, 0.0]))]
    assert len(AF.coarse_cands(AF.context(dict(x0, reported=far_rep)))) == 3
    assert len(AF.coarse_cands(AF.context(dict(x0, reported=[x0["searched"][0]])))) == 2
    # the fallback layer's 86-version search: its own candidate, flag, z and heading change, set on that candidate only
    y = dict(x0, search86=[list(np.add(x0["fine"]["coarse_spots"][0], [-5000.0, 0.0]))], z_search86=9.0, hyp86=dict(dyaw=20.0, dscale=1.0))
    cy = AF.context(y)
    s86 = [c for c in AF.coarse_cands(cy) if c["src"] == "search86"]
    assert len(s86) == 1
    v86 = AF.cand_vector(s86[0], y["fine"]["cands"], cy)
    assert v86["s86"] == 1.0 and v86["z86"] == 9.0 and abs(v86["hyp"] - 20.0 / 30.0) < 1e-9
    for c in AF.eligible(y["fine"]["cands"]):
        vy, vx = AF.cand_vector(c, y["fine"]["cands"], cy), AF.cand_vector(c, x0["fine"]["cands"], AF.context(x0))
        assert vy["s86"] == 0.0 and vy["z86"] == 0.0 and vy == vx, "other candidates' signals do not change when the search ran"

    # label shift: draws rows per positive candidate, one per negative candidate; weights still sum to 1 per frame
    rows0, rows4 = AM.table(F[:8]), AM.table(F[:8], label_shift=6.0)
    npos = sum(1 for x in rows0 if x["e"] < 1e8)
    assert len(rows4) == npos * 4 + (len(rows0) - npos)
    for f in range(8):
        assert abs(sum(x["w"] for x in rows4 if x["f"] == f) - 1) < 1e-9

    # model: altitude Platt, selection map, monotone P, JSON round trip with meta
    m, rows, oof = AM.fit(F, log=lambda s: None)
    assert np.all(np.diff(oof, axis=1) >= -1e-12)
    assert any(k.startswith("alt,") for k in m.base.platt), "Platt with altitude terms"
    assert m.meta.get("select") and "p8" in m.meta["select"], "selection-aware map"
    assert "ztok" in m.base.feats or "ztok_c" in m.base.feats, f"token z should survive sign selection here: {m.base.feats}"
    mb, _, _ = AM.fit(F, log=lambda s: None, platt="band", select=False)
    assert not any(k.startswith("alt,") for k in mb.base.platt) and not mb.meta.get("select")
    P = m.recal([0.5, 0.6, 0.7, 0.9])
    assert np.all(np.diff(P) >= -1e-12), "recalibrated P stays monotone"
    with tempfile.TemporaryDirectory() as t:
        m.meta.update(p_veto=0.0, lam_rescue={"all": 0.0})
        m.save(f"{t}/m.json")
        m2 = AM.EVModel.load(f"{t}/m.json")
        c = AM.candidates(F[0])[0][0]
        assert np.allclose(m.predict(c, F[0]["fine"]["cands"], AF.context(F[0])), m2.predict(c, F[0]["fine"]["cands"], AF.context(F[0])))
        assert m2.meta["select"] == json.loads(json.dumps(m.meta["select"])), "meta round trip"

    # ship-anchored policy: with no veto, every frame ship answers keeps ship's answer; rescues only where ship abstains
    for x in S:
        s, d = AP.decide(x), AP.decide_ship_ev(x, m, 0.0, 0.0)
        if s["pos"] is not None:
            assert d["pos"] == s["pos"], "ship's answers are kept when p_veto = 0"
        else:
            assert d["rule"] in ("none", "rescue_ev", "rescue_ev_coarse")
    hard = [x for x in S if x["key"].endswith(("2", "6")) and AP.decide(x)["pos"] is None]
    assert hard and sum(AP.decide_ship_ev(x, m, 0.0, 0.0)["pos"] is not None for x in hard) > 0, "some weak frames are rescued"
    assert AP.decide_ship_ev(S[0], m, 1e9, 1.01)["rule"] in ("veto", "none"), "p_veto above 1 refuses every ship answer (rescue off)"
    # after a veto the layer decides again without the vetoed place: it may answer elsewhere, never within 8 sigma of the vetoed answer
    n_vr = 0
    for x in S[:80]:
        s0 = AP.decide(x)
        if s0["pos"] is None:
            continue
        d = AP.decide_ship_ev(x, m, -1e9, 1.01)
        assert d["rule"] == "veto" or (d["rule"].startswith("veto_rescue") and math.hypot(*np.subtract(d["pos"], s0["pos"])) > 8 * AF.context(x)["sig"]), d
        n_vr += d["rule"].startswith("veto_rescue")
    assert n_vr > 0, "a vetoed frame can be answered elsewhere when rescue is on"
    # best-ship's coarse fallback
    x = dict(S[2], z_reported=6.0)
    x["fine"] = dict(x["fine"], cands=[])
    assert AP.ship_cf(x)["rule"] == "coarse_fallback" and AP.ship_cf(dict(x, z_reported=4.0))["rule"] == "none"

    # replay: ship_ev kind, stage yield, stage skip, fitted stop rule
    out = RP.replay(S[0], "ship_ev", m, 0.0, dict(deadline=1e9))
    assert set(out) >= {"pos", "t", "windows"}
    sy = RP.stage_yield(F[:120], m, 0.0)
    assert sy and all({"gain", "n", "s"} <= set(v) for d in sy.values() for v in d.values())
    m.meta["stage_yield"] = {b: {st: dict(gain=-1.0, n=99, s=1.0) for st in ("centre",)} for b in map(str, range(5))}
    assert RP.skipped(dict(alt=200.0), m) == {"centre"}
    sk = RP.replay(S[0], "ev", m, 0.0, dict(deadline=1e9), skip=True)
    assert sk["n_cands"] <= RP.replay(S[0], "ev", m, 0.0, dict(deadline=1e9))["n_cands"]
    st = RP.fit_stop(F[:80], m, 0.0, dict(deadline=1e9), grid=dict(p_stop=(0.9, 0.97), e_stop=(8.0,), rival_p8=(0.1,)), log=lambda s: None)
    assert set(st) == {"p_stop", "e_stop", "rival_p8"}
    m.meta["stop"] = dict(p_stop=2.0)          # unreachable: the chain never stops early
    assert not AP.stop_ev(S[0]["fine"]["cands"], AF.context(S[0]), m)

    # thin bands get the most careful margin; abstain_report.py end to end with every new flag
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    import abstain_report as AR
    few = [x for x in F if x["alt"] != 900.0] + [x for x in F if x["alt"] == 900.0][:20]
    mf, rf, of = AM.fit(few, log=lambda s: None)
    lam = AR.fit_lambda(few, rf, of, "cap", lambda s: None, mf)
    b900 = AM.band_of(900.0)
    assert lam[b900] == max(v for b, v in lam.items() if b not in (b900, "all")) + 1.0 or lam[b900] == float(AR.LAMS[-1]), lam
    # 27/35 (best-ship 7337356 mvp.json): 27 for ranks 1-5 in top5 / regsd / dense, 35 in the centre stage and everywhere else
    from abstain import policy as APx
    th = lambda rank, stage: APx.thr_of(dict(rank=rank, stage=stage))
    assert (th(3, "top5"), th(2, "regsd"), th(5, "dense"), th(1, "two_pass"), th(1, "centre"), th(7, "fallback"), th(6, "top5")) == (27, 27, 27, 27, 35, 35, 35)
    # the guarded coarse gate: a coarse answer only where ship has none, z_reported >= 7 and the frame is not flat
    g0 = dict(S[0], fine=dict(S[0]["fine"], cands=[]), reported=[[1.0, 2.0]])
    assert APx.gate(dict(g0, z_reported=8.0, info_frac=0.95))["rule"] == "coarse_gate"
    assert APx.gate(dict(g0, z_reported=8.0, info_frac=0.5))["pos"] is None
    assert APx.gate(dict(g0, z_reported=6.0, info_frac=0.95))["pos"] is None
    assert APx.gate(dict(g0, z_reported=8.0, info_frac=None))["pos"] is None
    # full_v records: the last-answer rule on Q1's rank 1 and the sweep's z, with the runtime's threshold from the record
    z0 = dict(g0, z_sweep=7.5, info_frac=0.95, fine=dict(g0["fine"], coarse_spots=[[9.0, 9.0]]))
    assert APx.gate(z0)["pos"] == [9.0, 9.0] and APx.gate(dict(z0, z_sweep=6.9))["pos"] is None
    assert APx.gate(dict(z0, z_sweep=6.9, last_answer_z=6.5))["pos"] == [9.0, 9.0]
    assert APx.gate(dict(z0, info_frac=0.9))["rule"] == "flat" and APx.gate(dict(z0, info_frac=0.9, flat_min_frac=0.8))["pos"] == [9.0, 9.0]
    # runtime view: heading search gated on z_reported, centre stage first, ship's chain cut at an answer or the fine budget
    from abstain import replay as RP2
    for r in S[:40]:
        v = RP2.runtime_view(r, budget=15.0, ms_win=124.0, gate=5.0, centre_first=True)
        assert RP2.runtime_view(r, budget=1e9)["searched"] == r["searched"], "gate off by default"
        assert (v["searched"] == []) == (r["z_reported"] >= 5.0), (r["z_reported"], v["searched"])
        st = [c["stage"] for c in v["fine"]["cands"]]
        assert st == sorted(st, key=lambda x: x != "centre") and len(st) <= len(r["fine"]["cands"]), st
        assert sum(RP2.windows_run(c, 60) for c in v["fine"]["cands"]) * 0.124 <= 15.0 + 6 * 0.124 + 1.0
    tiny = RP2.runtime_view(S[0], budget=0.5)
    assert tiny["fine"]["timed_out"] and len(tiny["fine"]["cands"]) <= 1, tiny["fine"]["cands"]
    # the sorted-sweep cut search picks the same threshold as trying every threshold on every photo
    for feat, (t, hi) in AR.fit_cuts(F).items():
        vals = sorted({float(x) for x in (AF.features(r).get(feat) for r in F) if x is not None})
        brute = max([-np.inf] + vals + [np.inf], key=lambda u: (AR.summary(F, AR.cut_answers(F, feat, u, hi))["score"], u if hi else -u))
        assert t == brute, (feat, t, brute)
    with tempfile.TemporaryDirectory() as t:
        for name, R in (("fit", F), ("score", S)):
            os.makedirs(f"{t}/{name}")
            with open(f"{t}/{name}/frames.jsonl", "w") as fo:
                fo.writelines(json.dumps(x) + "\n" for x in R)
        res = subprocess.run([sys.executable, f"{ROOT}/eval/abstain_report.py", "--ev", "--hard-negs", "--fit", f"{t}/fit", "--score", f"{t}/score", f"{t}/score",
                              "--label-shift", "6", "--stage-yield", "--fit-stop", "--runtime-view", "15", "--max-rank", "30", "--rescue-wrong", "0.02", "--save-model", f"{t}/ev.json", "--const", '{"coarse_mult": 1.0}'],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-3000:]
        txt = res.stdout
        for s in ("| ship_cf |", "| ship+EV |", "| ship+EV (rescue only) |", "band Platt, no selection map", "label shift 6 m",
                  "Points per fine stage", "| ship+EV | 278 |", "stage skip", "| ship+EV (strict rescue) |", "| gate+EV |", "| gate+veto |", "change vs gate"):
            assert s in txt, f"missing in the report: {s}"
        saved = json.load(open(f"{t}/ev.json"))["meta"]
        assert {"select", "lam", "lam_rescue", "p_veto", "stop", "stage_yield", "provenance"} <= set(saved), sorted(saved)
        print("\n".join(l for l in txt.splitlines() if l.startswith("| ship") or l.startswith("| EV+coarse+vz |"))[:3000])
    print("check_abstain ok")


if __name__ == "__main__":
    main()
