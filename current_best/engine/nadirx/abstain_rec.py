"""One frame's coarse and fine results -> the abstention layer's record (the format abstain.features.context reads, as eval/run_hytes.py
wrote it on MVP_abstention). Used live (map coordinates: the layer only uses distances) and for the logging runs (truth given: every
position becomes an offset from the truth, which is what abstain.model labels need).

Fine candidates come from best-ship's debug list with the abstain_hook fields (nadirx/fine.py FineChain.shadow): pos = the UAV position
best-ship's result() gives for that candidate, spot = its Q1 spot (nadir point), wins = windows with 8+ inliers."""
import math

from coarse import fusion
from nadirx import coarse as CO

RANKERS = ("boq", "megaloc", "desc", "cfog_fine", "cfog_coarse", "struct")


def sigma(alt, cam_fx):
    """The organisers' scoring unit (team_kit harness/score.py): hypot(8, 3 x max(alt, 100) / fx) metres."""
    return math.hypot(8.0, 3.0 * max(float(alt), 100.0) / float(cam_fx))


def build(m, f, c, fine_out, scene, cfg, timed_out=False, search=None, truth=None, image=None):
    """m: parsed metadata (nadirx.frame.parse); f: the coarse frame (nadirx.frame.coarse_frame); c: Coarse.locate's dict; fine_out: the
    fine chain's result (with debug) or None; scene: the map (to_map); cfg: the pipeline settings (last_answer_z, flat_min_frac);
    timed_out: the clock cut the fine chain; search: Coarse.search86's dict or None; truth: (x, y) of the true position for logging runs.
    -> record dict."""
    ox, oy = truth if truth is not None else (0.0, 0.0)
    off = lambda p: [round(float(p[0]) - ox, 2), round(float(p[1]) - oy, 2)]
    xy = lambda la, lo: tuple(float(v[0]) for v in scene.to_map([la], [lo]))
    near, wide = fusion.radii(f["gsd"], c.get("side"))
    q1 = [off(p) for p in c.get("q1") or []]
    reported = [off(p) for p in c.get("reported") or []]
    lists = c.get("lists") or {}
    rec = dict(key=str(f["key"])[-40:], site=m.get("site") or m.get("region") or "map", alt=float(m["alt"]), gsd=float(f["gsd"]),
               sig=sigma(m["alt"], m["cam_fx"]), info_frac=c.get("info_frac"), texture_share=c.get("texture_share"), z_sweep=c.get("z_sweep"),
               last_answer_z=float(cfg.get("last_answer_z", 7.0)), flat_min_frac=float(cfg.get("flat_min_frac") or 0.0),
               searched=[off(p) for p in c.get("sweep") or []], z_searched=c.get("z_sweep"), hyp=c.get("hyp"),
               reported=reported, z_reported=c.get("z_reported"),
               vote_tokens=reported, fusion_depth=CO.DEPTH, fused=q1,
               t_total=(c.get("t") or {}).get("total"), t_desc=0.0, t_cfog=0.0)       # coarse seconds, for the latency replay (abstain.replay.coarse_time)
    for r in RANKERS:
        if r in lists:
            rec[r], rec[f"z_{r}"] = [off(p) for p in lists[r]], c.get(f"z_{r}")
    # the fused confidence of Q1's wRRF part, as nadirx.coarse.wrrf computes it (reported in the token seat, DEPTH 20)
    answers = {**{k: lists[k] for k in CO.EDGE + ("desc",) if k in lists}, "tokens": c.get("reported") or []}
    old = fusion.DEPTH
    try:
        fusion.DEPTH = CO.DEPTH
        rec["z_fused"] = fusion.fuse(answers, near, wide)[1]
    finally:
        fusion.DEPTH = old
    if image is not None:
        from abstain.features import query_quality
        rec["q_contrast"], rec["q_valid"] = query_quality(image)
    if search is not None:
        rec.update(search86=[off(search["spot"])] if search.get("spot") is not None else [], z_search86=search.get("z"),
                   hyp86=search.get("hyp"), t_search86=search.get("seconds"))
    rec["fine"] = dict(coarse_spots=q1, near=near, wide=wide, sig=rec["sig"], timed_out=bool(timed_out),
                       cands=candidates(fine_out, q1, xy, off))
    az = ((fine_out or {}).get("debug") or {}).get("answer_z")        # verify z of the accepted placement (fine_over log_answer_z), else absent
    if isinstance(az, (int, float)):
        rec["fine"]["answer_z"] = float(az)
    return rec


def candidates(fine_out, q1, xy, off):
    """best-ship's debug candidates -> the layer's candidate dicts (pos, spot, move_m, match signals, windows, verify z, two-pass)."""
    dbg = (fine_out or {}).get("debug") or {}
    out = []
    for d in dbg.get("candidates") or []:
        rank = int(d["rank"])
        spot = q1[rank - 1] if 0 < rank <= len(q1) else None
        pos = off(xy(d["lat"], d["lon"])) if d.get("lat") is not None else None
        c = dict(rank=rank, stage=d["stage"], look=d.get("look"), inliers=int(d["inliers"]), ok=bool(d["ok"]) and pos is not None, pos=pos,
                 spot=spot, raw=d.get("raw", 0), ratio=d.get("ratio", 0.0), conf=d.get("conf", 0.0), spread=d.get("spread", d.get("hull")), hull=d.get("hull"),
                 nwin=d.get("nwin"),
                 elong=d.get("elong"), res_p90=d.get("res_p90"), magsac=d.get("magsac"), jack_m=d.get("jack_m"), s=d.get("s"),
                 h_scale=d.get("h_scale"), h_rot=d.get("h_rot"))
        if d.get("lat") is not None:
            c["_ll"] = (d["lat"], d["lon"])     # 2 Dec: the candidate's own position, the key of the lazy jackknife (nadirx/fine.py jack_at)
            c["_jk"] = d["_sid"] if "_sid" in d else c["_ll"]     # deferred positions key it by _sid instead
        if pos is not None and spot is not None:
            c["move_m"] = round(math.hypot(pos[0] - spot[0], pos[1] - spot[1]), 2)
            c["wins"] = [[w[0], w[1], *(a - b for a, b in zip(off(xy(w[2], w[3])), spot))] for w in d.get("wins") or []]
        out.append(c)
    # verify z: best-ship scores up to 8 candidates on unanswered frames; nadirx/fine logs which (rank, stage, look) each z belongs to
    v = dbg.get("verify") or {}
    for (rank, stage, look), z in zip(v.get("cands") or [], v.get("z") or []):
        hit = next((c for c in out if c["rank"] == rank and c["stage"] == stage and c.get("look") == look and "vz" not in c), None)
        if hit is not None and z is not None:
            hit["vz"] = float(z)
    # the two-pass second look at a near miss (best-ship logs it in dbg["two_pass"], not in the candidate list): what it gained over the
    # top-5 try at the same rank, and how far its place moved. Its windows are in sub-crop pixels, so none are kept.
    tp = dbg.get("two_pass") or {}
    if tp.get("second") is not None:
        rank = int(tp["rank"])
        spot = q1[rank - 1] if 0 < rank <= len(q1) else None
        pos = off(xy(tp["lat"], tp["lon"])) if tp.get("lat") is not None else None
        c = dict(rank=rank, stage="two_pass", look=None, inliers=int(tp["second"]), ok=bool(tp.get("ok")) and pos is not None, pos=pos, spot=spot,
                 spread=tp.get("hull", tp.get("spread")), elong=tp.get("elong"), res_p90=tp.get("res_p90"), magsac=tp.get("magsac"),
                 jack_m=tp.get("jack_m"), wins=[], h_scale=tp.get("h_scale"), h_rot=tp.get("h_rot"), nwin=tp.get("nwin"),
                 tp_gain=round(math.log1p(int(tp["second"])) - math.log1p(int(tp["first"])), 3))
        first = next((o for o in out if o["stage"] == "top5" and o["rank"] == rank), None)
        if pos is not None and spot is not None:
            c["move_m"] = round(math.hypot(pos[0] - spot[0], pos[1] - spot[1]), 2)
        if pos is not None and first is not None and first["pos"] is not None:
            c["tp_shift_m"] = round(math.hypot(pos[0] - first["pos"][0], pos[1] - first["pos"][1]), 2)
        out.append(c)
    return out
