"""One frame through the whole pipeline (runs inside the worker process).

Order (decisions 2, 7, 10, fallback layer of 9 Nov):
1. coarse -> Q1 (30 spots). Send the coarse decision at once: the last-answer rule (sweep z >= last_answer_z on Q1's rank 1, guard passed)
   gives a coarse-only `match`, else `no_match` carrying Q1 rank 1 as the guess.
2. fine: best-ship's chain on Q1's spots (top 5 with two-pass, gsd retry, ranks 6-30, centre on 1-20, verify). Each verified proposal is sent
   as it appears; the chain's final word (including a revoke) decides; a fine answer beats the coarse rule.
3. fallback (no accepted answer, time left): the 86-version search until the clock stops it. Until rescue passes (abstention, M10), its spot
   is only the guess on the `no_match` line.
Abstention layer (cfg abstain_model, default off): after fine, the layer keeps the engine's answer (or the last-answer rule's) unless its
P(within 8 sigma) is below p_veto, and with cfg rescue it may answer an unanswered frame; after the fallback it decides again with the
search's spot as one more candidate. Off = exactly the answers above.
Every message is a full decision; the supervisor answers with the latest one ("last decision wins").
"""
from nadirx import mem_probe as MP      # memory readings (MEM_PROBE, default off)
import json
import sys
import math
import os
import time
from pathlib import Path

import torch

from nadirx import config as C
from nadirx import frame as FR


def xy(spots):
    """Spots as plain [[x, y]] floats, for the JSON log."""
    return [[float(p[0]), float(p[1])] for p in (spots or [])]


def candidate_scale(base_h, takeoff, ground, min_frac=0.25):
    """Height ratio for the lean candidate-DEM coarse sweep (cfg coarse_candidate_dem), or None when the row cannot
    support it: no take-off elevation, no DEM reading under the spot, or an implausible height. base_h is the frame's
    alt (above take-off), takeoff the DEM elevation of the take-off point, ground the DEM height under the spot."""
    if ground is None or takeoff is None or base_h is None or not (float(base_h) > 0.0):
        return None
    height = float(base_h) + float(takeoff) - float(ground)
    if not math.isfinite(height) or height <= 0.0 or height < float(min_frac) * float(base_h):
        return None
    return height / float(base_h)


def decision(status, ll=None, conf=None, why=""):
    return dict(status=status, lat=None if ll is None else float(ll[0]), lon=None if ll is None else float(ll[1]), conf=conf, why=why)


def after_fine_refusal(final, fine_debug, cfg, guess):
    """cfg veto_drops_coarse (5 Dec, default off): when the fine stage refused its answer as ambiguous (a strong match > 8 sigma away), the
    coarse last-answer match, made on the same repeating terrain, is withdrawn too. Otherwise the decision so far stands."""
    if cfg.get("veto_drops_coarse") and fine_debug.get("ambiguous_far") is not None and final["status"] == "match":
        return decision("no_match", guess, None, "veto_coarse")
    return final


class Pipeline:
    def __init__(self, cfg, dev="cuda", log=print):
        for k_, v_ in (cfg.get("env") or {}).items():     # audit 19 Nov: the config carries the engine switches (NADIR_COARSE_ONLY, NADIR_RANSAC_PX, ...), so serve reproduces the arm
            os.environ[str(k_)] = str(v_)
        from nadirx import coarse as CO
        from nadirx import fine as FN
        self.cfg, self.dev, self.log = cfg, dev, log
        mdl = C.models(cfg)
        import hashlib
        sb = C.swap_base(cfg)          # 1 Dec portable arms: the adapter's frozen base from the models folder, checked to be s250
        if sb:
            hb = hashlib.sha256(open(sb, "rb").read()).hexdigest()
            assert hb == C.S250_SHA256, f"NADIR_SWAP_BASE {sb}: sha256 {hb[:16]} is not s250 ({C.S250_SHA256[:16]})"
            os.environ["NADIR_SWAP_BASE"] = sb
            log(f"SWAP_BASE = {sb} sha256 {hb[:16]}")
        if cfg.get("stock_matcher"):        # job A arm stock_fine: the repo's stock MINIMA weights, logged as MATCHER_CKPT by match_minima.py
            mdl["s250"] = None
        else:
            h = hashlib.sha256(open(mdl["s250"], "rb").read()).hexdigest()
            if os.environ.get("HIF_ALLOW_CKPT"):   # hif_fine_v1 benchmark copy only: another fine-tuned checkpoint on purpose
                log(f"MATCHER s250 slot = {mdl['s250']} sha256 {h[:16]}")
            else:
                assert h == C.S250_SHA256, f"{mdl['s250']}: sha256 {h[:16]} is not s250 (ea5c4b0541d8d364); several files on PARAM share its name"
        pre = Path(cfg["preprocess"])
        fo = C.z_rescue_keys(cfg.get("fine_over"))     # z rescue_* settings -> the engine's verify_* keys, before any reader or hook
        cand_dem = CO.check_candidate_dem(cfg)      # coarse candidate-DEM arm (lean): validated before anything loads
        dem_path = None
        dem_report = {}
        dem_error = None
        if cfg.get("require_dem") or fo.get("dem_height") or fo.get("image_tilt_dem") or cfg.get("dem_agl") or cand_dem:
            from nadirx import dem as DM
            dem_agl = cfg.get("dem_agl")
            dem_path = DM.resolve(fo.get("dem_dir") or (dem_agl if isinstance(dem_agl, str) and dem_agl != "auto" else None), pre)
            if dem_path is None:
                dem_error = FileNotFoundError(f"DEM missing: expected {pre / 'dem'} or a configured DEM path")
            else:
                info = dem_path / "dem.json" if dem_path.is_dir() else dem_path.parent / "dem.json"
                dem_report = json.loads(info.read_text()) if info.exists() else {}
                if dem_report.get("coverage_map") == 0:
                    dem_error = DM.DemCoverageError(f"DEM has no usable coverage over the map: {dem_path}")
                    dem_path = None
            if dem_error and cfg.get("require_dem"):
                raise dem_error
        man = json.load(open(pre / "manifest.json")) if (pre / "manifest.json").exists() else {}
        self.map = cfg.get("map") or man.get("source")
        if not cfg.get("map") and self.map and not Path(self.map).exists() and man.get("source_rel"):
            self.map = str((pre / man["source_rel"]).resolve())      # built elsewhere (PARAM): the map relative to the preprocess folder
            log(f"map: manifest path missing here, using {self.map}")
        assert self.map, "no map: preprocess/manifest.json names it, or set cfg map"
        self.coarse = CO.Coarse({**cfg, **mdl, "map": self.map}, dev, log)
        self.ev, self.alog = None, None
        if cfg.get("abstain_model"):
            from abstain.model import EVModel
            self.ev = EVModel.load(cfg["abstain_model"])
        if cfg.get("abstain_log"):
            self.alog = open(cfg["abstain_log"], "a")
        hook = {"abstain_hook": True} if (self.ev is not None or self.alog is not None or cfg.get("final_rules")) else {}     # final_rules (MVP_Orin abstention-best, 16 Nov) needs each candidate position
        if cfg.get("final_rules") and cfg.get("answer_z_min") is not None:
            hook["log_answer_z"] = True
        if hook and cfg.get("abstain_hook_lite") and self.ev is None and self.alog is None and not cfg.get("switch_model"):
            hook["abstain_hook_lite"] = True     # 2 Dec: rescue-only arms skip the jackknife and window positions (switch / ivw4 / logging need them)
        if hook and cfg.get("abstain_hook_defer") and self.ev is None and self.alog is None:
            hook["abstain_hook_defer"] = True    # 2 Dec: positions solved after the answer, only where the rules read them (_fill_positions)
        if hook and cfg.get("abstain_hook_lazy") and self.ev is None and self.alog is None:
            hook["abstain_hook_lazy"] = True     # 2 Dec: no window positions; the jackknife only for ivw4's members, after the answer (final_rules _fill_jack)
        self.dem_dir = None
        self.candidate_dem = False
        if fo.get("dem_height") or fo.get("image_tilt_dem") or cfg.get("dem_agl") or cand_dem:     # nadirx/dem.py: a machine-specific dem_dir that is not here falls back to <preprocess>/dem
            d = dem_path
            if d is None:
                log(f"ERROR {dem_error}: DEM OFF, heights stay above take-off")
                fo.update(dem_height=False, image_tilt_dem=False)
                cfg["dem_agl"] = None
                if cand_dem:
                    log("WARNING coarse_candidate_dem on but no DEM: keeping the scale grid, no predicted scale")
            else:
                self.dem_dir = str(d)
                if fo.get("dem_height") or fo.get("image_tilt_dem"):
                    fo["dem_dir"] = str(d)
                if cfg.get("dem_agl"):
                    cfg["dem_agl"] = str(d)
                if cand_dem:     # lean arm (branch dem-integration): one scale, plus one the DEM predicts under the spot
                    self.coarse.loc_sweep.cfg["hyp_scale"] = [1.0]
                    self.candidate_dem = True
                    log("coarse candidate DEM: lean (one-scale sweep + one DEM-predicted scale)")
                rep = dem_report
                log(f"DEM {d} (map coverage {rep.get('coverage_map', '?')}, {rep.get('min_m', '?')} .. {rep.get('max_m', '?')} m)")
        self._geoid, self._dems = None, {}
        self.takeoff_datum = cfg.get("takeoff_datum", "orthometric")
        if self.takeoff_datum not in (None, "orthometric", "ellipsoid", "auto"):
            raise ValueError(f"takeoff_datum: orthometric | ellipsoid | auto, not {self.takeoff_datum!r}")
        if self.takeoff_datum in ("ellipsoid", "auto"):     # alt_takeoff_pt_dem on the WGS84 ellipsoid (HyTES rows are; d1 / dev2 agree with GLO-30 as given)
            from nadirx import dem as DM
            base = pre / "dem" if not self.dem_dir else (Path(self.dem_dir) if Path(self.dem_dir).is_dir() else Path(self.dem_dir).parent)
            gp = Path(cfg.get("geoid") or base / "geoid" / DM.GEOID_NAME)
            if gp.exists():
                self._geoid = DM.Geoid(gp)
                log(f"take-off datum {self.takeoff_datum}, geoid {gp}")
            else:
                log(f"WARNING takeoff_datum {self.takeoff_datum} but no geoid at {gp}: treated as "
                    + ("missing (DEM heights off)" if self.takeoff_datum == "ellipsoid" else "orthometric"))
        self.takeoff_datum = self.takeoff_datum or "orthometric"
        self.fine = FN.make(str(pre / "fine"), mdl["s250"], mdl["minima_repo"], over={**fo, **hook},
                            speed={k: v for k, v in cfg.items() if k.startswith("fine_") and k != "fine_over"}, log=log)
        self.scratch = self.fine.tmp
        from nadirx import speed_v2      # speed_v2 stage versions from the v2_* settings (nadirx/speed_v2.py); the defaults switch nothing on
        self.speed_v2 = speed_v2.install(self, cfg, log)
        self.speed_v2_failed = getattr(self, "speed_v2_failed", [])     # audit 5 Dec: versions that did not switch on (also in every frame's debug)

    def warm(self):
        """Run every GPU stage once on stand-in inputs at start-up (untimed), so the first photo does not pay for CUDA's lazy kernel loading,
        cuDNN / cuBLAS set-up and the custom kernels' compile (the first PARAM traces: about 1.6 s of loading inside the first photo per level).
        Results are thrown away and no state is kept; a failure here only logs."""
        t = time.time()
        if self.cfg.get("trt"):     # TensorRT engines (nadirx/trt.py): built into /tmp if missing, then swapped in; off by default
            from nadirx import trt as TRT
            self.trt_parts = TRT.install(self, self.cfg, self.log)
        try:
            self.coarse.warm()
        except Exception as e:      # warm-up must never stop serving
            self.log(f"warm-up skipped a step: {type(e).__name__}: {e}")
        torch.cuda.synchronize() if self.dev == "cuda" else None
        self.log(f"warm-up {time.time() - t:.1f} s")

    def abstain(self, arec, engine, coarse_dec, q1):
        """The layer's decision on this frame's record, anchored on what the engine and the last-answer rule actually answered.
        -> a decision dict, or None to keep the current one (also when the engine's answer is not among the logged candidates)."""
        from abstain.policy import decide_ship_ev
        sc, ox, oy = self.coarse.scene, *(arec.get("_truth") or (0.0, 0.0))
        cands = arec["fine"]["cands"]
        if engine is not None:
            x, y = sc.to_map([engine["lat"]], [engine["lon"]])
            p = (float(x[0]) - ox, float(y[0]) - oy)
            hit = [(i, c) for i, c in enumerate(cands) if c.get("ok") and c.get("pos") is not None and math.hypot(c["pos"][0] - p[0], c["pos"][1] - p[1]) <= 1.0]
            if not hit:
                return None
            i, c = max(hit, key=lambda t: t[1]["inliers"])
            s = dict(i=i, rule="engine", pos=c["pos"])
        elif coarse_dec["status"] == "match" and q1:
            s = dict(i=-2, rule="coarse_gate", pos=q1[0])
        else:
            s = dict(i=None, rule="none", pos=None)
        g = (self.ev.meta or {}).get("gate") or {}
        lam = (g.get("lam_rescue") if g.get("lam_rescue") is not None else self.ev.meta.get("lam_rescue")) if self.cfg.get("rescue") else 1e9
        p_veto = g.get("p_veto", self.ev.meta.get("p_veto", 0.0))
        d = decide_ship_ev(arec, self.ev, lam, p_veto, dict(coarse=True, vz="logged"), base=lambda r: s)
        arec["decision"] = dict(policy="ship+EV", rule=d["rule"], i=d.get("i"), ev=d.get("ev"), p8=d.get("p8"))
        if d["pos"] is None:
            return decision("no_match", sc.to_ll(q1[0][0] + ox, q1[0][1] + oy) if q1 else None, None, f"abstain_{d['rule']}")
        if d["rule"] == "engine":
            return dict(engine, why="abstain_kept")
        if d["rule"] == "coarse_gate":
            return dict(coarse_dec, why="abstain_kept")
        ll = sc.to_ll(d["pos"][0] + ox, d["pos"][1] + oy)
        return decision("match", ll, max(0.0, min(1.0, (d.get("ev") or 0.0) / 10.0)), f"abstain_{d['rule']}")

    def _fill_positions(self, out, final, rec, m, remaining=None):
        """2 Dec deferred positions (cfg abstain_hook_defer): solve the fine candidates' UAV positions now, only where the decision rules
        will read them, so the rules see exactly what they saw when every position was solved during matching:
          - the gates left the frame unanswered: every candidate (the rescue groups places and the ratio check reads all of them);
          - the frame is answered and a rule reads positions of answered frames (ivw4 at this height, veto, swap, switch): the usable
            candidates (geometry ok, >= 12 inliers), the only ones those rules read;
          - otherwise none: an answered frame below position_min_alt costs nothing.
        With remaining (the frame clock), it stops once less than cfg defer_min_left_s (default 1.5 s) is left: a solve never pushes
        the frame past its budget; the rules then see only the positions solved in time (fewer places, never a later answer)."""
        from nadirx import final_rules as FRU
        cfg = self.cfg
        fd = (out or {}).get("debug") or {}
        lst = list(fd.get("candidates") or []) + ([fd["two_pass"]] if isinstance(fd.get("two_pass"), dict) else [])
        answered = final.get("status") == "match"
        need_all = not answered
        need_usable = answered and bool(cfg.get("pose_veto") or cfg.get("answer_z_min") is not None or cfg.get("swap_vote_max") is not None
                                         or (cfg.get("switch_model") and not cfg.get("position_rule"))
                                         or (cfg.get("position_rule") and FRU._position_alt_ok(cfg, dict(height_agl_m=rec.get("height_agl_m"), alt=m.get("alt")))))
        if not (need_all or need_usable):
            return
        left = float(cfg.get("defer_min_left_s", 1.5))
        for d in lst:
            if "_sid" not in d or d.get("lat") is not None:
                continue
            if remaining is not None and remaining() < left:
                break
            if need_all or (d.get("ok") and int(d.get("inliers", d.get("second")) or 0) >= 12):
                ll = self.fine.position_of(d["_sid"])
                if ll is not None:
                    d["lat"], d["lon"] = ll

    def _dem_obj(self, path=None):
        """The pipeline's own GroundHeight for a DEM folder/file, cached per path (the fine engine keeps its own); None without one."""
        path = path or self.dem_dir
        if not path:
            return None
        if path not in self._dems:
            from nadir.dem_height import GroundHeight
            self._dems[path] = GroundHeight(path)
        return self._dems[path]

    def _dem_range(self, lat, lon):
        """Sample the map around the current prior for the optional datum check."""
        dem = self._dem_obj()
        if dem is None:
            return None
        offsets = (-10000, -5000, -2000, 0, 2000, 5000, 10000)
        lon_scale = 111320.0 * max(0.05, math.cos(math.radians(lat)))
        heights = [dem.ground(lat + dn / 111320.0, lon + de / lon_scale)
                   for dn in offsets for de in offsets]
        valid = [h for h in heights if h is not None]
        return (min(valid), max(valid)) if len(valid) >= 20 else None

    def _coarse_candidate_dem(self, f, px, py, err, diag):
        """The lean coarse pass (cfg coarse_candidate_dem): the sweep runs at one scale, and Locator._scale_sweep may
        run one more at the height this frame's own take-off elevation and the DEM imply under the reported spot. Only
        this frame's row and the DEM are read; the hook and the sweep's cfg are restored before returning."""
        dem = self._dem_obj()
        cam = f["cam"]
        takeoff = cam.get("alt_takeoff_pt_dem")
        if dem is not None and takeoff not in (None, "") and not cam.get("_takeoff_missing"):
            base = float(f["h"])
            min_frac = float(self.cfg.get("coarse_candidate_dem_min_frac") or 0.25)

            def predict(seed):
                if seed is None:
                    diag.pop("scale_prediction", None)
                    return None
                diag["prediction_seed"] = [float(seed[0]), float(seed[1])]
                ground = dem.ground(*self.coarse.scene.to_ll(*seed))
                if ground is not None:
                    diag["scale_attempt"] = base + float(takeoff) - ground
                scale = candidate_scale(base, takeoff, ground, min_frac)
                if scale is not None:
                    diag["scale_prediction"] = base + float(takeoff) - ground
                return scale

            self.coarse.loc_sweep.cfg["predict_seed_scale"] = predict
        try:
            c = self.coarse.locate(f, px, py, err)
        finally:
            self.coarse.loc_sweep.cfg.pop("predict_seed_scale", None)
        c.update(diag)
        return c

    def run(self, row, remaining, send, err=None, key=None, prior_xy=None, image=None, mask=None, truth_xy=None, negative=False):
        """row: metadata dict (strings or floats). err: test-only metadata errors. prior_xy: test-only search centre in map coordinates
        (default: lat_sc / lon_sc). truth_xy / negative: logging runs only (abstain_log): positions in the record become offsets from the
        truth, and a negative frame (search centre moved out of reach) counts every answer as wrong. -> (final decision, debug)."""
        t0 = time.time()
        if self.dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        m = FR.parse(row)
        tdm = None
        if self.takeoff_datum != "orthometric" and not m.get("_takeoff_missing"):
            if self._geoid is None:                 # requested but no geoid shipped: the ellipsoid reading cannot be tested
                if self.takeoff_datum == "ellipsoid":
                    m["_takeoff_missing"] = True    # DEM heights off rather than tens of metres off
            else:
                n = self._geoid.N(float(m["lat_sc"]), float(m["lon_sc"]))
                if self.takeoff_datum == "ellipsoid":
                    m["alt_takeoff_pt_dem"] = float(m["alt_takeoff_pt_dem"]) - n       # nadirx/dem.py Geoid: H = h - N
                    tdm = dict(choice="ellipsoid", given=round(float(row.get("alt_takeoff_pt_dem") or 0), 1), n=round(n, 1))
                else:                           # auto: orthometric unless that reading is impossible near the prior and the converted one is not
                    from nadirx import dem as DM
                    rng = self._dem_range(float(m["lat_sc"]), float(m["lon_sc"]))
                    if rng is None:
                        tdm = dict(choice="orthometric", reason="no DEM to test with")
                    else:
                        choice, h, info = DM.choose_takeoff_datum(float(m["alt_takeoff_pt_dem"]), n, rng, float(self.cfg["fine_over"].get("takeoff_elev_check_m") or 30.0))
                        m["alt_takeoff_pt_dem"] = h
                        tdm = dict(**info, choice=choice)
                        if choice != "orthometric" or info["choice"] != "orthometric":
                            self.log(f"take-off datum {choice}: {tdm}")
        self._takeoff_datum = tdm
        img = image or os.path.join(self.cfg["images"], m["filename"])
        key = key or m["filename"]
        sc = self.coarse.scene
        if prior_xy is None:
            x, y = sc.to_map([m["lat_sc"]], [m["lon_sc"]])
            px, py = float(x[0]), float(y[0])
        else:
            px, py = prior_xy
            prior_lat, prior_lon = sc.to_ll(px, py)
            m = dict(m, lat_sc=prior_lat, lon_sc=prior_lon)
        self._alt_take = None
        if self.cfg.get("mag_declination"):     # audit 19 Nov (default off): the CSV yaw is magnetic (dev2 heading bias +1.5-1.9 deg = WMM declination there); true heading = yaw + declination
            if not hasattr(self, "_wmm"):
                import os as _os
                from pygeomag import GeoMag
                self._wmm = GeoMag(coefficients_file=_os.path.join("wmm", "WMM_2025.COF"))
            la_d, lo_d = sc.to_ll(px, py)
            dec = self._wmm.calculate(glat=la_d, glon=lo_d, alt=0.2, time=float(self.cfg.get("mag_epoch", 2025.0)), allow_date_outside_lifespan=True).d
            m = dict(m, yaw=(float(m["yaw"]) + dec) % 360.0)
        hrg = self.cfg.get("heading_roll_gain")
        if hrg:     # audit 19 Nov (default off): in banked turns the logged heading lags the image (dev2 fixed-wing: needed turn = +0.28..0.33 deg per deg of roll, spatial-fold CV);
            r_ = (float(m["roll"]) + 180.0) % 360.0 - 180.0     # roll > 0 = right wing down = turning right: the true heading is ahead of the logged one
            m = dict(m, yaw=(float(m["yaw"]) + float(hrg) * r_) % 360.0)
        to_ = row.get("alt_takeoff_pt_dem") if isinstance(row, dict) else None
        has_take = to_ not in (None, "", "0", 0, 0.0) and float(to_ or 0.0) != 0.0     # the column is optional (PS_SPEC); without it, alt above take-off cannot be turned into height above ground
        if self.cfg.get("dem_agl") and has_take:     # audit 19 Nov (default off): alt is above take-off; use the height above the ground at the search centre
            self._dem = self._dem_obj(self.cfg["dem_agl"])
            la_, lo_ = sc.to_ll(px, py)
            g_ = self._dem.ground(la_, lo_)
            dz_min = float(self.cfg.get("dem_min_dz") or 0.0)      # optional dead band (m): ignore a take-off/ground difference smaller than the DSM's own noise (default 0 = always apply)
            if g_ is not None and abs(float(m["alt_takeoff_pt_dem"]) - g_) >= dz_min:
                agl0 = self._dem.height_above_ground(la_, lo_, float(m["alt"]), float(m["alt_takeoff_pt_dem"]))
                self._alt_take = float(m["alt"])
                m = dict(m, alt=agl0)
            print(f"dem_agl take-off {float(m['alt_takeoff_pt_dem']):.1f} m, ground at search centre {g_ if g_ is None else round(g_, 1)} m, alt {self._alt_take or m['alt']:.1f} -> {m['alt']:.1f}", file=sys.stderr)
        f = FR.coarse_frame(m, img, self.map, key)
        if mask:
            tx, ty = sc.to_map([mask[0]], [mask[1]])
            self.coarse.mask_xy = (float(tx[0]), float(ty[0]), float(mask[2]))
        diag = {}
        ef = int(self.cfg.get("early_fine") or 0)
        pf_on = []
        if ef:
            self.fine.prefetch_end()        # a thread left by a frame that ended in an error
        use_ef = ef > 0 and not self.cfg.get("coarse_only") and not mask and os.environ.get("NADIR_ORACLE_OFF_M") is None

        def on_tokens(sweep):
            """early fine (cfg early_fine, default 0 = off; nadirx/fine.py FineChain.prefetch): start the fine stage's rank-1 work on the token
            search's rank 1 while CFOG runs. The match cache starts this frame here (not after coarse), so the early match stays in it."""
            if not sweep:
                return

            def make_rec(m=m, img=img, key=key, err=err, alt_take=self._alt_take):
                r = FR.fine_record(m, img, self.scratch, key, err)
                if alt_take is not None:      # as below (dem_agl)
                    r["height_takeoff_m"] = alt_take * (r["height_agl_m"] / float(m["alt"])) if m["alt"] else alt_take
                return r
            self.fine.cache_frame(f"{key}|{err}")
            pf_on.append(True)
            self.fine.prefetch(make_rec, sc.to_ll_many([sweep[0]])[0], ef, bool(self.cfg.get("early_fine_stream", True)))
        try:
            if os.environ.get("NADIR_ORACLE_OFF_M") is not None:     # oracle test: no coarse search at all (the crop is set below)
                c = dict(q1=[], t={}, z_sweep=None)
            elif self.candidate_dem:
                c = self._coarse_candidate_dem(f, px, py, err, diag)
            else:
                c = self.coarse.locate(f, px, py, err, on_tokens=on_tokens if use_ef else None)
        finally:
            self.coarse.mask_xy = None
        if mask:        # tests only: truth-masked (impostor) frame, best-ship's hard_negative_gt: every spot within mask[2] m of the truth is dropped
            tx, ty = sc.to_map([mask[0]], [mask[1]])
            keep = lambda pts: [p for p in pts if math.hypot(p[0] - float(tx[0]), p[1] - float(ty[0])) > mask[2]]
            n0 = len(c["q1"])
            c["q1"] = keep(c["q1"])
            c["shadow"] = {a: keep(v) for a, v in (c.get("shadow") or {}).items()}
            c["masked_dropped"] = n0 - len(c["q1"])
        if os.environ.get("NADIR_ORACLE_OFF_M") is not None:     # hif_fine_v1 benchmark copy, ORACLE test only: one crop at the truth moved by OFF m (0 = the true crop)
            tx, ty = sc.to_map([m["lat_gtruth"]], [m["lon_gtruth"]]); off = float(os.environ["NADIR_ORACLE_OFF_M"]); th = 2 * math.pi * FR.u01(key, "oracle")
            c["q1"] = [(float(tx[0]) + off * math.sin(th), float(ty[0]) + off * math.cos(th))]; c["z_sweep"] = None     # no coarse answer: only the fine stage can answer
        q1_ll = sc.to_ll_many(c["q1"])
        guess = q1_ll[0] if q1_ll else None
        tau = self.cfg.get("flat_tau")
        guard_ok = tau is None or c.get("info_frac", 1.0) >= float(self.cfg.get("flat_min_frac", 0.0))
        z = c.get("z_sweep")
        if guess and guard_ok and z is not None and z >= float(self.cfg["last_answer_z"]):
            coarse_dec = decision("match", guess, self.cfg["coarse_conf"], "last_answer")
        else:
            coarse_dec = decision("no_match", guess, None, "coarse_guess" if guard_ok else "flat_guard")
        send(coarse_dec)
        if not pf_on:       # early fine started this frame's cache already (on_tokens), with its rank-1 match in it
            self.fine.cache_frame(f"{key}|{err}")
        dbg = dict(masked=bool(mask), takeoff_datum=self._takeoff_datum, masked_dropped=c.get("masked_dropped"), coarse=dict(r1_ll=guess, z_sweep=z, z_reported=c.get("z_reported"), info_frac=c.get("info_frac"), level=c.get("level"),
                               rep_levels=c.get("rep_levels"), side=c.get("side"), t=c["t"], q1=c["q1"], hyp=c.get("hyp"), tok_shape=c.get("tok_shape"),
                               # C3: every ranker's own list and z (map x, y), for per-ranker recall
                               sweep=xy(c.get("sweep")), reported=xy(c.get("reported")), lists={k: xy(v) for k, v in (c.get("lists") or {}).items()},
                               z={k[2:]: float(v) for k, v in c.items() if k.startswith("z_") and v is not None},
                               # audit 5 Dec: what the fixes did on this frame (absent keys = nothing happened)
                               **{k: c[k] for k in ("desc_error", "cfog_error", "desc_cfog_dyaw", "early_fine_skipped") if k in c}),
                   t_coarse=time.time() - t0, **({"speed_v2_failed": self.speed_v2_failed} if getattr(self, "speed_v2_failed", None) else {}))
        final = coarse_dec
        out, arec, t_fine_end = None, None, None
        if q1_ll and remaining() > 0.5 and not self.cfg.get("coarse_only"):     # coarse_only: diagnostic arm (C3), no fine matching
            rec = self.fine.prefetch_rec() if pf_on else None     # early fine: the thread's record (the same function on the same inputs)
            if rec is None:
                rec = FR.fine_record(m, img, self.scratch, key, err)
                if self._alt_take is not None:      # dem_agl: height_agl_m = above ground at the search centre; height_takeoff_m = the metadata alt
                    rec["height_takeoff_m"] = self._alt_take * (rec["height_agl_m"] / float(m["alt"])) if m["alt"] else self._alt_take

            def emit(v):
                if isinstance(v, dict) and v.get("status") == "matched":
                    send(decision("match", (v["latitude"], v["longitude"]), min(float(v.get("confidence") or 0) / 100.0, 1.0), "fine_proposal"))
            t1 = time.time()
            out = self.fine.run(rec, q1_ll, remaining, emit)
            dbg["t_fine"] = time.time() - t1
            MP.stage("after_fine")
            dbg["t_hook"] = getattr(self.fine, "t_hook", None)     # 2 Dec timing: seconds of this frame's fine stage spent in the abstain hook
            fd = out.get("debug") or {}
            dbg["fine"] = dict(status=out.get("status"), answer=fd.get("answer"), stage_reached=fd.get("stage_reached"), revoked=fd.get("revoked"),
                               kept_proposal=out.get("kept_proposal", False), oom=fd.get("oom"),
                               # C2: why each candidate failed (ok=False: geometry gate; ok but few inliers: threshold) and the later checks
                               **{k: fd[k] for k in ("candidates", "candidates_matched", "ambiguous_far", "verify", "verify_mid", "verify_late", "answer_z", "veto", "cons",
                                                     "two_pass", "looks_tried", "accept_model", "vetoed_answer", "pose_verify", "fallback", "stages", "crop_skipped") if k in fd})
            if out.get("status") == "matched":
                final = decision("match", (out["latitude"], out["longitude"]), min(float(out.get("confidence") or 0) / 100.0, 1.0), "fine")
            else:
                final = after_fine_refusal(final, fd, self.cfg, guess)
            send(final)
            t_fine_end = remaining()
        if pf_on:       # early fine: the thread has ended (normally long before this); its log
            dbg["early_fine"] = self.fine.prefetch_end()
        if c.get("early_fine_err"):
            dbg["early_fine_err"] = c["early_fine_err"]
        if self.cfg.get("final_rules") and out is not None:     # abstention layer (MVP_Orin branch abstention-best, nadirx/final_rules.py; default off = unchanged)
            try:
                from nadirx import abstain_rec as AR
                from nadirx import final_rules as FRU

                def to_xy(la, lo):
                    x, y = sc.to_map([la], [lo])
                    return (float(x[0]), float(y[0]))
                tr0 = time.time()
                if self.cfg.get("abstain_hook_defer") and hasattr(self.fine, "position_of"):
                    self._fill_positions(out, final, rec, m, remaining)
                frec = AR.build(m, f, c, out, sc, self.cfg, timed_out=t_fine_end is not None and t_fine_end < 1.5, image=img)
                frec["height_agl_m"] = rec.get("height_agl_m")     # 2 Dec: the height the matcher switch (NADIR_ADAPTER_MAX_ALT) used; final_rules position_min_alt reads it
                if self.cfg.get("abstain_hook_lazy") or self.cfg.get("abstain_hook_defer"):
                    def fill_jack(cs):
                        for c_ in cs:
                            if remaining() < float(self.cfg.get("defer_min_left_s", 1.5)):
                                break     # 2 Dec: no jackknife solve past the frame's budget
                            k = c_.get("_jk")
                            if c_.get("jack_m") is None and k is not None:
                                c_["jack_m"] = self.fine.jack_at(*k) if isinstance(k, tuple) else self.fine.jack_at(k)
                    frec["_fill_jack"] = fill_jack
                tr1 = time.time()
                nf, info = FRU.apply(self.cfg, final, frec, to_xy, sc.to_ll, q1_ll[0] if q1_ll else None)
                dbg["t_rules_build"], dbg["t_rules_apply"] = tr1 - tr0, time.time() - tr1     # 2 Dec timing
                dbg["final_rules"] = info
                if nf is not final:
                    final = nf
                    send(final)
            except Exception as exc:          # a rule failure never costs the frame: the decision so far stands
                dbg["final_rules_err"] = f"{type(exc).__name__}: {exc}"[:200]
        if self.ev is not None or self.alog is not None:
            try:
                from nadirx import abstain_rec as AR
                arec = AR.build(m, f, c, out, sc, self.cfg, timed_out=t_fine_end is not None and t_fine_end < 1.5, truth=truth_xy, image=img)
                arec.update(_truth=truth_xy, negative=bool(negative))
                if self.ev is not None:
                    engine = final if (out is not None and out.get("status") == "matched") else None
                    arec["_engine"] = engine          # kept for the re-decision after the fallback: a vetoed answer stays vetoed
                    d = self.abstain(arec, engine, coarse_dec, arec["fine"]["coarse_spots"])
                    if d is not None:
                        final = d
                        send(final)
            except Exception as exc:          # the layer never costs a row: the current decision stands
                dbg["abstain_err"] = f"{type(exc).__name__}: {exc}"[:200]
        logging = arec is not None and self.alog is not None
        if (final["status"] != "match" or logging) and self.cfg.get("fallback", True) and remaining() > float(self.cfg.get("fallback_min_s", 0.5)):
            t2 = time.time()
            if mask:
                self.coarse.mask_xy = (float(tx[0]), float(ty[0]), float(mask[2]))
            try:
                s = self.coarse.search86(f, px, py, err, remaining)
            finally:
                self.coarse.mask_xy = None
            dbg["t_fallback"] = time.time() - t2
            if s:
                dbg["fallback"] = dict(spot=s["spot"], z=s["z"], hyp=s["hyp"], stopped=s["stopped"], first_pass=s.get("first_pass"),
                                       n_hyp=s.get("n_hyp"), seconds=s.get("seconds"))
                if s["spot"] is not None and mask:
                    tx, ty = sc.to_map([mask[0]], [mask[1]])
                    if math.hypot(s["spot"][0] - float(tx[0]), s["spot"][1] - float(ty[0])) <= mask[2]:
                        s["spot"] = None
                if arec is not None:          # the layer's extra candidate (and logged on every frame for the refit, section 9 rule 6)
                    ox, oy = truth_xy or (0.0, 0.0)
                    arec.update(search86=[[s["spot"][0] - ox, s["spot"][1] - oy]] if s["spot"] is not None else [], z_search86=s["z"],
                               hyp86=s["hyp"], t_search86=s.get("seconds"))
                if final["status"] != "match" and s["spot"] is not None:
                    final = decision("no_match", sc.to_ll(*s["spot"]), None, "fallback_guess")     # rescue off: a guess only
                    if self.ev is not None and arec is not None:
                        try:
                            d = self.abstain(arec, arec.get("_engine"), coarse_dec, arec["fine"]["coarse_spots"])
                            if d is not None and d["status"] == "match":
                                final = d
                        except Exception as exc:
                            dbg["abstain_err"] = f"{type(exc).__name__}: {exc}"[:200]
                    send(final)
        dbg["t_total"] = time.time() - t0
        if self.dev == "cuda":      # the frame's peak GPU memory (PyTorch's allocator; the Orin shares this with the CPU)
            dbg["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        if self.cfg.get("exhaustive") and out is not None:     # hif_fine_v1 Stage 1 research log (default off): after the clock (t_total), never changes `final`
            try:
                dbg["exh"] = self.fine.exhaustive(rec, q1_ll, coarse_dec, out.get("debug") or {})
            except Exception as exc:
                import traceback
                dbg["exh"] = dict(error=f"{type(exc).__name__}: {exc}"[:200], where=traceback.format_exc().splitlines()[-6:])
        if c.get("shadow"):         # job B: each shadow arm's whole fine chain, no clock, matches reused from the cache; logged only
            dbg["shadow"] = {}
            rec = FR.fine_record(m, img, self.scratch, key, err)
            if self._alt_take is not None:      # dem_agl: height_agl_m = above ground at the search centre; height_takeoff_m = the metadata alt
                rec["height_takeoff_m"] = self._alt_take * (rec["height_agl_m"] / float(m["alt"])) if m["alt"] else self._alt_take
            for arm, q in c["shadow"].items():
                ts, h0, m0 = time.time(), self.fine.mstats["hits"], self.fine.mstats["misses"]
                ll = sc.to_ll_many(q)
                if q == c["q1"]:
                    d = dict(final) if final["why"] != "fallback_guess" else dict(coarse_dec)
                    same = True
                else:
                    o = self.fine.run(rec, ll, lambda: 1e9, lambda v: None) if ll else {}
                    if o.get("status") == "matched":
                        d = decision("match", (o["latitude"], o["longitude"]), min(float(o.get("confidence") or 0) / 100.0, 1.0), "fine")
                    elif ll and guard_ok and z is not None and z >= float(self.cfg["last_answer_z"]):
                        d = decision("match", ll[0], self.cfg["coarse_conf"], "last_answer")
                    else:
                        d = decision("no_match", ll[0] if ll else None, None, "coarse_guess")
                    same = False
                dbg["shadow"][arm] = dict(d, same_q1=same, top5_same=q[:5] == c["q1"][:5], seconds=time.time() - ts,
                                          new_matches=self.fine.mstats["misses"] - m0, cached=self.fine.mstats["hits"] - h0)
        if arec is not None:
            dbg["abstain"] = arec.get("decision")
            if self.alog is not None:
                arec.pop("_truth", None)
                arec.pop("_engine", None)
                self.alog.write(json.dumps(dict(arec, final=dict(final)), default=float) + "\n")
                self.alog.flush()
        return final, dbg
