import hashlib
import json
import os
import time
from pathlib import Path

import torch

from nadirx import config as C
from nadirx import frame as FR


def xy(spots):
    return [[float(p[0]), float(p[1])] for p in (spots or [])]


def decision(status, ll=None, conf=None, why=""):
    return dict(status=status, lat=None if ll is None else float(ll[0]), lon=None if ll is None else float(ll[1]), conf=conf, why=why)


def veto_withdraws(cfg, z):
    """Does a fine ambiguity veto withdraw the coarse answer? Always, unless veto_looks_not_rivals (audit 5 Dec) is on and z >= looks_top_z:
    then q1 is rank 1 plus its 4 looks, every fine candidate sits around that one spot, and a 'far rival' is the matcher disagreeing with
    itself there, not a second place (on d1 / dev2 such withdrawals hit only right coarse answers: 1 in A0, 2 in A1, 0 wrong)."""
    return not (cfg.get("veto_looks_not_rivals") and z is not None and z >= float(cfg["looks_top_z"]))


class Pipeline:
    def __init__(self, cfg, dev="cuda", log=print):
        for k_, v_ in cfg["env"].items():
            os.environ[str(k_)] = str(v_)
        from nadirx import coarse as CO
        from nadirx import dem as DM
        from nadirx import fine as FN
        self.cfg, self.dev, self.log = cfg, dev, log
        mdl = C.models(cfg)
        sb = C.swap_base(cfg)
        hb = hashlib.sha256(open(sb, "rb").read()).hexdigest()
        assert hb == C.S250_SHA256, f"NADIR_SWAP_BASE {sb}: sha256 {hb[:16]} is not s250 ({C.S250_SHA256[:16]})"
        os.environ["NADIR_SWAP_BASE"] = sb
        log(f"SWAP_BASE = {sb} sha256 {hb[:16]}")
        h = hashlib.sha256(open(mdl["s250"], "rb").read()).hexdigest()
        log(f"MATCHER s250 slot = {mdl['s250']} sha256 {h[:16]}")
        pre = Path(cfg["preprocess"])
        dem_report = {}
        dem_error = None
        dem_path = DM.resolve(None, pre)
        if dem_path is None:
            dem_error = FileNotFoundError(f"DEM missing: expected {pre / 'dem'} or a configured DEM path")
        else:
            info = dem_path / "dem.json" if dem_path.is_dir() else dem_path.parent / "dem.json"
            dem_report = json.loads(info.read_text()) if info.exists() else {}
            if dem_report.get("coverage_map") == 0:
                dem_error = DM.DemCoverageError(f"DEM has no usable coverage over the map: {dem_path}")
                dem_path = None
        man = json.load(open(pre / "manifest.json")) if (pre / "manifest.json").exists() else {}
        self.map = man.get("source")
        if self.map and not Path(self.map).exists() and man.get("source_rel"):
            self.map = str((pre / man["source_rel"]).resolve())
            log(f"map: manifest path missing here, using {self.map}")
        assert self.map, "no map: preprocess/manifest.json names it"
        self.coarse = CO.Coarse({**cfg, **mdl, "map": self.map}, dev, log)
        dem_dir = None
        if dem_path is None:
            log(f"ERROR {dem_error}: DEM OFF, heights stay above take-off")
        else:
            dem_dir = str(dem_path)
            log(f"DEM {dem_path} (map coverage {dem_report.get('coverage_map', '?')}, {dem_report.get('min_m', '?')} .. {dem_report.get('max_m', '?')} m)")
        self.fine = FN.make(str(pre / "fine"), mdl["s250"], mdl["minima_repo"], cfg["fine_over"], cfg, dem_dir=dem_dir, log=log)
        self.scratch = self.fine.tmp
        from nadirx import speed_v2
        self.speed_v2 = speed_v2.install(self, log)

    def warm(self):
        t = time.time()
        try:
            self.coarse.warm()
        except Exception as e:
            self.log(f"warm-up skipped a step: {type(e).__name__}: {e}")
        torch.cuda.synchronize() if self.dev == "cuda" else None
        self.log(f"warm-up {time.time() - t:.1f} s")

    def run(self, row, remaining, send):
        t0 = time.time()
        if self.dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cfg = self.cfg
        m = FR.parse(row)
        img = os.path.join(cfg["images"], m["filename"])
        key = m["filename"]
        sc = self.coarse.scene
        x, y = sc.to_map([m["lat_sc"]], [m["lon_sc"]])
        px, py = float(x[0]), float(y[0])
        if not hasattr(self, "_wmm"):
            from pygeomag import GeoMag
            self._wmm = GeoMag(coefficients_file=os.path.join("wmm", "WMM_2025.COF"))
        la_d, lo_d = sc.to_ll(px, py)
        dec = self._wmm.calculate(glat=la_d, glon=lo_d, alt=0.2, time=2025.0, allow_date_outside_lifespan=True).d
        m = dict(m, yaw=(float(m["yaw"]) + dec) % 360.0)
        f = FR.coarse_frame(m, img, self.map, key)
        ef = int(cfg["early_fine"])
        pf_on = []
        self.fine.prefetch_end()

        def on_tokens(sweep):
            if not sweep:
                return

            def make_rec(m=m, img=img):
                return FR.fine_record(m, img, self.scratch)
            self.fine.cache_frame(f"{key}|None")
            pf_on.append(True)
            self.fine.prefetch(make_rec, sc.to_ll_many([sweep[0]])[0], ef, bool(cfg["early_fine_stream"]))
        c = self.coarse.locate(f, px, py, on_tokens)
        q1_ll = sc.to_ll_many(c["q1"])
        guess = q1_ll[0] if q1_ll else None
        guard_ok = c["info_frac"] >= float(cfg["flat_min_frac"])
        z = c["z_sweep"]
        if guess and guard_ok and z is not None and z >= float(cfg["last_answer_z"]):
            coarse_dec = decision("match", guess, cfg["coarse_conf"], "last_answer")
        else:
            coarse_dec = decision("no_match", guess, None, "coarse_guess" if guard_ok else "flat_guard")
        send(coarse_dec)
        if not pf_on:
            self.fine.cache_frame(f"{key}|None")
        dbg = dict(coarse=dict(r1_ll=guess, z_sweep=z, z_reported=c.get("z_reported"), info_frac=c.get("info_frac"), level=c.get("level"),
                               rep_levels=c.get("rep_levels"), side=c.get("side"), t=c["t"], q1=c["q1"], hyp=c.get("hyp"),
                               sweep=xy(c.get("sweep")), reported=xy(c.get("reported")), lists={k: xy(v) for k, v in (c.get("lists") or {}).items()},
                               z={k[2:]: float(v) for k, v in c.items() if k.startswith("z_") and v is not None},
                               **{k: c[k] for k in ("desc_error", "cfog_error") if c.get(k)}), t_coarse=time.time() - t0)
        final = coarse_dec
        if q1_ll and remaining() > 0.5:
            rec = self.fine.prefetch_rec() if pf_on else None
            if rec is None:
                rec = FR.fine_record(m, img, self.scratch)

            def emit(v):
                if isinstance(v, dict) and v.get("status") == "matched":
                    send(decision("match", (v["latitude"], v["longitude"]), min(float(v.get("confidence") or 0) / 100.0, 1.0), "fine_proposal"))
            t1 = time.time()
            out = self.fine.run(rec, q1_ll, remaining, emit)
            dbg["t_fine"] = time.time() - t1
            fd = out.get("debug") or {}
            dbg["fine"] = dict(status=out.get("status"), answer=fd.get("answer"), stage_reached=fd.get("stage_reached"), revoked=fd.get("revoked"),
                               kept_proposal=out.get("kept_proposal", False), oom=fd.get("oom"),
                               **{k: fd[k] for k in ("candidates", "candidates_matched", "ambiguous_far", "verify_mid", "verify_late", "two_pass", "stages") if k in fd})
            if out.get("status") == "matched":
                final = decision("match", (out["latitude"], out["longitude"]), min(float(out.get("confidence") or 0) / 100.0, 1.0), "fine")
            elif fd.get("ambiguous_far") is not None and final["status"] == "match":
                if veto_withdraws(cfg, z):
                    final = decision("no_match", guess, None, "veto_coarse")
                else:
                    dbg["veto_kept_coarse"] = fd.get("ambiguous_far")
            send(final)
        if pf_on:
            dbg["early_fine"] = self.fine.prefetch_end()
        if c.get("early_fine_err"):
            dbg["early_fine_err"] = c["early_fine_err"]
        if getattr(self, "speed_v2_failed", None):
            dbg["speed_v2_failed"] = self.speed_v2_failed
        dbg["t_total"] = time.time() - t0
        if self.dev == "cuda":
            dbg["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        return final, dbg
