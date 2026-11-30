import sys
p = sys.argv[1]; s = open(p).read()
anchor = '''        rq = best["rq"] if best.get("rq") is not None else self._rq  # a verify answer carries the rectifier of ITS gsd (a gsd-retry candidate is verified after the engine went back to the primary gsd)
'''
assert s.count(anchor) == 1
add = anchor + '''        if final and os.environ.get("NADIR_DUMP_DIR"):  # 23 Nov audit (research only, answers unchanged): everything the image-tilt PnP uses, as the 18 Nov pnpdiag dumps
            try:
                th_, tw_ = best["shape"][:2]; t_ = best["tile"]
                g_ = ((t_["lat_max"] - t_["lat_min"]) * 111320.0 / th_) if self.dem is not None else (best.get("g") or self._g or self.cfg["crop_gsd"])
                cr_ = best.get("gray")
                np.savez_compressed(os.path.join(os.environ["NADIR_DUMP_DIR"], str(rec.get("name")) + ".npz"), inlier_pts=np.asarray(best["res"].get("inlier_pts", []), float).reshape(-1, 4),
                                    H=np.asarray(best["res"]["H"], float), K=np.asarray(rq.K, float), R=np.asarray(rq.R, float), h=float(rq.h), centre=np.asarray(rq.centre, float), axis_ne=np.asarray(rq.axis_ne, float),
                                    meta=json.dumps(rq.meta, default=float), tile=json.dumps(t_, default=float), shape=np.array(best["shape"][:2]), g=float(g_), rect=np.asarray(rq.image),
                                    crop=np.zeros((0, 0)) if cr_ is None else np.asarray(cr_), stage=str(best.get("stage")), inl=int(best.get("inl") or 0),
                                    att=json.dumps(rec.get("attitude_deg"), default=float), cam=json.dumps(rec.get("camera"), default=float))
            except Exception as exc:  # a diagnostic must never cost an answer
                self._hnote["dump_error"] = type(exc).__name__
'''
s = s.replace(anchor, add)
if "\nimport os" not in s and "import json, os" not in s and ", os" not in s.split("\n", 30)[0:30].__str__():
    s = "import os\n" + s
open(p, "w").write(s); print("patched")
