"""23 Nov: image_tilt_dem_select (default off): use the 3D (DEM) tilt solve only when its reprojection rms <= the planar solve's; else fall back to the planar
path. The planar path also records the tilt variance (for image_tilt_weight_frame)."""
import sys
p = sys.argv[1]; s = open(p).read()
a = '''                if ok3:
                    try:  # 23 Nov: the frame's own tilt variance'''
assert s.count(a) == 1
s = s.replace(a, '''                if ok3 and self.cfg.get("image_tilt_dem_select"):  # 23 Nov: does the DEM explain the image better than a plane?
                    try:
                        pr3_, _ = cv2.projectPoints(obj, rv3, tv3, rq.K, None); rms3_ = float(np.sqrt(np.mean(np.sum((pr3_.reshape(-1, 2) - img) ** 2, 1))))
                        objp_ = obj.copy(); objp_[:, 2] = 0.0; rmsp_ = None
                        okp_, rvsp_, tvsp_, _ = cv2.solvePnPGeneric(objp_, img, rq.K, None, flags=cv2.SOLVEPNP_IPPE)
                        for rv_, tv_ in zip(rvsp_ or [], tvsp_ or []):
                            if (-cv2.Rodrigues(rv_)[0].T @ tv_.ravel())[2] >= 0: continue
                            rv2_, tv2_ = cv2.solvePnPRefineLM(objp_, img, rq.K, None, rv_.copy(), tv_.copy()); prp_, _ = cv2.projectPoints(objp_, rv2_, tv2_, rq.K, None)
                            r_ = float(np.sqrt(np.mean(np.sum((prp_.reshape(-1, 2) - img) ** 2, 1)))); rmsp_ = r_ if rmsp_ is None else min(rmsp_, r_)
                        self._hnote["tilt_rms3"] = round(rms3_, 3); self._hnote["tilt_rmsp"] = None if rmsp_ is None else round(rmsp_, 3)
                        if rmsp_ is not None and rmsp_ < rms3_:
                            ok3 = False; obj[:, 2] = 0.0; self._hnote["tilt_dem_rejected"] = True   # the plane explains the image better: planar path below
                    except Exception:
                        pass
''' + a)
b = '''        if bestp is None:
            return None
        d = np.degrees(cv2.Rodrigues(rq.R.T @ bestp[1].T)[0].ravel())'''
assert s.count(b) == 1
s = s.replace(b, '''        if bestp is None:
            return None
        if self.cfg.get("image_tilt_dem_select"):  # 23 Nov: tilt variance of the planar solve too (image_tilt_weight_frame)
            try:
                pr_, J_ = cv2.projectPoints(obj, bestp[2], bestp[3], rq.K, None); r_ = img - pr_.reshape(-1, 2)
                s2_ = float((r_ ** 2).sum() / max(2 * len(img) - 6, 1)); C_ = s2_ * np.linalg.inv(J_[:, :6].T @ J_[:, :6])
                self._hnote["tilt_var"] = float(np.degrees(np.sqrt(max(C_[0, 0] + C_[1, 1], 0))) ** 2 / 2)
            except Exception:
                pass
        d = np.degrees(cv2.Rodrigues(rq.R.T @ bestp[1].T)[0].ravel())''')
c = "                bestp = (rep, cv2.Rodrigues(rv2)[0])"
assert s.count(c) == 1
s = s.replace(c, "                bestp = (rep, cv2.Rodrigues(rv2)[0], rv2, tv2)")
open(p, "w").write(s); print("patched")
