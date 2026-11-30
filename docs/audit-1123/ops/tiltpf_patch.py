"""23 Nov: engine switches for the live check (default off = unchanged): image_tilt_dem_nogate, image_tilt_weight_frame."""
import sys
p = sys.argv[1]; s = open(p).read()
a = '''            if gz is not None and self.cfg.get("dem_gate_m") and max(abs(v) for v in gz) < float(self.cfg["dem_gate_m"]):'''
assert s.count(a) == 1
s = s.replace(a, '''            if gz is not None and self.cfg.get("dem_gate_m") and not self.cfg.get("image_tilt_dem_nogate") and max(abs(v) for v in gz) < float(self.cfg["dem_gate_m"]):  # 23 Nov image_tilt_dem_nogate (default off): the tilt PnP keeps the GLO-30 heights whatever the relief''')
b = '''                ok3, rv3, tv3 = cv2.solvePnP(obj, img, rq.K, None, rv0, tv0, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok3:'''
assert s.count(b) == 1
s = s.replace(b, b + '''
                    try:  # 23 Nov: the frame's own tilt variance (deg^2) from the PnP Jacobian, for image_tilt_weight_frame
                        pr_, J_ = cv2.projectPoints(obj, rv3, tv3, rq.K, None); r_ = img - pr_.reshape(-1, 2)
                        s2_ = float((r_ ** 2).sum() / max(2 * len(img) - 6, 1)); C_ = s2_ * np.linalg.inv(J_[:, :6].T @ J_[:, :6])
                        self._hnote["tilt_var"] = float(np.degrees(np.sqrt(max(C_[0, 0] + C_[1, 1], 0))) ** 2 / 2)
                    except Exception:
                        pass''')
c = '''                if d_img is not None and float(np.hypot(*d_img)) <= float(self.cfg.get("image_tilt_max_deg") or 5.0):'''
assert s.count(c) == 1
s = s.replace(c, '''                wf = self.cfg.get("image_tilt_weight_frame")  # 23 Nov (default off): {"bands": [350, 1000, 1500], "s_imu": [...4], "cal": [...4]}: w = s_imu^2 / (s_imu^2 + cal * tilt_var)
                if wf and self._hnote.get("tilt_var") is not None:
                    bi = sum(float(rq.h) >= b_ for b_ in wf["bands"]); si = float(wf["s_imu"][bi]); itw = si * si / (si * si + float(wf["cal"][bi]) * float(self._hnote["tilt_var"]))
                    self._hnote["image_tilt_w"] = round(itw, 3)
''' + c)
open(p, "w").write(s); print("patched")
