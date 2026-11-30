"""Dense full-frame camera pose from the RAW thermal frame against the map (audit 19 Nov, pose P3). Diagnosis tool, CPU, offline.
- Camera: the CSV intrinsics fx, fy, cx, cy and distortion k1, k2, p1, p2, k3 (cv2 model) on the raw 320 x 256 frame; EVERY raw pixel (half resolution grid, corners included).
- Pose: camera->NED rotation R and camera centre C over the ground plane z = 0 (flat dev2; a DEM version is item 4). Start: the IMU attitude (dumped rectifier R, i.e. the
  CSV attitude in the engine's convention) and the engine's ray answer (from the dumped H) at the given height.
- Similarity: the map (0.5 m Cartosat working copy) is rendered into the raw camera view for a pose (ray -> ground -> bilinear map sample, map pre-blurred to the frame's gsd);
  both images -> CFOG-style descriptors (9 oriented |gradient| channels, Gaussian-pooled, per-pixel L2 normalised: contrast-sign invariant, thermal vs optical); residual = difference.
- Solver: Levenberg-Marquardt on 6 parameters (3 camera-axis rotations, 3 position), numeric Jacobian, coarse-to-fine pooling (sigma 3 then 1.5 px).
Outputs per frame: refined R, C, the CSV->image rotation in camera axes (x / y = tilt, z = about the axis), cost, iterations, valid pixels.
Usage: python pose_dense.py OUT.jsonl [N_MAX] [NAME_FILTER_FILE]"""
import csv, glob, json, math, os, sys, time
import cv2, numpy as np
ENG = "/home/obliviontrek/Desktop/Nadir-audit/current_best/engine"
sys.path[:0] = [ENG, f"{ENG}/fine_bs"]
from nadir.thermal import ThermalMap
DUMP = "/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag/dump_pnp"
IMGS = "/home/obliviontrek/Desktop/Ideaforge/final-audit-2026-11-19/local/sets/images"
MAP = ThermalMap("/home/obliviontrek/Desktop/Ideaforge/final-audit-2026-11-19/local/eval/maps/newdev/pre/fine", "newdev")
M = {r["filename"].rsplit(".", 1)[0]: r for r in csv.DictReader(open("/home/obliviontrek/Desktop/newdev_2026-11-18/meta/metadata.csv"))}
NOR = 9
def cfog(img, s1):
    g = cv2.GaussianBlur(np.ascontiguousarray(img, np.float32), (0, 0), 0.7)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    ch = [cv2.GaussianBlur(np.abs(gx * math.cos(k * math.pi / NOR) + gy * math.sin(k * math.pi / NOR)), (0, 0), s1) for k in range(NOR)]
    D = np.stack(ch, -1); return D / (np.linalg.norm(D, axis=-1, keepdims=True) + 1e-3)
def rotc(a):
    return cv2.Rodrigues(np.radians(np.asarray(a, float)))[0]
class Frame:
    def __init__(self, name):
        z = np.load(f"{DUMP}/{name}.npz"); m = M[name]; self.name, self.m = name, m
        self.R0 = z["R"]; self.h = float(z["h"]); H = z["H"]; tile = json.loads(str(z["tile"])); th, tw = z["shape"]
        gp = H @ np.r_[z["centre"], 1.0]; gx, gy = gp[0] / gp[2], gp[1] / gp[2]
        self.glat = tile["lat_max"] - gy / th * (tile["lat_max"] - tile["lat_min"]); self.glon = tile["lon_min"] + gx / tw * (tile["lon_max"] - tile["lon_min"])
        ax = z["axis_ne"]; self.C0 = np.array([-ax[0], -ax[1], -self.h])  # camera centre in the local NED frame at the matched centre ground point
        self.K = np.array([[float(m["cam_fx"]), 0, float(m["cam_cx"])], [0, float(m["cam_fy"]), float(m["cam_cy"])], [0, 0, 1.0]])
        self.dist = np.array([float(m[k] or 0) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
        raw = cv2.imread(f"{IMGS}/{name}.png", cv2.IMREAD_UNCHANGED).astype(np.float32)
        lo, hi = np.percentile(raw, (1, 99)); raw = np.clip((raw - lo) / max(hi - lo, 1e-3), 0, 1)
        self.img = cv2.resize(raw, (160, 128), interpolation=cv2.INTER_AREA)
        u, v = np.meshgrid(np.arange(160) * 2 + 0.5, np.arange(128) * 2 + 0.5)
        xy = cv2.undistortPoints(np.c_[u.ravel(), v.ravel()].reshape(-1, 1, 2).astype(np.float64), self.K, self.dist).reshape(-1, 2)
        self.rays = np.c_[xy, np.ones(len(xy))]  # camera frame (x right, y down, z forward)
        rmax = float(os.environ.get("DENSE_RMAX", "0"))  # optional: use only pixels within this field radius (tan of the field angle; 0 = all) -> distortion-model test
        self.fieldmask = (np.hypot(xy[:, 0], xy[:, 1]) <= rmax).reshape(128, 160) if rmax > 0 else np.ones((128, 160), bool)
        self.gsd_img = self.h / self.K[0, 0] * 2  # metres per half-res pixel at nadir
        self.mg = max(0.5, self.gsd_img / 2)
        half = self.h * 1.6 + np.hypot(*ax) + 50
        crop = MAP.crop(self.glat, self.glon, 2 * half, 2 * half, self.mg)
        g = (crop if crop.ndim == 2 else crop.mean(-1)).astype(np.float32) / 255.0
        self.mvalid = (g > 0).astype(np.float32)
        self.map = cv2.GaussianBlur(g, (0, 0), max(0.5, 0.5 * self.gsd_img / self.mg)); self.mW = g.shape[1]; self.mH = g.shape[0]
    def render(self, p):
        R = self.R0 @ rotc(p[:3]); C = self.C0 + np.asarray(p[3:], float)
        d = self.rays @ R.T
        ok = d[:, 2] > 1e-3
        t = np.where(ok, -C[2] / np.where(ok, d[:, 2], 1), 0)
        n = C[0] + t * d[:, 0]; e = C[1] + t * d[:, 1]
        col = (self.mW / 2 + e / self.mg - 0.5).astype(np.float32).reshape(128, 160); row = (self.mH / 2 - n / self.mg - 0.5).astype(np.float32).reshape(128, 160)
        img = cv2.remap(self.map, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        val = cv2.remap(self.mvalid, col, row, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * ok.reshape(128, 160)
        return img, (val > 0.5) & self.fieldmask
def solve(fr, levels=(3.0, 1.5), iters=25):
    p = np.zeros(6); log = []
    step = np.array([0.03, 0.03, 0.03, 0.03 * fr.gsd_img, 0.03 * fr.gsd_img, 0.03 * fr.gsd_img])
    for s1 in levels:
        DT = cfog(fr.img, s1); lam = 1e-2
        def resid(p, mask=None):
            im, val = fr.render(p); DM = cfog(im, s1)
            v = val if mask is None else mask
            v = cv2.erode(v.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) if mask is None else v
            return (DT - DM)[v].ravel(), v
        r0, mask = resid(p); cost = float(r0 @ r0) / max(len(r0), 1)
        for it in range(iters):
            J = np.stack([(resid(p + step * np.eye(6)[i], mask)[0] - resid(p - step * np.eye(6)[i], mask)[0]) / (2 * step[i]) for i in range(6)], 1)
            g = J.T @ r0; A = J.T @ J
            improved = False
            for _ in range(6):
                dp = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
                r1, _ = resid(p + dp, mask); c1 = float(r1 @ r1) / max(len(r1), 1)
                if c1 < cost:
                    p, r0, cost, lam, improved = p + dp, r1, c1, lam * 0.3, True; break
                lam *= 10
            if not improved or np.all(np.abs(dp) < step * 0.05): break
            r0, mask = resid(p)
            cost = float(r0 @ r0) / max(len(r0), 1)
        log.append(dict(s1=s1, cost=round(cost, 5), it=it + 1, npx=int(mask.sum())))
    return p, log
if __name__ == "__main__":
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{DUMP}/*.npz"))
    if len(sys.argv) > 3: keep = set(l.strip() for l in open(sys.argv[3]) if l.strip()); names = [n for n in names if n in keep]
    nmax = int(sys.argv[2]) if len(sys.argv) > 2 else len(names)
    done = set()
    if os.path.exists(sys.argv[1]): done = {json.loads(l)["name"] for l in open(sys.argv[1])}
    with open(sys.argv[1], "a") as fo:
        for name in names[:nmax]:
            if name in done or name not in M: continue
            t0 = time.time()
            try:
                fr = Frame(name); p, log = solve(fr)
            except Exception as ex:
                fo.write(json.dumps(dict(name=name, error=repr(ex)[:200])) + "\n"); fo.flush(); continue
            R = fr.R0 @ rotc(p[:3]); C = fr.C0 + p[3:]
            lat = fr.glat + C[0] / 111320.0; lon = fr.glon + C[1] / (111320.0 * math.cos(math.radians(fr.glat)))
            tl, tn = float(fr.m["lat_gtruth"]), float(fr.m["lon_gtruth"])
            err = math.hypot((lat - tl) * 111320.0, (lon - tn) * 111320.0 * math.cos(math.radians(tl)))
            err0 = math.hypot((fr.glat + fr.C0[0] / 111320.0 - tl) * 111320.0, (fr.glon + fr.C0[1] / (111320.0 * math.cos(math.radians(fr.glat))) - tn) * 111320.0 * math.cos(math.radians(tl)))
            fo.write(json.dumps(dict(name=name, h=fr.h, p=p.tolist(), rot_cam_deg=p[:3].tolist(), C=C.tolist(), lat=lat, lon=lon, err_pose=err, err_ray=err0, log=log, s=round(time.time() - t0, 2))) + "\n"); fo.flush()
