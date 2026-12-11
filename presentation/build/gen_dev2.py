"""dev2 visuals for the deck, from the real dev2 frames and the dev2 Cartosat-3 fine copy (0.5 m).

Frames are undistorted with their own coefficients and warped straight down / north up
at 0.5 m per pixel (tilt ignored). For display, the warped frame is placed on the map at
its ground-truth position, refined by a small gradient correlation search (translation and
heading convention) so the overlay lines up.
"""
import csv, json, math, os, sys
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from osgeo import gdal, osr
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

D = "/tmp/claude-1000/-home-obliviontrek-Desktop-Nadir/9a2ac247-2426-4a36-8349-34dba6e8b316/scratchpad/dev2"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
rows = {r["filename"][:8]: r for r in csv.DictReader(open(f"{D}/metadata.csv"))}
ds = gdal.Open(f"{D}/ref.tif")
gt = ds.GetGeoTransform()
band = ds.GetRasterBand(1)
srs = osr.SpatialReference(); srs.ImportFromEPSG(32642)
wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
to_utm = osr.CoordinateTransformation(wgs, srs)
INF = cm.get_cmap("inferno")


def utm(lat, lon):
    x, y, _ = to_utm.TransformPoint(lon, lat)
    return x, y


def map_crop(lat, lon, half_px, step=1):
    """Grey map crop centred on (lat, lon); half_px in 0.5 m pixels, optional decimation."""
    x, y = utm(lat, lon)
    col = (x - gt[0]) / gt[1]
    row = (y - gt[3]) / gt[5]
    c0, r0 = int(round(col - half_px)), int(round(row - half_px))
    n = 2 * half_px
    out = n // step
    W, H = ds.RasterXSize, ds.RasterYSize
    x0, y0 = max(c0, 0), max(r0, 0)
    x1, y1 = min(c0 + n, W), min(r0 + n, H)
    a = np.zeros((out, out))
    bw, bh = (x1 - x0) // step, (y1 - y0) // step
    part = band.ReadAsArray(x0, y0, bw * step, bh * step, buf_xsize=bw, buf_ysize=bh).astype(float)
    ox, oy = (x0 - c0) // step, (y0 - r0) // step
    a[oy:oy + bh, ox:ox + bw] = part
    return a


def frame16(key):
    r = rows[key]
    im = np.asarray(Image.open(f"{D}/images/{r['filename']}")).astype(float)
    return im, r


def stretch(a, valid=None):
    v = a[valid] if valid is not None else a[a > 0]
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def nadir_warp(key, gsd=0.5, yaw_sign=1, yaw_off=0.0, half=None):
    im, r = frame16(key)
    h = float(r["alt"])
    fx, fy, cx, cy = (float(r[k]) for k in ("cam_fx", "cam_fy", "cam_cx", "cam_cy"))
    k1, k2, k3, p1, p2 = (float(r[k]) for k in ("cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"))
    th = math.radians(yaw_sign * float(r["yaw"]) + yaw_off)
    foot = 1.15 * h * math.hypot(320 / fx, 256 / fy) / 2
    if half is None:
        half = int(foot / gsd)
    yy, xx = np.mgrid[-half:half, -half:half].astype(float)
    E, N = xx * gsd, -yy * gsd
    right = E * math.cos(th) - N * math.sin(th)
    fwd = E * math.sin(th) + N * math.cos(th)
    xu, yu = right / h, -fwd / h
    r2 = xu ** 2 + yu ** 2
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xu * rad + 2 * p1 * xu * yu + p2 * (r2 + 2 * xu ** 2)
    yd = yu * rad + p1 * (r2 + 2 * yu ** 2) + 2 * p2 * xu * yu
    u, v = xd * fx + cx, yd * fy + cy
    valid = (u >= 0) & (u <= 319) & (v >= 0) & (v <= 255)
    w = ndimage.map_coordinates(im, [v, u], order=1, mode="constant", cval=0)
    return w, valid


def grad(a):
    a = ndimage.gaussian_filter(a, 1.5)
    gx = ndimage.sobel(a, 1); gy = ndimage.sobel(a, 0)
    return np.hypot(gx, gy)


def align(key, ys=1, yo=180):
    """Translation that best aligns the nadir warp with the map at the truth (heading convention fixed)."""
    from scipy.signal import fftconvolve
    r = rows[key]; h = float(r["alt"]); search = int(h * math.tan(math.radians(8)) / 0.5) + 20
    w, valid = nadir_warp(key, yaw_sign=ys, yaw_off=yo); half = w.shape[0] // 2
    m = map_crop(float(r["lat_gtruth"]), float(r["lon_gtruth"]), half + search)
    tq = grad(stretch(w, valid) * valid); tq[~ndimage.binary_erosion(valid, iterations=4)] = 0
    tm = grad(m / 255.0); tq = (tq - tq[valid].mean()) * valid; mask = valid.astype(float)
    num = fftconvolve(tm, tq[::-1, ::-1], mode="valid"); s1 = fftconvolve(tm, mask[::-1, ::-1], mode="valid"); s2 = fftconvolve(tm ** 2, mask[::-1, ::-1], mode="valid")
    den = np.sqrt(np.maximum(s2 - s1 ** 2 / mask.sum(), 1e-9)) * np.sqrt((tq ** 2).sum()); ncc = num / den
    iy, ix = np.unravel_index(np.argmax(ncc), ncc.shape); z = (ncc[iy, ix] - ncc.mean()) / ncc.std()
    return z, ys, yo, ix - search, iy - search, ncc[iy, ix]


def inferno_rgba(a, valid, alpha=255):
    n = stretch(a, valid)
    rgb = (INF(n)[..., :3] * 255).astype(np.uint8)
    al = np.where(valid, alpha, 0).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, al]), "RGBA")


def grey_rgb(a, tint=(0.80, 0.86, 0.94)):
    lo, hi = np.percentile(a[a > 0], [1, 99.5]) if (a > 0).any() else (0, 255)
    n = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return Image.fromarray(np.dstack([n * tint[0], n * tint[1], n * tint[2]]).astype(np.uint8), "RGB")


def save(img, name):
    img.save(os.path.join(OUT, name), optimize=True)
    print("wrote", name, img.size)


def overlay(key, ctx_half, name, size=None, glow=True, crop=None):
    z, ys, yo, dx, dy, sc = align(key)
    print(key, "align z=%.1f ncc=%.3f sign=%d off=%d dx=%d dy=%d" % (z, sc, ys, yo, dx, dy))
    r = rows[key]
    w, valid = nadir_warp(key, yaw_sign=ys, yaw_off=yo)
    th = inferno_rgba(w, valid)
    m = map_crop(float(r["lat_gtruth"]), float(r["lon_gtruth"]), ctx_half)
    base = grey_rgb(m).convert("RGBA")
    half = w.shape[0] // 2
    ox, oy = ctx_half - half + dx, ctx_half - half + dy
    if glow:
        a = th.split()[3].filter(ImageFilter.GaussianBlur(26))
        gl = Image.new("RGBA", th.size, (255, 122, 26, 0)); gl.putalpha(a.point(lambda p: int(p * 0.8)))
        layer = Image.new("RGBA", base.size, (0, 0, 0, 0)); layer.paste(gl, (ox, oy), gl)
        base = Image.alpha_composite(base, layer)
    base.paste(th, (ox, oy), th)
    img = base.convert("RGB")
    if crop:
        img = img.crop(crop)
    if size:
        img = img.resize(size, Image.LANCZOS)
    save(img, name)
    return (z, ys, yo, dx, dy)


if __name__ == "__main__" and os.environ.get("ONLY") == "hero":
    hk = "faa046b1"; ctx = 1800
    overlay(hk, ctx, "d2_hero_full.png", glow=True)
    full = Image.open(os.path.join(OUT, "d2_hero_full.png")); W = full.size[0]
    save(full.crop((W // 2 - 1300, W // 2 - 1609, W // 2 + 1300, W // 2 + 1609)).resize((840, 1040), Image.LANCZOS), "d2_hero.png")
    save(full.crop((0, W // 2 - 1013, W, W // 2 + 1013)).resize((1200, 676), Image.LANCZOS), "d2_hero_wide.png")
    sys.exit()
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "probe":
        for k in sys.argv[2:]:
            print(k, rows[k]["alt"], align(k))
        sys.exit()
    # ---- hero: a dev2 frame at its true position on the dev2 map
    hk = os.environ.get("HERO", "faa046b1")
    ctx = 1800
    overlay(hk, ctx, "d2_hero_full.png", glow=True)
    full = Image.open(os.path.join(OUT, "d2_hero_full.png"))
    W = full.size[0]
    save(full.crop((W // 2 - 1300, W // 2 - 1609, W // 2 + 1300, W // 2 + 1609)).resize((840, 1040), Image.LANCZOS), "d2_hero.png")
    save(full.crop((0, W // 2 - 1013, W, W // 2 + 1013)).resize((1200, 676), Image.LANCZOS), "d2_hero_wide.png")
    # ---- task: raw dev2 frame and the 5 km disc around its search centre
    tk = "7332d21a"
    im, r = frame16(tk)
    v = im > 0
    th = inferno_rgba(im, v)
    save(Image.alpha_composite(Image.new("RGBA", th.size, (10, 11, 14, 255)), th).convert("RGB").resize((640, 512), Image.LANCZOS), "d2_raw.png")
    def inside(rr_, half_px=10000):
        x, y = utm(float(rr_["lat_sc"]), float(rr_["lon_sc"]))
        c, ro = (x - gt[0]) / gt[1], (y - gt[3]) / gt[5]
        return c - half_px >= 0 and ro - half_px >= 0 and c + half_px <= ds.RasterXSize and ro + half_px <= ds.RasterYSize
    dr = r if inside(r) else next(x for x in rows.values() if inside(x))
    print("disc frame", dr["filename"][:8])
    disc = map_crop(float(dr["lat_sc"]), float(dr["lon_sc"]), 10000, step=10)  # 10 km square at 5 m/px
    save(grey_rgb(disc).resize((1200, 1200), Image.LANCZOS), "d2_disc.png")
    # ---- running example: nadir warp of 7332d21a (token-search style)
    z, ys, yo, dx, dy, sc = align(tk)
    print(tk, "align", z, ys, yo, dx, dy, sc)
    w, valid = nadir_warp(tk, yaw_sign=ys, yaw_off=yo)
    th = inferno_rgba(w, valid)
    save(Image.alpha_composite(Image.new("RGBA", th.size, (20, 22, 27, 255)), th).convert("RGB").resize((700, 700), Image.LANCZOS), "d2_warp.png")
    json.dump({"7332d21a": {"yaw_sign": ys, "yaw_off": yo, "dx": int(dx), "dy": int(dy), "z": float(z)}}, open(os.path.join(OUT, "d2_align.json"), "w"))
    # ---- 18 versions of 7332d21a
    h0 = w.shape[0] // 2; s0 = int(h0 * 0.5)
    base = w[h0 - s0:h0 + s0, h0 - s0:h0 + s0].copy(); valid = valid[h0 - s0:h0 + s0, h0 - s0:h0 + s0]
    cells = []
    for inv in (False, True):
        for s in (0.93, 1.0, 1.07):
            for yaw in (-10, 0, 10):
                a = ndimage.rotate(base, yaw, reshape=False, order=1)
                vv = ndimage.rotate(valid.astype(float), yaw, reshape=False, order=0) > 0.5
                a = ndimage.zoom(a, s, order=1); vv = ndimage.zoom(vv.astype(float), s, order=0) > 0.5
                n = stretch(a, vv)
                if inv: n = 1 - n
                rgb = (INF(n)[..., :3] * 255).astype(np.uint8); rgb[~vv] = (20, 22, 27)
                c = Image.fromarray(rgb)
                cw = 300
                c = c.resize((int(cw * s), int(cw * s)))
                cell = Image.new("RGB", (330, 330), (20, 22, 27)); cell.paste(c, ((330 - c.size[0]) // 2, (330 - c.size[1]) // 2))
                cells.append(cell)
    grid = Image.new("RGB", (6 * 330 + 5 * 16, 3 * 330 + 2 * 16), (10, 11, 14))
    for i, c in enumerate(cells):
        inv = i // 9; rr = (i % 9) // 3; col = (i % 3) + 3 * inv
        grid.paste(c, (col * 346, rr * 346))
    save(grid, "d2_versions18.png")
    # ---- CFOG on a dev2 frame and the map under it (same alignment)
    ck = os.environ.get("CFOGK", "77004475")
    z, ys, yo, dx, dy, sc = align(ck)
    print(ck, "cfog align", z, dx, dy)
    w, valid = nadir_warp(ck, yaw_sign=ys, yaw_off=yo)
    half = w.shape[0] // 2
    rr = rows[ck]
    P = 400
    m = map_crop(float(rr["lat_gtruth"]), float(rr["lon_gtruth"]), half + P)
    m = m[P + dy:P + dy + 2 * half, P + dx:P + dx + 2 * half]
    s = int(half * 0.5)
    sl = (slice(half - s, half + s), slice(half - s, half + s))
    tq = stretch(w, valid)[sl]; tmq = m[sl] / 255.0
    f = 0.5 / (float(rr["alt"]) / float(rr["cam_fx"]))  # read both at the frame's own GSD, as CFOG does
    tq = ndimage.zoom(tq, f, order=1); tmq = ndimage.zoom(tmq, f, order=1)

    def cf(a, k, pre=0.7):
        a = ndimage.gaussian_filter(a, pre)
        gx = ndimage.sobel(a, 1); gy = ndimage.sobel(a, 0)
        t = math.radians(20 * k)
        return ndimage.gaussian_filter(np.abs(gx * math.cos(t) + gy * math.sin(t)), 1.0)
    for lab, src, cmap in (("th", tq, cm.get_cmap("inferno")), ("map", tmq, cm.get_cmap("bone"))):
        im0 = (INF(src)[..., :3] * 255).astype(np.uint8) if lab == "th" else (np.dstack([src] * 3) * 255).astype(np.uint8)
        save(Image.fromarray(im0).resize((360, 360), Image.LANCZOS), f"d2_cfog_{lab}_src.png")
        for k in (0, 3, 6):
            c = cf(src, k, 1.4 if lab == "th" else 0.7); n = np.clip(c / np.percentile(c, 99.0), 0, 1) ** 0.8
            save(Image.fromarray((cmap(n)[..., :3] * 255).astype(np.uint8)).resize((360, 360), Image.LANCZOS), f"d2_cfog_{lab}_{k*20}.png")
    print("done")
