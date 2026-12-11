"""Generate raster assets for the 5709 end-term deck.

Every image is built from real data on this laptop:
  - Thermal-UAV held-out queries (north-up, 0.5 m/px) and their 256 m map tiles
  - the dev2 7332d21a panels in docs/images/loftr_real_7332.png
  - the Grand Blanco GLO-30 panel in docs/images/dem_grandblanco.png
Backgrounds are procedural.
"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageOps
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

ROOT = "/home/obliviontrek/Desktop/Nadir"
IR = f"{ROOT}/data/ir_heldout_gsd0p5"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
os.makedirs(OUT, exist_ok=True)

W, H = 1920, 1080
BG = np.array([10, 11, 14], float)
INFERNO = cm.get_cmap("inferno")


def save(img, name):
    p = os.path.join(OUT, name)
    img.save(p, optimize=True)
    print("wrote", name, img.size)


# ---------------------------------------------------------------- backgrounds
def glow_bg(name, centers, dots=True, strength=1.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    img = np.tile(BG, (H, W, 1))
    for (cx, cy, r, col, a) in centers:
        d = np.sqrt((xx - cx * W) ** 2 + (yy - cy * H) ** 2) / (r * W)
        g = np.exp(-d ** 2 * 2.2) * a * strength
        img += g[..., None] * (np.array(col, float) - BG)
    if dots:
        step = 48
        m = ((xx.astype(int) % step) < 2) & ((yy.astype(int) % step) < 2)
        img[m] += 9
    img += np.random.default_rng(0).uniform(-1.6, 1.6, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    save(Image.fromarray(img), name); Image.fromarray(img).save(os.path.join(OUT, name.replace(".png", ".jpg")), quality=88)


HOT = (255, 122, 26)
VIOLET = (110, 40, 170)
ICE = (120, 190, 230)
glow_bg("bg_content.png", [(1.02, -0.08, 0.42, HOT, 0.16), (1.1, 0.2, 0.5, VIOLET, 0.10)])
glow_bg("bg_content_b.png", [(-0.05, 1.08, 0.45, VIOLET, 0.16), (0.0, 1.1, 0.3, HOT, 0.10)])
glow_bg("bg_section.png", [(0.82, 0.55, 0.42, HOT, 0.34), (0.95, 0.45, 0.65, VIOLET, 0.30),
                           (0.70, 0.75, 0.25, (255, 197, 61), 0.12)])
glow_bg("bg_title.png", [(0.15, 1.1, 0.55, VIOLET, 0.30), (-0.05, 0.9, 0.35, HOT, 0.22)], dots=True)
glow_bg("bg_plain.png", [], dots=True)


# ---------------------------------------------------------------- helpers
def inferno(gray, lo=1, hi=99):
    a = np.asarray(gray, float)
    valid = a > 0
    if valid.any():
        p1, p2 = np.percentile(a[valid], [lo, hi])
    else:
        p1, p2 = 0, 255
    n = np.clip((a - p1) / max(p2 - p1, 1e-6), 0, 1)
    rgb = (INFERNO(n)[..., :3] * 255).astype(np.uint8)
    alpha = np.where(valid, 255, 0).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


def pan(rgb_img):
    """Satellite RGB tile -> panchromatic-looking grey (like Cartosat-3 PAN)."""
    g = ImageOps.grayscale(rgb_img)
    g = ImageOps.autocontrast(g, cutoff=1)
    return g


q = json.load(open(f"{IR}/queries.json"))
t = json.load(open(f"{IR}/tiles.json"))


def mosaic(lat_c, lon_c, half_m):
    """Stitch the 0.5 m/px map tiles around (lat_c, lon_c) into one grey canvas."""
    mlat = 111320.0
    mlon = 111320.0 * math.cos(math.radians(lat_c))
    size = int(2 * half_m / 0.5)
    canvas = Image.new("L", (size, size), 0)
    for k, v in t.items():
        # tile top-left in metres relative to the canvas top-left
        x0 = (v["lon_min"] - lon_c) * mlon + half_m
        y0 = (lat_c - v["lat_max"]) * mlat + half_m
        if x0 > 2 * half_m or y0 > 2 * half_m or x0 < -256 or y0 < -256:
            continue
        im = Image.open(f"{ROOT}/{v['image']}").convert("RGB")
        im = im.resize((512, 512))
        canvas.paste(pan(im), (int(round(x0 / 0.5)), int(round(y0 / 0.5))))
    return canvas


def thermal_query(key):
    g = np.asarray(Image.open(f"{ROOT}/{q[key]['image']}").convert("L"))
    return g


# ---------------------------------------------------------------- hero (title)
key = "ir_1839"
v = q[key]
half = 300.0
mos = mosaic(v["gt_lat"], v["gt_lon"], half)  # 1200 x 1200 px at 0.5 m
g = thermal_query(key)
th = inferno(g)
# place query centred on the truth (query is north-up at 0.5 m/px)
cx = cy = int(half / 0.5)
mos_rgb = Image.merge("RGB", [mos] * 3).convert("RGBA")
# darken map a bit, cool tint
arr = np.asarray(mos_rgb).astype(float)
arr[..., :3] = arr[..., :3] * np.array([0.78, 0.84, 0.92])
mos_rgb = Image.fromarray(arr.astype(np.uint8), "RGBA")
# glow under the thermal patch
glow = Image.new("RGBA", mos_rgb.size, (0, 0, 0, 0))
ga = th.split()[3].filter(ImageFilter.GaussianBlur(28))
glow_layer = Image.new("RGBA", th.size, (255, 122, 26, 0))
glow_layer.putalpha(ga.point(lambda p: int(p * 0.85)))
ox, oy = cx - th.size[0] // 2, cy - th.size[1] // 2
glow.paste(glow_layer, (ox, oy), glow_layer)
mos_rgb = Image.alpha_composite(mos_rgb, glow)
mos_rgb.paste(th, (ox, oy), th)
hero = mos_rgb.convert("RGB")
# crop to 4:5-ish portrait for the right half of the title slide
side = hero.size[0]
crop = hero.crop((side // 2 - 420, side // 2 - 520, side // 2 + 420, side // 2 + 520))
save(crop.resize((840, 1040), Image.LANCZOS), "hero.png")

# a wide version for the closing slide
wide = hero.crop((0, side // 2 - 338, side, side // 2 + 338)).resize((1200, 676), Image.LANCZOS)
save(wide, "hero_wide.png")

# ---------------------------------------------------------------- task: thermal vs map pair
key2 = "ir_1049"
v2 = q[key2]
g2 = thermal_query(key2)
th2 = inferno(g2)
bg2 = Image.new("RGBA", th2.size, (10, 11, 14, 255))
save(Image.alpha_composite(bg2, th2).convert("RGB"), "task_thermal.png")
mos2 = mosaic(v2["gt_lat"], v2["gt_lon"], 300.0)
save(mos2.convert("RGB"), "task_map.png")

# ---------------------------------------------------------------- data: 4 thermal frames
keys = ["ir_0025", "ir_0042", "ir_0270", "ir_0913", "ir_0351", "ir_1053"]
for i, k in enumerate(keys):
    th = inferno(thermal_query(k))
    b = Image.new("RGBA", th.size, (10, 11, 14, 255))
    im = Image.alpha_composite(b, th).convert("RGB")
    # centre-crop square
    s = min(im.size)
    im = im.crop(((im.size[0] - s) // 2, (im.size[1] - s) // 2, (im.size[0] + s) // 2, (im.size[1] + s) // 2))
    save(im.resize((400, 400), Image.LANCZOS), f"tuav_{i}.png")

# ---------------------------------------------------------------- 18 photo versions (real warps of one query)
g = thermal_query("ir_0525").astype(float)
base = Image.fromarray(g.astype(np.uint8))
cells = []
for inv in (False, True):
    for sc in (0.93, 1.0, 1.07):
        for yaw in (-10, 0, 10):
            im = base.rotate(yaw, resample=Image.BILINEAR)
            w0, h0 = im.size
            im = im.resize((int(w0 * sc), int(h0 * sc)), Image.BILINEAR)
            arr = np.asarray(im).astype(float)
            if inv:
                arr = np.where(arr > 0, 255 - arr, 0)
            th = inferno(arr)
            b = Image.new("RGBA", th.size, (20, 22, 27, 255))
            c = Image.alpha_composite(b, th).convert("RGB")
            c = ImageOps.pad(c, (240, 280), color=(20, 22, 27))
            cells.append(c)
grid = Image.new("RGB", (6 * 240 + 5 * 14, 3 * 280 + 2 * 14), (10, 11, 14))
for i, c in enumerate(cells):
    # columns: 3 yaws x 2 polarities ; rows: 3 scales
    inv = i // 9
    r = (i % 9) // 3
    col = (i % 3) + 3 * inv
    grid.paste(c, (col * 254, r * 294))
save(grid, "versions18.png")

# ---------------------------------------------------------------- CFOG channels (real computation)
def cfog(gray, n=9):
    a = np.asarray(gray, float) / 255.0
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.pad(a, 1, mode="edge")
    gx = (pad[1:-1, 2:] - pad[1:-1, :-2]) * 2 + (pad[:-2, 2:] - pad[:-2, :-2]) + (pad[2:, 2:] - pad[2:, :-2])
    gy = (pad[2:, 1:-1] - pad[:-2, 1:-1]) * 2 + (pad[2:, :-2] - pad[:-2, :-2]) + (pad[2:, 2:] - pad[:-2, 2:])
    out = []
    for k in range(n):
        th = math.radians(20 * k)
        f = np.abs(gx * math.cos(th) + gy * math.sin(th))
        f = np.asarray(Image.fromarray((np.clip(f / (f.max() + 1e-6), 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), float)
        out.append(f)
    return out


kq = "ir_0112"
vq = q[kq]
gq = thermal_query(kq)
mq = mosaic(vq["gt_lat"], vq["gt_lon"], gq.shape[0] * 0.25)
mq = np.asarray(mq.resize((gq.shape[1], gq.shape[0])))
valid = gq > 0
for label, src in (("th", gq), ("map", mq)):
    chans = cfog(src)
    for k in (0, 3, 6):
        c = chans[k]
        c = np.where(valid, c, 0)
        n = np.clip(c / (np.percentile(c[valid], 99) + 1e-6), 0, 1)
        cmap = cm.get_cmap("inferno") if label == "th" else cm.get_cmap("bone")
        rgb = (cmap(n)[..., :3] * 255).astype(np.uint8)
        rgb[~valid] = (14, 15, 19)
        im = Image.fromarray(rgb)
        s = min(im.size)
        im = im.crop(((im.size[0] - s) // 2, (im.size[1] - s) // 2, (im.size[0] + s) // 2, (im.size[1] + s) // 2))
        save(im.resize((360, 360), Image.LANCZOS), f"cfog_{label}_{k*20}.png")
    src_im = inferno(gq) if label == "th" else Image.fromarray(np.asarray(src).astype(np.uint8)).convert("RGBA")
    b = Image.new("RGBA", src_im.size, (14, 15, 19, 255))
    im = Image.alpha_composite(b, src_im).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.size[0] - s) // 2, (im.size[1] - s) // 2, (im.size[0] + s) // 2, (im.size[1] + s) // 2))
    save(im.resize((360, 360), Image.LANCZOS), f"cfog_{label}_src.png")

# ---------------------------------------------------------------- dev2 7332d21a panels (real figure)
fig = Image.open(f"{ROOT}/docs/images/loftr_real_7332.png").convert("RGB")
p1 = fig.crop((18, 235, 420, 555))
save(p1.resize((804, 640), Image.LANCZOS), "ex_raw.png")
p2 = fig.crop((534, 196, 930, 596))
save(p2.resize((792, 800), Image.LANCZOS), "ex_warped.png")
p3 = fig.crop((1045, 166, 1581, 624))
save(p3.resize((1072, 916), Image.LANCZOS), "ex_map.png")

# ---------------------------------------------------------------- Grand Blanco DEM panel (real figure)
dem = Image.open(f"{ROOT}/docs/images/dem_grandblanco.png").convert("RGB")
save(dem.crop((90, 143, 571, 474)).resize((962, 662), Image.LANCZOS), "dem_map.png")
print("done")
