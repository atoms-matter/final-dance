"""Motion as code: short animations for the deck, every frame a pure function of t.

  match  dev2 7332d21a, the real LoFTR RANSAC inliers between the query canvas and the
         Cartosat-3 crop (pnpdiag2 dump: q, crop, inlier_pts, H), drawn as connecting lines
  peaks  dev2 7332d21a, the 20 logged token-search peaks on the dev2 map, then a camera
         move onto rank 1 and its four looks (serve log of the main benchmark run)
  land   title: a dev2 frame flies from "as captured" onto its true place on the dev2 map

Each writes <name>.mp4 (H.264, 30 fps) and <name>.png, the final frame (used as poster and
in the PDF).
"""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
from matplotlib import cm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "assets")
FPS = 30
INF = cm.get_cmap("inferno")
HOT = (255, 122, 26); GOLD = (255, 197, 61); ICE = (143, 201, 234); MINT = (95, 211, 166); BG = (10, 11, 14); TXT = (243, 240, 234)
FONT = "/home/obliviontrek/.local/share/fonts/deck5709/JetBrainsMono-Bold.ttf"


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def write_video(name, frame_fn, T, size):
    path = os.path.join(OUT, name + ".mp4")
    n = int(round(T * FPS))
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
                          "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    last = None
    for i in range(n):
        im = frame_fn(i / FPS)
        p.stdin.write(im.convert("RGB").tobytes())
        last = im
    p.stdin.close(); p.wait()
    last.convert("RGB").save(os.path.join(OUT, name + ".png"))
    print("wrote", name, n, "frames")


def colour_q(g, valid):
    v = g[valid]
    lo, hi = np.percentile(v, [1, 99])
    n = np.clip((g - lo) / max(hi - lo, 1), 0, 1)
    rgb = (INF(n)[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = BG
    return Image.fromarray(rgb)


def grey(a, tint=(0.82, 0.88, 0.95)):
    a = a.astype(float)
    lo, hi = np.percentile(a[a > 0], [1, 99.5]) if (a > 0).any() else (0, 255)
    n = np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255
    return Image.fromarray(np.dstack([n * tint[0], n * tint[1], n * tint[2]]).astype(np.uint8))


# =========================================================================== match
def match():
    d = np.load("/home/obliviontrek/Desktop/newdev_2026-11-18/results/pnpdiag2/dump_pnp2/7332d21a773f4518aa02629c67203e68.npz", allow_pickle=True)
    q, valid, crop, H, P = d["q"], d["valid"], d["crop"], d["H"], d["inlier_pts"]
    S = 2  # supersample
    W, Hh = 1920, 900
    # outline: convex hull of valid canvas pixels, mapped by H (computed first to frame the map crop)
    ys, xs = np.nonzero(valid)
    pts = np.c_[xs, ys][:: 7]
    hull = pts[ConvexHull(pts).vertices]
    hq = np.c_[hull, np.ones(len(hull))] @ H.T
    hm = hq[:, :2] / hq[:, 2:]
    sq = (Hh - 40) / q.shape[0]                     # query canvas fills the height
    sm = sq * 0.5 / 0.5263                         # map at the same ground scale (0.5 m vs 0.526 m per px)
    pad = 28
    bx0, by0 = max(int(hm[:, 0].min()) - pad, 0), max(int(hm[:, 1].min()) - pad, 0)
    bx1, by1 = min(int(hm[:, 0].max()) + pad, crop.shape[1]), min(int(hm[:, 1].max()) + pad, crop.shape[0])
    sub = crop[by0:by1, bx0:bx1]
    qx0, qy0 = 30, (Hh - q.shape[0] * sq) / 2
    mx0, my0 = W - 30 - sub.shape[1] * sm, (Hh - sub.shape[0] * sm) / 2
    qi = colour_q(q.astype(float), valid).resize((int(q.shape[1] * sq * S), int(q.shape[0] * sq * S)), Image.LANCZOS)
    mi = grey(sub).resize((int(sub.shape[1] * sm * S), int(sub.shape[0] * sm * S)), Image.LANCZOS)
    # spread-out subset of inliers: one per cell of a 11 x 11 grid on the query side
    cells = {}
    for k, (x, y, u, v) in enumerate(P):
        key = (int(x / q.shape[1] * 11), int(y / q.shape[0] * 11))
        if key not in cells:
            cells[key] = k
    idx = sorted(cells.values(), key=lambda k: (P[k, 0] + P[k, 1]))
    sel = P[idx]
    print("match lines", len(sel), "of", len(P))
    c = np.r_[d["centre"], 1] @ H.T; gpt = c[:2] / c[2]

    def Q(x, y):
        return ((qx0 + x * sq) * S, (qy0 + y * sq) * S)

    def M(u, v):
        return ((mx0 + (u - bx0) * sm) * S, (my0 + (v - by0) * sm) * S)

    def frame(t):
        img = Image.new("RGB", (W * S, Hh * S), BG)
        a = ease(t / 0.6)
        img.paste(Image.blend(Image.new("RGB", qi.size, BG), qi, a), (int(qx0 * S), int(qy0 * S)))
        img.paste(Image.blend(Image.new("RGB", mi.size, BG), mi, a), (int(mx0 * S), int(my0 * S)))
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        n = len(sel)
        for i, (x, y, u, v) in enumerate(sel):
            t0 = 0.6 + 2.2 * i / n
            f = ease_out((t - t0) / 0.5)
            if f <= 0:
                continue
            fr = i / max(n - 1, 1)
            col = tuple(int(a + (b - a) * fr) for a, b in zip((120, 230, 200), (150, 205, 255)))
            p0, p1 = Q(x, y), M(u, v)
            pe = (p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f)
            dr.line([p0, pe], fill=col + (170,), width=3 * S // 2)
            r = 5 * S
            dr.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], fill=col + (255,), outline=(10, 11, 14, 255), width=2 * S)
            if f >= 1:
                dr.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=col + (255,), outline=(10, 11, 14, 255), width=S)
        # outline traced
        fo = ease((t - 3.1) / 0.9)
        if fo > 0:
            poly = [M(u, v) for u, v in hm] + [M(*hm[0])]
            seg = np.r_[0, np.cumsum([math.dist(poly[i], poly[i + 1]) for i in range(len(poly) - 1)])]
            L = seg[-1] * fo
            out = [poly[0]]
            for i in range(len(poly) - 1):
                if seg[i + 1] <= L:
                    out.append(poly[i + 1])
                else:
                    r_ = (L - seg[i]) / (seg[i + 1] - seg[i])
                    out.append((poly[i][0] + (poly[i + 1][0] - poly[i][0]) * r_, poly[i][1] + (poly[i + 1][1] - poly[i][1]) * r_))
                    break
            ol = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(ol).line(out, fill=GOLD + (255,), width=4 * S // 2, joint="curve")
            clip = Image.new("L", img.size, 0)
            ImageDraw.Draw(clip).rectangle([mx0 * S, my0 * S, (mx0 + sub.shape[1] * sm) * S, (my0 + sub.shape[0] * sm) * S], fill=255)
            ov.paste(ol, (0, 0), Image.composite(ol.split()[3], Image.new("L", img.size, 0), clip))
        # frame centre -> ground point
        fc = ease_out((t - 4.0) / 0.5)
        if fc > 0:
            for (cx, cy) in (Q(*d["centre"]), M(*gpt)):
                s = 22 * S * fc
                dr.line([(cx - s, cy), (cx + s, cy)], fill=HOT + (255,), width=5 * S // 2)
                dr.line([(cx, cy - s), (cx, cy + s)], fill=HOT + (255,), width=5 * S // 2)
        img = Image.alpha_composite(img.convert("RGBA"), ov)
        return img.resize((W, Hh), Image.LANCZOS)

    write_video("d2_match", frame, 6.0, (W, Hh))


# =========================================================================== peaks
def peaks():
    sys.path.insert(0, HERE)
    import gen_dev2 as g
    co = json.load(open(os.path.join(OUT, "d2_7332_coarse.json")))
    sw = np.array(co["sweep"]); q1 = np.array(co["q1"])
    r = g.rows["7332d21a"]
    tx, ty = g.utm(float(r["lat_gtruth"]), float(r["lon_gtruth"]))
    r1 = sw[0]
    err = math.hypot(r1[0] - tx, r1[1] - ty)
    print("rank-1 error %.1f m" % err)
    W, Hh = 1600, 1000
    ext = np.abs(sw - r1).max() * 1.12 + 300
    half_w = max(ext, ext * W / Hh * 0.62)
    # map sources around rank 1
    def read(half_m, mpp):
        col = (r1[0] - g.gt[0]) / g.gt[1]; row = (r1[1] - g.gt[3]) / g.gt[5]
        hp = int(half_m / 0.5)
        step = int(round(mpp / 0.5))
        a = g.map_crop_px(col, row, hp, step) if hasattr(g, "map_crop_px") else None
        return a
    # generic pixel-window reader (same as gen_dev2.map_crop but from UTM)
    def crop_utm(cx, cy, half_m, mpp):
        col = (cx - g.gt[0]) / g.gt[1]; row = (cy - g.gt[3]) / g.gt[5]
        hp = int(half_m / 0.5); step = max(int(round(mpp / 0.5)), 1)
        n = 2 * hp; out = n // step
        Wm, Hm = g.ds.RasterXSize, g.ds.RasterYSize
        c0, r0 = int(col - hp), int(row - hp)
        x0, y0 = max(c0, 0), max(r0, 0); x1, y1 = min(c0 + n, Wm), min(r0 + n, Hm)
        a = np.zeros((out, out))
        bw, bh = (x1 - x0) // step, (y1 - y0) // step
        if bw > 0 and bh > 0:
            part = g.band.ReadAsArray(x0, y0, bw * step, bh * step, buf_xsize=bw, buf_ysize=bh).astype(float)
            ox, oy = (x0 - c0) // step, (y0 - r0) // step
            a[oy:oy + bh, ox:ox + bw] = part
        return a
    wide_half = half_w * 1.05
    wide = grey(crop_utm(r1[0], r1[1], wide_half, 4.0))
    fine_half = 700.0
    fine = grey(crop_utm(r1[0], r1[1], fine_half, 0.5))
    font = ImageFont.truetype(FONT, 30)
    fontb = ImageFont.truetype(FONT, 36)
    T = 7.0

    def frame(t):
        # camera: half-width in metres, centred on rank 1
        z = ease((t - 3.0) / 1.8)
        hw = math.exp(math.log(half_w) * (1 - z) + math.log(260.0) * z)
        hh = hw * Hh / W
        src, sh = (wide, wide_half) if hw > 900 else (fine, fine_half)
        sz = src.size[0]
        k = sz / (2 * sh)
        box = (sz / 2 - hw * k, sz / 2 - hh * k, sz / 2 + hw * k, sz / 2 + hh * k)
        img = src.crop(tuple(int(round(b)) for b in box)).resize((W, Hh), Image.BILINEAR)
        img = Image.blend(Image.new("RGB", img.size, BG), img, 0.25 + 0.75 * ease(t / 0.5))
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)

        def P(x, y):
            return (W / 2 + (x - r1[0]) / hw * W / 2, Hh / 2 - (y - r1[1]) / hh * Hh / 2)
        n = len(sw)
        for i in range(n - 1, 0, -1):  # ranks 20 .. 2
            t0 = 0.5 + (n - 1 - i) * 0.1
            f = ease_out((t - t0) / 0.3)
            if f <= 0:
                continue
            x, y = P(*sw[i]); rad = (15 + 14 * (1 - i / n)) * f
            fade = 1 - 0.75 * z
            dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(20, 40, 60, int(110 * fade)), outline=ICE + (int(255 * fade),), width=5)
            if z < 0.3:
                dr.text((x + rad + 6, y - 18), str(i + 1), font=font, fill=ICE + (int(255 * fade),), stroke_width=3, stroke_fill=BG + (255,))
        f1 = ease_out((t - 2.5) / 0.4)
        if f1 > 0:
            x, y = P(*r1)
            for rr, al in ((46, 50), (34, 90)):
                rad = rr * f1
                dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=HOT + (al,))
            rad = 20 * f1
            dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=HOT + (255,), outline=BG + (255,), width=3)
            if z < 0.3:
                dr.text((x + 52, y - 16), "1", font=fontb, fill=HOT + (255,))
        # looks + truth once zoomed
        fl = ease_out((t - 5.0) / 0.5)
        if fl > 0:
            for (lx, ly) in q1[1:]:
                x, y = P(lx, ly); rad = 16 * fl
                dr.rectangle([x - rad, y - rad, x + rad, y + rad], outline=GOLD + (255,), width=4)
            x0, y0 = P(*r1)
            for (lx, ly) in q1[1:]:
                x, y = P(lx, ly)
                dr.line([(x0, y0), (x0 + (x - x0) * fl, y0 + (y - y0) * fl)], fill=GOLD + (150,), width=2)
            x, y = P(tx, ty); rad = 12
            dr.ellipse([x - rad, y - rad, x + rad, y + rad], outline=TXT + (255,), width=4)
        img = Image.alpha_composite(img.convert("RGBA"), ov)
        return img

    write_video("d2_peaks", frame, T, (W, Hh))
    json.dump({"rank1_err_m": err, "half_w_m": half_w}, open(os.path.join(OUT, "d2_peaks.json"), "w"))


if __name__ == "__main__":
    for w in sys.argv[1:]:
        globals()[w]()
