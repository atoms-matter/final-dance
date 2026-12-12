# Coarse backups CB3-CB7, hand-built in the style of cb1_slide / cb2_slide.
# exec'd inside build10.py: slide, box, stat_box, vbars, legend_inline, LIME, DARK, OLD, GREY, RED, random are in scope.


def a_h2(t):
    return f'<h2 style="font-size:52px;line-height:1.15;max-width:1700px">{t}</h2>'


def a_foot(t, top=1006):
    return (f'<p style="position:absolute;left:110px;top:{top}px;width:1700px;margin:0;font-size:18px;'
            f'color:var(--grey)">{t}</p>')


def a_text(t, x, y, w, size=24, col="var(--text)", extra=""):
    return (f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;font-size:{size}px;'
            f'line-height:1.3;color:{col};{extra}">{t}</p>')


def a_node(x, y, w, h, t, col="#1b2421", border="#3a4644", size=22):
    return (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;background:{col};'
            f'border:2px solid {border};display:flex;align-items:center;justify-content:center;text-align:center;'
            f'font-size:{size}px;line-height:1.2;padding:0 8px;box-sizing:border-box">{t}</div>')


def a_arrow(x, y, w):
    return (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:3px;background:var(--grey)"></div>'
            f'<div style="position:absolute;left:{x + w - 2}px;top:{y - 7}px;width:0;height:0;border-left:14px solid var(--grey);'
            f'border-top:8px solid transparent;border-bottom:8px solid transparent"></div>')


def a_hbars(x, y, w, rows, series, unit="%", lab_w=330, rh=30, gap=8, group_gap=26, size=22):
    """rows = [label]; series = [(name, colour, [values 0-100])]. Bars per row, one per series."""
    out = []
    area = w - lab_w - 90
    yy = y
    for i, lab in enumerate(rows):
        blk = len(series) * (rh + gap) - gap
        out.append(a_text(lab, x, yy + blk / 2 - 15, lab_w - 20, size))
        for k, (_, col, vals) in enumerate(series):
            v = vals[i]
            by = yy + k * (rh + gap)
            out.append(f'<div style="position:absolute;left:{x + lab_w}px;top:{by}px;width:{max(v / 100 * area, 3):.0f}px;'
                       f'height:{rh}px;background:{col}"></div>')
            out.append(a_text(f'<b>{v:.0f} {unit}</b>', x + lab_w + v / 100 * area + 10, by + 1, 90, size))
        yy += blk + group_gap
    return "".join(out)


# ------------------------------------------------------------------ CB3: adapter W
def a_cb3_slide():
    # training facts: reports/final-report-coarse/COARSE-TEXT.md (loss table, v1 / v3, rank 16 = rank 4); result: ablations exp_w_vs_no_w
    b = [a_h2("How was token search's adapter (W) trained, and did it help?")]
    y1, y2 = 225, 320
    b += [a_node(110, y1, 210, 70, "thermal photo"), a_arrow(325, y1 + 35, 50), a_node(385, y1, 250, 70, "<b>DINOv2 + W</b>", col="#22311c", border="#8CC63F"),
          a_arrow(640, y1 + 35, 50), a_node(700, y1, 210, 70, "photo tokens"),
          a_node(110, y2, 210, 70, "map"), a_arrow(325, y2 + 35, 50), a_node(385, y2, 250, 70, "plain DINOv2"), a_arrow(640, y2 + 35, 50), a_node(700, y2, 210, 70, "stored map tokens")]
    b.append(a_text("<b>W</b> (LoRA): small trained weights added to DINOv2, 356,000 numbers against DINOv2's 86 million.<br>"
                    "<span style='color:var(--lime)'>On the photo side only, so the stored map never has to be rebuilt.</span>", 990, 228, 820, 25))
    b.append(e_table(110, 425, [430, 1270], ["training choice", "what we did, and what else we tried"],
        [["What it learns", "the true place must stand out: its score z goes up, and every other place's goes down"],
         ["Where wrong places come from", "the same map crop, crops without the true place, and the hardest 10 % of a bank of 2,048 wrong-place scores"],
         ["Keeping what DINOv2 knows", "a penalty for moving tokens away from plain DINOv2"],
         ["Size (rank 4)", "rank 16 scored the same, so we kept the smaller one"],
         ["Versions that did worse", "raising z directly flattened the whole score map; specially searched wrong places gave no gain"]], size=23))
    b.append(x_boxes([("Wrong answers", "1 → 0", "", "d2: a photo sent 7.2 km off"), ("First place within 128 m", "+20", "photos", "d1 474 → 483 · d2 448 → 459"),
                      ("Points, W on against off", "+48", "", "95 %: d1 −14 to +78, d2 −37 to +79"), ("Time per photo", "0 s", "added", "merged into DINOv2 when it loads")], y=795, h=175))
    b.append(a_foot("Boxes: d1 and d2, 500 photos each, submitted code with W on / off, A100, 120 s answer limit so timing cannot change answers (10 Dec)."))
    notes = ("W is a small LoRA adapter on the photo side of DINOv2 only. It is merged into the weights at load, so it costs no time, and the map keeps plain DINOv2 tokens, so changing W never means rebuilding the map. "
             "It was trained on HyTES and Thermal-UAV, 240 steps of 512 photos. z is how far one place stands above the others. The loss lifts z at the true place and holds it down at wrong places. Wrong places come from three sources: other peaks inside the same crop, crops that do not contain the true place, "
             "and a bank of 2,048 earlier wrong-place scores, of which it must beat the hardest tenth. A last term keeps the tokens close to plain DINOv2. "
             "The first version pushed z up directly and flattened the whole score map. The one we ship holds the average and spread fixed while it learns. Rank 16 scored the same as rank 4. "
             "On the submitted code, the one wrong answer without W, a d2 photo at 1,057 metres sent 7.2 kilometres off, is declined with W. The first place is within 128 metres for 20 more photos, and W is worth 48 points. "
             "IF PUSHED (do not volunteer): only 28 of 1,000 photos change (17 better, 11 worse), and each set's 95 percent range includes zero, so the gain is within noise; we keep W because it costs nothing and removes a minus 20. "
             "A far photo-map pair can look alike by chance; we did not check the wrong examples for such near twins by hand. An older 1 December comparison on an earlier arm found no clear gain.")
    return slide("".join(b), notes)


# ------------------------------------------------------------------ CB4: wrong heading or height
def a_versions_grid(x, y):
    """Two 3 x 3 grids of photo versions: heading (columns) x size (rows), as seen and inverted."""
    out = []
    heads, sizes = [-10, 0, 10], [0.93, 1.0, 1.07]
    cell = 80
    for g, (name, fill, stroke) in enumerate([("as seen", "#4a6352", "#9fbf8a"), ("inverted heat", "#1c2421", "#5E6F66")]):
        gx = x + g * 360
        out.append(a_text(name, gx, y, 300, 22, "var(--grey)", "text-align:center"))
        for r, sc in enumerate(sizes):
            for c, hd in enumerate(heads):
                cx, cy = gx + c * cell + 40, y + 40 + r * cell + 40
                s = 46 * sc
                win = (g == 0 and r == 2 and c == 1)
                out.append(f'<div style="position:absolute;left:{cx - s / 2:.0f}px;top:{cy - s / 2:.0f}px;width:{s:.0f}px;'
                           f'height:{s:.0f}px;background:{fill};border:{4 if win else 2}px solid {"#8CC63F" if win else stroke};'
                           f'transform:rotate({hd}deg)"></div>')
        for c, hd in enumerate(heads):
            out.append(a_text(f'{hd:+d}°' if hd else '0°', gx + c * cell, y + 40 + 3 * cell + 4, cell, 19, "var(--grey)",
                              "text-align:center"))
    for r, sc in enumerate(sizes):
        out.append(a_text(f'×{sc:g}', x - 70, y + 40 + r * cell + 32, 60, 19, "var(--grey)", "text-align:right"))
    return "".join(out)


def a_heading_err(x, y):
    """Measured heading error (fitted match rotation minus logged heading), d1 and d2, on a 0-16 deg axis,
    with the band the 18 versions cover (+-10) and fine matching's 15 deg limit."""
    out = []
    W = 620
    px = lambda d: x + d / 16 * W
    # coverage band and fine limit
    out.append(f'<div style="position:absolute;left:{x}px;top:{y + 20}px;width:{px(10) - x:.0f}px;height:210px;'
               f'background:rgba(140,198,63,0.12);border-right:2px dashed var(--lime)"></div>')
    out.append(a_text("versions cover ±10°", x + 8, y + 22, 300, 19, "var(--lime)"))
    out.append(f'<div style="position:absolute;left:{px(15):.0f}px;top:{y + 20}px;width:0;height:210px;border-left:2px dashed var(--grey)"></div>')
    out.append(a_text("fine accepts up to 15°", px(15) + 8, y + 22, 90, 17, "var(--grey)"))
    rows = [("d2", DARK, 0.9, 5.0, 6.5, "480 photos"), ("d1", LIME, 2.2, 6.9, 14.8, "423 photos")]
    for i, (name, col, med, p95, mx, n) in enumerate(rows):
        ry = y + 70 + i * 80
        out.append(a_text(f"<b>{name}</b><br><span style='font-size:16px;color:var(--grey)'>{n}</span>", x - 6 - 70, ry - 4, 70, 20))
        out.append(f'<div style="position:absolute;left:{x}px;top:{ry + 8}px;width:{px(p95) - x:.0f}px;height:22px;background:{col}"></div>')
        out.append(f'<div style="position:absolute;left:{px(p95):.0f}px;top:{ry + 18}px;width:{px(mx) - px(p95):.0f}px;height:2px;background:{col}"></div>')
        out.append(f'<div style="position:absolute;left:{px(mx) - 5:.0f}px;top:{ry + 12}px;width:10px;height:14px;background:{col}"></div>')
        out.append(f'<div style="position:absolute;left:{px(med) - 2:.0f}px;top:{ry + 2}px;width:4px;height:34px;background:#fff"></div>')
        out.append(a_text(f"95 % within {p95:g}°", x + 6, ry + 38, 260, 17, "var(--grey)"))
        out.append(a_text(f"max {mx:g}°", px(mx) - 40, ry + 38, 120, 17, "var(--grey)"))
    for d in (0, 5, 10, 15):
        out.append(a_text(f"{d}°", px(d) - 20, y + 236, 40, 17, "var(--grey)", "text-align:center"))
    out.append(a_text("white tick: median (d2 0.9°, d1 2.2°) &nbsp;·&nbsp; bar: 95 % of photos &nbsp;·&nbsp; line: worst photo",
                      x - 110, y + 272, 790, 18, "var(--grey)"))
    out.append(a_text("Only 2 of 903 photos were off by more than 10°, both on d1 and both inside fine's 15°. Size: 95 % within 9 %.",
                      x - 110, y + 304, 780, 21, "var(--lime)"))
    return "".join(out)


def a_cb4_slide():
    b = [a_h2("What if the logged heading or height is wrong?")]
    b.append('<div class="card" style="left:110px;top:222px;width:820px;height:470px;padding:22px 26px">'
             '<h3 style="font-size:28px;margin:0">How far off is the logged heading on real flights?</h3></div>')
    b.append(a_heading_err(230, 300))
    b.append(a_text("Which version won", 990, 222, 800, 28))
    b.append(legend_inline(1400, 228, [("d1", LIME), ("d2", DARK)]))
    b.append(a_hbars(990, 285, 820, ["photo as logged<br><span class='g' style='font-size:18px'>0°, ×1, as seen</span>",
                                     "size ×1.07", "heading ±10°", "heat inverted"],
                     [("d1", LIME, [14.2, 73.4, 17.2, 21.0]), ("d2", DARK, [27.4, 44.2, 16.6, 33.8])], lab_w=250, rh=28, group_gap=20))
    b.append(a_text("A changed version won on 86 % of d1 and 73 % of d2 photos: the logged values are often a little off.",
                    990, 652, 820, 22, "var(--lime)"))
    b.append(a_text("If trying versions picks a wrong first place, does it cost us?", 110, 725, 1700, 28))
    b.append(box(110, 775, 390, 170, '<p style="margin:0;font-size:40px;font-weight:700;color:var(--lime)">36 photos</p>'
                 '<p style="margin:6px 0 0;font-size:21px;line-height:1.3">the chosen version&#x27;s first place was wrong<br>(d1 5 · d2 31)</p>', d=0))
    b.append('<p style="position:absolute;left:504px;top:830px;margin:0;font-size:34px;color:var(--grey)">→</p>')
    b.append(box(540, 775, 390, 170, '<p style="margin:0;font-size:40px;font-weight:700;color:var(--lime)">z below 6.1</p>'
                 '<p style="margin:6px 0 0;font-size:21px;line-height:1.3">on all 36, so token search&#x27;s #1 is not trusted alone</p>', d=0))
    b.append('<p style="position:absolute;left:934px;top:830px;margin:0;font-size:34px;color:var(--grey)">→</p>')
    b.append(box(970, 775, 390, 170, '<p style="margin:0;font-size:40px;font-weight:700;color:var(--lime)">WRRF</p>'
                 '<p style="margin:6px 0 0;font-size:21px;line-height:1.3">adds the list of the photo as logged: true location kept on all 36</p>', d=0))
    b.append('<p style="position:absolute;left:1364px;top:830px;margin:0;font-size:34px;color:var(--grey)">→</p>')
    b.append(box(1400, 775, 390, 170, '<p style="margin:0;font-size:40px;font-weight:700;color:var(--lime)">0</p>'
                 '<p style="margin:6px 0 0;font-size:21px;line-height:1.3">wrong answers</p>', d=0))
    b.append(a_foot("d1, d2: 500 photos each. Submitted code, A100, 28.5 s limit, search centre within 5 km of the truth. "
                    "A version wins once per photo; shares overlap. Heading error: rotation of the match fine accepted minus the logged heading, answered photos, 2 Dec audit."))
    notes = ("Heading comes from the compass and height from the barometer, and both can be a little off. So token search does not "
             "trust one version of the photo: it tries three headings, minus 10, 0 and plus 10 degrees, three sizes, times 0.93, 1 "
             "and 1.07, and the heat as seen or inverted, 18 versions, and keeps the one whose best place stands out most. On d1 the "
             "photo exactly as logged won only 14 percent of the time and the 1.07 size won 73 percent; on d2 a changed version won 73 "
             "percent. Measured on real flights, the logged heading is off by a median of 2.2 degrees on d1 and 0.9 on d2, 95 percent of photos within 7 degrees, and only 2 of 903 answered photos beyond 10, both inside fine matching's 15 degree limit; the size is within 9 percent for 95 percent. When a chosen "
             "version's first place was wrong, its z stayed below 6.1, so WRRF merged in the as-logged list and the true location "
             "stayed in the list for all 36 such photos, with no wrong answers. "
             "IF PUSHED (do not volunteer): we also forced a 10 degree heading error and a 10 percent height error onto every photo of the submitted code, far worse than what we measured on real flights. The score fell from 0.961 to 0.836 on d1, 0.904 to 0.667 on d2 and 0.814 to 0.751 on 360 HyTES photos, with 3 wrong answers in 1,360 photos. The higher the flight the more it costs: above 2 kilometres d2 fell from 0.81 to 0.30. On d2 the picture of the versions is also different: under 1 km the versions fixed 0 and broke 3; at 1 km and "
             "up they fixed 7 and broke 28. Those are the 36 photos above, all recovered, but whether the version choice pays in points "
             "above 1 km has not been run. Edge search and BoQ plus MegaLoc use the logged heading and size, not the versions. The "
             "grid covers plus or minus 10 degrees; on an older pipeline a 25 degree heading error collapsed retrieval (0.049 against "
             "0.839), and heading 5 degrees plus height 30 percent gave 0.371 with 6 wrong. A height 30 percent off is our weak spot; "
             "the terrain model corrects height in fine matching, not in coarse. On d1 the chosen version fixed 12 first places "
             "and broke 5. Wider sizes, plus or minus 15 percent, were tried on an older pipeline: the right first place fell from "
             "0.782 to 0.755 and confident wrong first places rose from 3.2 to 7.1 percent, so we kept plus or minus 7.")
    return slide("".join(b), notes)


# ------------------------------------------------------------------ CB5: looks
def a_looks_diagram(x, y, s):
    """Map square s x s: #1's 256 m tile, true spot near its corner, 4 diagonal looks at 160 m (animated)."""
    px = s / 900                      # 900 m of ground across the card
    t = 256 * px
    d = 160 / 2 ** 0.5 * px           # diagonal step, each axis
    cx, cy = x + s / 2, y + s / 2
    out = [f'<div style="position:absolute;left:{x}px;top:{y}px;width:{s}px;height:{s}px;background:#151b19;'
           f'border:2px solid #3a4644"></div>']
    looks = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    for i, (sx, sy) in enumerate(looks):
        hit = (sx, sy) == (1, 1)
        lx, ly = cx + sx * d - t / 2, cy + sy * d - t / 2
        out.append(f'<div class="lk{" lk-hit" if hit else ""}" style="animation-delay:{0.4 + i * 0.5:.1f}s;position:absolute;'
                   f'left:{lx:.0f}px;top:{ly:.0f}px;width:{t:.0f}px;height:{t:.0f}px;border:3px dashed '
                   f'{"#8CC63F" if hit else "#6f7c77"};box-sizing:border-box"></div>')
    out.append(f'<div style="position:absolute;left:{cx - t / 2:.0f}px;top:{cy - t / 2:.0f}px;width:{t:.0f}px;height:{t:.0f}px;'
               f'border:4px solid #e8ece9;box-sizing:border-box"></div>')
    out.append(f'<p style="position:absolute;left:{cx - 60:.0f}px;top:{cy - 16:.0f}px;width:120px;margin:0;font-size:22px;'
               f'text-align:center;font-weight:700">#1</p>')
    tx, ty = cx + t / 2 - 14, cy + t / 2 - 14
    out.append(f'<div style="position:absolute;left:{tx - 11:.0f}px;top:{ty - 11:.0f}px;width:22px;height:22px;border-radius:50%;'
               f'background:#8CC63F"></div>')
    out.append(f'<p style="position:absolute;left:{tx + 18:.0f}px;top:{ty + 8:.0f}px;margin:0;font-size:20px;color:var(--lime)">'
               f'true spot</p>')
    css = """<style>
.lk{opacity:.25;animation:lkin 6s linear infinite}
@keyframes lkin{0%{opacity:.25}8%,100%{opacity:1}}
.lk-hit{animation:lkhit 6s linear infinite}
@keyframes lkhit{0%{opacity:.25}8%,60%{opacity:1;background:transparent}70%,100%{opacity:1;background:rgba(140,198,63,.18)}}
</style>"""
    return css + "".join(out)


def a_cb5_slide():
    b = [a_h2("What if the true spot is near the edge of the coarse window?")]
    b.append('<div class="card" style="left:110px;top:222px;width:820px;height:770px;padding:22px 26px">'
             '<h3 style="font-size:28px;margin:0">The looks</h3></div>')
    b.append(a_text("Fine matching checks #1's 256 m tile and four <b>looks</b>: copies moved 160 m along the diagonals. "
                    "The tile that matches best wins.", 136, 284, 770, 22, "var(--grey)"))
    b.append(a_looks_diagram(230, 360, 540))
    b.append(a_text("z ≥ 6.1: fine gets #1 + its 4 looks only<br>z < 6.1: the looks fill places 6–9 of the list",
                    136, 918, 770, 22))
    b.append(stat_box(990, 222, 820, 250, "Looks switched off", "−156", "points",
                      "95 %: −256 to −61 &nbsp;·&nbsp; d1 + d2 + HyTES, 1,360 photos; the same −156 with heading ±10° and height ±10 % errors; "
                      "and 0.8 s slower per photo"))
    # step chart: points vs submitted 160 m, exact metadata
    b.append(a_text("Step size: points against the submitted 160 m", 990, 530, 820, 26))
    steps = [(80, -79), (120, -22), (160, 0), (200, -37), (240, -119), (320, -106)]
    zx, zy, colw, scale = 1010, 620, 130, 2.2
    b.append(f'<div style="position:absolute;left:{zx}px;top:{zy}px;width:{len(steps) * colw}px;height:2px;background:var(--grey)"></div>')
    for i, (m, v) in enumerate(steps):
        bx = zx + i * colw + 25
        h = max(abs(v) * scale, 4)
        col = LIME if m == 160 else OLD
        b.append(f'<div style="position:absolute;left:{bx}px;top:{zy + 2}px;width:80px;height:{h:.0f}px;background:{col}"></div>')
        b.append(a_text(f'<b>{v:+d}</b>' if v else '<b>0</b>', bx - 10, zy + 8 + h, 100, 22, extra="text-align:center"))
        b.append(a_text(f'{m} m', bx - 10, zy - 34, 100, 22, "var(--lime)" if m == 160 else "var(--grey)", "text-align:center"))
    b.append(a_text("No other step beats 160 m (exact metadata).", 990, 960, 820, 22, "var(--lime)"))
    b.append(a_foot("Submitted code, A100, 28.5 s limit. d1, d2: 500 photos each; HyTES: 360 photos never used for tuning. "
                    "Errors: heading ±10°, height ±10 %. PARAM 820754, 11 Dec."))
    notes = ("Coarse places can be a little off, and fine matching works on a 256 metre tile around each place, so if the true spot "
             "sits near the tile's edge the photo only partly overlaps it. The looks fix that: four copies of the first place moved "
             "160 metres along the diagonals, just past half a tile, so one of them is better centred. When token search is confident, "
             "z at least 6.1, fine gets the first place and its four looks only; otherwise the looks fill places 6 to 9. On the "
             "submitted code, switching the looks off loses 156 points over 1,360 photos of d1, d2 and HyTES, both with exact metadata "
             "and with heading and height errors, and it is 0.8 seconds slower per photo. No other step size beats 160 metres with "
             "exact metadata, and steps of 240 metres and more clearly lose. "
             "IF PUSHED (do not volunteer): almost all of the gain is on d1 photos below 150 metres (d1 minus 104, d2 minus 47 within "
             "noise, HyTES minus 5 within noise, exact metadata). With heading and height errors, a 120 metre step scored plus 91, "
             "within noise. Looks mostly help as a better-centred tile on a place that was already right; true rescues are 13 to 17 "
             "photos. Cardinal directions lose on d1 (minus 52 exact, minus 120 with errors).")
    return slide("".join(b), notes)


# ------------------------------------------------------------------ CB6: look-alikes and z
def a_cb6_slide():
    b = [a_h2("Can look-alike ground make token search send a wrong far place?")]
    b.append(a_text("Token search's first place, by its confidence z", 110, 222, 1000, 28))
    b.append(a_text("<b>z</b>: how far the best place stands above the other places. "
                    "<b>Far</b>: beyond 8σ from the truth, a −20 if sent.", 110, 266, 1000, 21, "var(--grey)"))
    b.append(legend_inline(110, 316, [("right", LIME), ("far", RED)]))
    bands = [("z below 4", 8, 58), ("z 4 – 6.1", 59, 32), ("z 6.1 – 8", 161, 0), ("z 8 and up", 682, 0)]
    x0, w, y0, rh = 330, 700, 380, 78
    for i, (lab, r, f) in enumerate(bands):
        yy = y0 + i * (rh + 34) + (40 if i >= 2 else 0)
        n = r + f
        b.append(a_text(f'{lab}<br><span class="g" style="font-size:18px">{n} photos</span>', 110, yy + 12, 210, 23))
        rw = r / n * w
        if r:
            b.append(f'<div style="position:absolute;left:{x0}px;top:{yy}px;width:{rw:.0f}px;height:{rh}px;background:{LIME};'
                     f'display:flex;align-items:center;justify-content:center;font-size:24px;font-weight:700;color:#111">{r}</div>')
        if f:
            b.append(f'<div style="position:absolute;left:{x0 + rw:.0f}px;top:{yy}px;width:{w - rw:.0f}px;height:{rh}px;'
                     f'background:{RED};display:flex;align-items:center;justify-content:center;font-size:24px;font-weight:700;'
                     f'color:#111">{f}</div>')
    ly = y0 + 2 * (rh + 34) - 12
    b.append(f'<div style="position:absolute;left:110px;top:{ly}px;width:{x0 + w - 110}px;height:3px;background:var(--lime)"></div>')
    b.append(a_text("6.1: coarse may answer alone above this line", x0, ly + 8, w, 21, "var(--lime)"))
    b.append(stat_box(1110, 222, 700, 250, "Far first places above the 6.1 bar", "0", "of 90",
                      "every far first place (d1 22, d2 68) stayed below the bar; slide @@Does the 6.1 bar on z hold outside d1@@ shows where it comes from"))
    b.append(stat_box(1110, 500, 700, 250, "Wrong answers sent from them", "0", "",
                      "fine matching found the true location for 64; the rest ended as no match"))
    b.append(stat_box(1110, 778, 700, 200, "Above 6.1", "843 of 843", "right",
                      "first place right every time (d1 + d2)"))
    b.append(a_foot("d1 + d2: 1,000 photos. Submitted code, A100, 28.5 s limit, search centre within 5 km of the truth. "
                    "Right: within half the photo's shorter ground side."))
    notes = ("Repeating fields and roofs can fool token search: on 90 of 1,000 photos its first place was a far wrong place, a "
             "median 4 to 5 kilometres away, which would score minus 20 if sent. But every one of them had low confidence: the "
             "highest z of a far first place was 5.31, below the 6.1 bar, so none was ever trusted on its own. Those photos went to "
             "fine matching with a longer list; fine found the true location for 64 of them and the rest ended as no match, so no "
             "wrong answer was sent. Above 6.1 the first place was right on all 843 photos. "
             "IF PUSHED (do not volunteer): this is two flights, d1 and d2; on Thermal-UAV 6 of 2,013 first places above the bar were far (slide @@Does the 6.1 bar on z hold outside d1@@); 9 percent of photos have a far first place, mostly d2 "
             "(68 of 500). The tests that hide the truth on purpose are on the slide about where 6.1 comes from.")
    return slide("".join(b), notes)


# ------------------------------------------------------------------ CB7: list length
def a_cb7_slide():
    b = [a_h2("Why hand fine matching up to 30 places, not fewer or more?")]
    b.append(a_text("Where the true location first sits in the list", 110, 222, 1000, 28))
    b.append(legend_inline(110, 268, [("d1", LIME), ("d2", DARK)]))
    b.append(vbars(110, 330, 960, 520, ["place 1", "places 2–5", "places 6–9", "places 10–30", "not in list"],
                   [("d1", LIME, [483, 8, 0, 2, 7]), ("d2", DARK, [457, 30, 0, 4, 9])], top=500, fmt=lambda v: f"{v:.0f}"))
    # brackets: main pass 1-9, fallback 10-30
    gw = 960 / 5
    for (g0, g1, lab, col) in [(0, 3, "fine's main pass: places 1–9", "var(--lime)"),
                               (3, 4, "only if 1–9 give no answer", "var(--grey)")]:
        bx0, bx1 = 110 + g0 * gw + 12, 110 + g1 * gw - 12
        b.append(f'<div style="position:absolute;left:{bx0:.0f}px;top:925px;width:{bx1 - bx0:.0f}px;height:14px;'
                 f'border:3px solid {col};border-top:none"></div>')
        b.append(a_text(lab, bx0, 945, bx1 - bx0 + 160, 21, col))
    # replay of a shorter list: checks/list_length_replay.py (per-frame q1_rank and points, ablation exp_desc_pca_bank arm full)
    b.append(a_text("Points lost if fine matching stopped at place K", 1130, 222, 680, 28))
    b.append(a_text("d2 · d1 loses 0 at every K", 1130, 262, 680, 21, "var(--grey)"))
    for i, (k, v, ours) in enumerate([(5, 26, False), (9, 26, False), (10, 16, False), (15, 0, False), (20, 0, False), (30, 0, True)]):
        y = 310 + i * 50
        b.append(a_text(f"K = {k}" + (" (ours)" if ours else ""), 1130, y + 6, 170, 22, "var(--lime)" if ours else "var(--text)"))
        w = max(v / 30 * 420, 4)
        b.append(f'<div style="position:absolute;left:1310px;top:{y}px;width:{w:.0f}px;height:34px;background:{LIME if ours else OLD}"></div>')
        b.append(a_text(f"<b>−{v}</b>" if v else "<b>0</b>", 1310 + w + 12, y + 4, 120, 22))
    b.append(stat_box(1130, 610, 680, 165, "A list past 9 places exists only when unsure", "157", "photos",
                      "z below 6.1: d1 44, d2 113. Confident photos get 5 places."))
    b.append(stat_box(1130, 790, 680, 185, "What the longer list costs", "time", "on no-match photos only",
                      "places 10–30 run after 1–9 fail and stop at the 28.5 s clock; none gave a wrong answer"))
    b.append(a_foot("d1, d2: 500 photos each. Submitted code, A100, 28.5 s limit, search centre within 5 km of the truth. "
                    "Hit: within half the photo's shorter ground side. K chart: replay of the logged ranks, not a re-run (checks/list_length_replay.py)."))
    notes = ("Fine matching takes the first 9 places in its main pass. Places 10 to 30 are a fallback: they run only if places 1 to "
             "9 give no answer, so the tail costs time only on photos that would otherwise end as no match. A list longer than 9 "
             "exists only when token search is unsure, z below 6.1: 44 d1 photos and 113 d2 photos; confident photos get the first "
             "place and its four looks. The true location was first at place 1 for 483 d1 and 457 d2 photos. The tail found it for "
             "6 photos, and on d2 three high flights at 1.7 to 2 kilometres were answered from it, worth 26 points. "
             "Cutting the list shorter: stopping at place 9 or 10 would lose those d2 answers, 26 and 16 points; at 15 or 20 nothing is lost on these two sets, "
             "and on d1 nothing is lost at any length. We keep 30 because the extra places cost time only on photos that would otherwise be no match, "
             "they stop at the 28.5 second clock, and they never gave a wrong answer; the photos they rescue are the high flights, where the true place sits lower in the list. "
             "IF PUSHED (do not volunteer): on d1 and d2 a list of 15 would have scored the same; we have no set where places 16 to 30 earned points. "
             "On d1 the tail found 2 photos but earned 0 points. On an older pipeline (376 photos) places 21 to 30 added no new photo. "
             "The cut-off numbers are a replay of the logged ranks, assuming no other place would have answered, not a re-run. Places 6 to 9 never held the first hit on d1 or d2 here.")
    return slide("".join(b), notes)


# CB3 (adapter W) is built at the end of sections_6_more_b.py, where e_table and x_boxes exist
EXTRA["CB4"] = a_cb4_slide()
EXTRA["CB5"] = a_cb5_slide()
EXTRA["CB6"] = a_cb6_slide()
EXTRA["CB7"] = a_cb7_slide()
