# Coarse backups CB13, CB14, CB15, CB18 in the slide @@Coarse runs three searches: is the ext@@/26 style (exec'd inside build10.py's globals).
# Numbers: ablations repo (submitted code 9cd7c2d), reports/final-presentation/analysis/*.txt, final-dance/CLEAN_MAIN_BENCHMARK.md.

def c_h2(t):
    return f'<h2 style="font-size:52px;line-height:1.15;max-width:1700px">{t}</h2>'


def c_txt(x, y, w, t, size=24, col="var(--text)", extra=""):
    return (f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;font-size:{size}px;line-height:1.3;'
            f'color:{col};{extra}">{t}</p>')


def c_foot(t):
    return c_txt(110, 1006, 1700, t, 18, "var(--grey)")


# ------------------------------------------------------------------ CB13
def c_cb13_slide():
    b = [c_h2("What else did we try in coarse, and why did it not ship?")]
    b.append(c_txt(110, 222, 1000, "Each alternative run on the submitted code: points against the shipped setting, d1 + d2", 26))
    rows = [("Token search with 32 numbers per token (shipped: 128)<br><span class='g' style='font-size:19px'>95 %: −674 to −380</span>", -523, "−523", RED),
            ("Token search with 64 numbers per token<br><span class='g' style='font-size:19px'>95 %: −279 to −79</span>", -172, "−172", RED),
            ("Looks switched off<br><span class='g' style='font-size:19px'>d1 −104 (95 %: −172 to −46) · d2 −47</span>", -151, "−151", RED),
            ("Looks along N/E/S/W, not diagonals<br><span class='g' style='font-size:19px'>d1 −52 (95 %: −108 to −2) · d2 −6, a tie</span>", -58, "−58", OLD),
            ("BoQ + MegaLoc map windows switched off<br><span class='g' style='font-size:19px'>95 %: −70 to −3</span>", -33, "−33", OLD)]
    b.append(c_bars_neg(110, 300, 1000, rows, rh=66, gap=54))
    b.append(c_txt(110, 900, 1000, "No alternative scored higher. 95 %: range of the change when the photos are resampled (paired bootstrap); "
                   "a photo scores up to +10, and −20 if wrong.", 22, "var(--grey)"))
    b.append(c_txt(1170, 222, 640, "Earlier pipelines: also worse", 26))
    b.append(box(1170, 280, 640, 160, '<p style="margin:0;font-size:23px"><b>BoQ alone as the main search</b></p>'
                 '<p style="margin:6px 0 0;font-size:22px"><b class="num" style="font-size:38px;color:var(--lime)">9 %</b>&nbsp; within 8σ, vs 93 % for token search</p>'
                 '<p class="g" style="margin:4px 0 0;font-size:19px">d1, RGB map, 3 Nov</p>', d=0))
    b.append(box(1170, 458, 640, 160, '<p style="margin:0;font-size:23px"><b>Sizes ±15 % instead of ±7 %</b></p>'
                 '<p style="margin:6px 0 0;font-size:22px"><b class="num" style="font-size:38px;color:var(--lime)">76 %</b>&nbsp; first place right, was 78 %; confident wrong 3 → 7 %</p>'
                 '<p class="g" style="margin:4px 0 0;font-size:19px">HyTES, 2 Dec audit</p>', d=0))
    b.append(box(1170, 636, 640, 160, '<p style="margin:0;font-size:23px"><b>Heading 0° only, no ±10°</b></p>'
                 '<p style="margin:6px 0 0;font-size:22px"><b class="num" style="font-size:38px;color:var(--lime)">70</b>&nbsp; points under a 10° heading error, vs 80</p>'
                 '<p class="g" style="margin:4px 0 0;font-size:19px">d1 pilot, earlier pipeline</p>', d=0))
    b.append(box(1170, 814, 640, 160, '<p style="margin:0;font-size:23px"><b>Retrained BoQ + MegaLoc heads</b></p>'
                 '<p style="margin:6px 0 0;font-size:22px"><b class="num" style="font-size:38px;color:var(--lime)">−50 to −130</b>&nbsp; points, never better</p>'
                 '<p class="g" style="margin:4px 0 0;font-size:19px">d1, 25 Nov pipeline</p>', d=0))
    b.append(c_foot("d1, d2: 500 photos each; submitted code (9cd7c2d), A100, one switch per run; looks: exact metadata. "
                    "Ablations repo: exp_pca_dims, exp_looks, exp_bank_off, exp_desc_pca_bank."))
    notes = ("We tested alternatives on the submitted code itself, one switch at a time, on d1 and d2. Fewer numbers per DINOv2 "
             "token hurt most: 64 instead of 128 lost 172 points, 32 lost 523, and both made whole photos slower because "
             "weaker candidates push more photos into extra searches. Switching the looks off lost 151 points (d1 104, d2 47); "
             "looks along north, east, south and west instead of the diagonals lost 58. Switching off the BoQ plus MegaLoc map "
             "windows lost 33. None of the alternatives scored higher. Earlier pipelines point the same way: BoQ alone as the main search put only 9 percent of d1 photos "
             "within 8 sigma against 93 percent for token search; sizes of plus or minus 15 percent lowered the right first place "
             "on HyTES from 78 to 76 percent and doubled confident wrong ones; heading 0 degrees only fell from 80 to 70 points "
             "under a 10 degree heading error on d1; retrained BoQ and MegaLoc heads lost 50 to 130 points on d1. The BoQ plus MegaLoc map windows can be compressed to "
             "3,072 numbers with their own first-5 within 2 points, which cuts their disk from 67.5 to 23 gigabytes, an option "
             "if storage is tight. "
             "IF PUSHED (do not volunteer): the PCA, window and bank runs used a 120 second answer limit, not 28.5. Looks along "
             "N/E/S/W tie overall (d2 −6 is noise); only d1 −52 is significant. Dropping the 256 m windows changed d1 by +10, "
             "d2 by 0: no measurable effect, so they could go to save about 52 GB. The bank compression was measured on BoQ and "
             "MegaLoc's own retrieval; it was not shipped. Not tested at all: token PCA above 128, score fusion instead of rank "
             "fusion, skipping edge search when z is high, edge search switched off on the submitted code. Older tries not on the slide: no inverted versions (7.35 vs 7.50 points per photo, data not recorded); edge "
             "search at the chosen version's heading and size (first-5 −0.016 on 126 HyTES photos, +0.009 with metadata error); "
             "edge search with 7 directions instead of 9 (same first-5 on 126 HyTES photos). Fewer numbers per token also made "
             "whole photos slower, +0.08 to +1.04 s. The BoQ + MegaLoc windows can shrink to 3,072 numbers (67.5 to 23 GB) with "
             "their own first-5 within 2 points; not shipped.")
    return slide("".join(b), notes)


def c_bars_neg(x, y, w, rows, rh=56, gap=58):
    """Horizontal bars growing left from a zero line on the right; label above-left of each bar, value right of zero."""
    out = []
    lab_w, val_w = 430, 110
    area = w - lab_w - val_w
    lo = min(r[1] for r in rows)
    zero = x + lab_w + area
    out.append(f'<div style="position:absolute;left:{zero}px;top:{y - 10}px;width:2px;height:{len(rows) * (rh + gap) - gap + 20}px;'
               f'background:var(--grey)"></div>')
    for i, (lab, v, txt, col) in enumerate(rows):
        ry = y + i * (rh + gap)
        bw = max(abs(v) / abs(lo) * area, 6)
        out.append(f'<p style="position:absolute;left:{x}px;top:{ry + 4}px;width:{lab_w - 20}px;margin:0;font-size:23px;'
                   f'line-height:1.2">{lab}</p>')
        out.append(f'<div style="position:absolute;left:{zero - bw:.0f}px;top:{ry}px;width:{bw:.0f}px;height:{rh}px;background:{col}"></div>')
        out.append(f'<p style="position:absolute;left:{zero + 14}px;top:{ry + 10}px;width:{val_w}px;margin:0;font-size:30px;'
                   f'font-weight:700">{txt}</p>')
    return "".join(out)


# ------------------------------------------------------------------ CB14
C_MISS = [("d1", 3.49), ("d1", 5.13), ("d1", 3.78), ("d1", 3.66), ("d1", 2.83), ("d1", 4.65), ("d1", 3.15),
          ("d2", 2.87), ("d2", 2.39), ("d2", 2.54), ("d2", 2.44), ("d2", 4.70), ("d2", 4.27), ("d2", 4.34), ("d2", 4.13),
          ("d2", 3.74)]


def c_zstrip(x, y, w, h):
    zmax = 12
    px = lambda z: x + z / zmax * w
    base = y + h
    out = [f'<div style="position:absolute;left:{px(6.1):.0f}px;top:{y}px;width:{px(zmax) - px(6.1):.0f}px;height:{h}px;'
           f'background:rgba(140,198,63,.10);border-left:3px solid var(--lime)"></div>',
           c_txt(px(6.1) + 24, y + 22, px(zmax) - px(6.1) - 40,
                 '<b style="color:var(--lime)">z ≥ 6.1: 843 photos</b><br>token search\'s #1 was right on all 843', 24),
           c_txt(px(6.1) - 120, y - 40, 240, "6.1", 24, "var(--lime)", "text-align:center;font-weight:700"),
           f'<div style="position:absolute;left:{x}px;top:{base}px;width:{w}px;height:2px;background:var(--grey)"></div>']
    for t in range(0, zmax + 1, 2):
        out.append(c_txt(px(t) - 30, base + 10, 60, str(t), 22, "var(--grey)", "text-align:center"))
    out.append(c_txt(x, base + 46, w, "z = how far token search's best place stands above the other candidates", 22, "var(--grey)"))
    placed = []
    d = 38
    for s, z in sorted(C_MISS, key=lambda m: m[1]):
        cx = px(z)
        row = 0
        while any(abs(cx - ox) < d and r == row for ox, r in placed):
            row += 1
        placed.append((cx, row))
        col = LIME if s == "d1" else DARK
        shape = "50%" if s == "d1" else "4px"
        out.append(f'<div style="position:absolute;left:{cx - d / 2 + 1:.0f}px;top:{base - 16 - (row + 1) * (d + 4):.0f}px;'
                   f'width:{d - 2}px;height:{d - 2}px;border-radius:{shape};background:{col};border:2px solid #0b0e0d"></div>')
    out.append(c_txt(x + 10, y + 22, px(6.1) - x - 40, '<b>the 16 misses</b><br><span class="g">all at z 2.4–5.1</span>', 24))
    return "".join(out)


def c_cb14_slide():
    b = [c_h2("Where does coarse fail, and what happens to those photos?")]
    b.append(c_txt(110, 222, 1700, "Miss: the true location never entered the list handed to fine matching. "
                   "That happened on <b>16 of 1,000</b> photos (d1 + d2).", 26))
    b.append(legend_inline(1450, 300, [("d1", LIME), ("d2", DARK)]))
    b.append(c_zstrip(110, 350, 1700, 300))
    b.append(c_txt(110, 790, 1700, "Below z 6.1 coarse never answers on its own: if fine matching then finds nothing, "
                   "the photo is returned as no match.", 26, "var(--lime)"))
    b.append(stat_box(110, 850, 540, 140, "", "16 of 16", "misses returned as no match (0 points)", ""))
    b.append(stat_box(690, 850, 540, 140, "", "0", "wrong answers (−20) in 1,000 photos", ""))
    b.append(box(1270, 850, 540, 140,
                 '<p style="margin:0;font-size:23px;line-height:1.45"><b>d1:</b> 7 photos, all at 100–126 m<br>'
                 '<b>d2:</b> 7 at 1.06–1.08 km, 2 at 2.0 km</p>', d=0))
    b.append(c_foot("d1, d2: 500 photos each; submitted code (9cd7c2d), A100, 28.5 s limit; search centre within 5 km of the truth. "
                    "Hit: within half the photo's shorter ground side."))
    notes = ("Coarse misses, meaning the true location never entered the list handed to fine matching, on 16 of 1,000 photos: "
             "7 on d1, all at 100 to 126 metres, and 9 on d2, 7 at about 1.06 to 1.08 kilometres and 2 at 2 kilometres. What "
             "they share is low confidence: z, how far token search's best place stands above the others, was between 2.4 "
             "and 5.1 on every miss, while on the 843 photos with z of 6.1 or more token search's first place was right "
             "every time. Below 6.1 coarse never answers by itself, so when fine matching found nothing, all 16 were "
             "returned as no match, 0 points, and none became a wrong answer worth minus 20. Across all 1,000 d1 and d2 "
             "photos the pipeline gave 0 wrong answers. "
             "IF PUSHED (do not volunteer): token search's first place on these photos was 1.4 to 7.1 kilometres off; three "
             "of the d2 misses were stopped by the flat-photo check rather than by fine matching. We have the photo keys "
             "but not the images on the slide.")
    return slide("".join(b), notes)


# ------------------------------------------------------------------ CB15
def c_cb15_slide():
    b = [c_h2("Is the hit rule too generous?")]
    b.append(c_txt(110, 222, 960, "True location in the list handed to fine matching, under three hit rules", 26))
    b.append(legend_inline(110, 270, [("d1", LIME), ("d2", DARK)]))
    b.append(vbars(110, 330, 960, 520,
                   ["Half the photo's<br>shorter side<br><span class='g'>(benchmark rule)</span>", "Fixed<br>128 m",
                    "8σ<br><span class='g'>(the −20 limit)</span>"],
                   [("d1", LIME, [0.986, 0.990, 0.984]), ("d2", DARK, [0.982, 0.976, 0.980])],
                   fmt=lambda v: f"{v * 100:.1f} %"))
    b.append(c_txt(110, 960, 960, "Changing the rule moves these by at most 0.6 points.", 24))
    b.append(stat_box(1150, 222, 660, 250, "How close the #1 place lands", "7 m",
                      "d1 &nbsp;·&nbsp; <b class='num' style='font-size:56px;color:var(--lime)'>23 m</b> d2",
                      "median distance of token search's #1 place from the true location"))
    b.append(stat_box(1150, 510, 660, 260, "Photos below 1 km", "809",
                      "photos (d1 + d2)",
                      "a fixed 128 m rule gives the same or higher numbers than the benchmark rule in every height band"))
    b.append(c_txt(1150, 800, 660, "σ: the scoring unit in metres, set by height; an answer beyond 8σ scores −20.",
                   21, "var(--grey)"))
    b.append(c_foot("d1, d2: 500 photos each; submitted code (9cd7c2d), A100, 28.5 s limit; search centre within 5 km of the truth. "
                    "Median half-side: d1 98 m, d2 427 m."))
    notes = ("The benchmark counts a place as a hit within half the photo's shorter ground side, which grows with height. "
             "We measured the same lists under a fixed 128 metre rule and under 8 sigma, the distance beyond which an answer "
             "scores minus 20. On whole sets the share of photos whose true location is in the list moves by at most 0.6 "
             "points: d1 98.6, 99.0, 98.4 percent; d2 98.2, 97.6, 98.0. Token search's first place lands a median 7 metres "
             "from the truth on d1 and 23 on d2. Below 1 kilometre, 809 of the 1,000 photos, the fixed 128 metre rule gives "
             "the same or higher numbers in every height band. "
             "IF PUSHED (do not volunteer): above 1 kilometre the benchmark rule is generous. On d2 at 1 to 2 km (159 photos) "
             "the list goes 95.6 to 95.0 percent and token #1 71.1 to 69.2 with 128 m; at 2 km and up (32 photos) the list "
             "goes 93.8 to 87.5 and token #1 43.8 to 34.4. Token #1 on whole sets: d1 95.6 under all three rules; d2 86.4 / "
             "85.2 / 86.2. The search centre was drawn within 5 km of the truth; d1's own metadata puts it on the truth, "
             "which is easier.")
    return slide("".join(b), notes)


# ------------------------------------------------------------------ CB18
def c_prior_diagram(x, y, s):
    """Given position at the centre of a 5 km circle; true location 5.5-7.5 km away, outside it; a high photo's footprint."""
    r = s * 0.30
    cx, cy = s * 0.40, s * 0.5
    tx, ty = cx + r * 1.30, cy - r * 0.35
    svg = [f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="rgba(140,198,63,.06)" stroke="#9aa5a0" stroke-width="3" stroke-dasharray="10 8"/>',
           f'<circle cx="{cx}" cy="{cy}" r="9" fill="#e8ece9"/>',
           f'<text x="{cx}" y="{cy + 36}" fill="#e8ece9" font-size="22" text-anchor="middle">given position</text>',
           f'<path d="M{cx},{cy} L{cx},{cy - r}" stroke="#9aa5a0" stroke-width="2"/>',
           f'<text x="{cx + 10}" y="{cy - r / 2}" fill="#9aa5a0" font-size="20">5 km</text>',
           f'<rect x="{tx - r * 0.33}" y="{ty - r * 0.26}" width="{r * 0.66}" height="{r * 0.52}" fill="rgba(140,198,63,.18)" '
           f'stroke="#8CC63F" stroke-width="3"/>',
           f'<text x="{tx}" y="{ty}" fill="#8CC63F" font-size="34" text-anchor="middle" dominant-baseline="middle">★</text>',
           f'<text x="{tx}" y="{ty - r * 0.26 - 14}" fill="#8CC63F" font-size="21" text-anchor="middle">true location, 5.5–7.5 km away</text>',
           f'<text x="{tx}" y="{ty + r * 0.26 + 28}" fill="#9aa5a0" font-size="19" text-anchor="middle">ground seen from high up</text>',
           f'<path d="M{cx + 12},{cy - 4} L{tx - r * 0.33 - 6},{ty + 4}" stroke="#9aa5a0" stroke-width="2" stroke-dasharray="4 6"/>']
    return (f'<svg style="position:absolute;left:{x}px;top:{y}px" width="{s * 1.0}" height="{s * 0.8}" '
            f'viewBox="0 {s * 0.1} {s} {s * 0.8}">{"".join(svg)}</svg>')


def c_stack(x, y, w, h, segs, total):
    out, cx = [], x
    for n, col, lab in segs:
        sw = max(n / total * w, 6)
        out.append(f'<div style="position:absolute;left:{cx:.0f}px;top:{y}px;width:{sw:.0f}px;height:{h}px;background:{col}"></div>')
        cx += sw
    return "".join(out)


def c_cb18_slide():
    b = [c_h2("What if the given position is more than 5 km off?")]
    b.append(c_txt(110, 222, 1700, "Each photo comes with a rough position. Coarse searches a 5 km circle around it. "
                   "Test: we moved that centre <b>5.5–7.5 km</b> from the truth, so the true location lies outside the circle.", 26))
    b.append(c_prior_diagram(110, 330, 860))
    b.append(c_txt(110, 940, 900, "From high up a photo covers kilometres, so the search can reach past the circle.",
                   23, "var(--lime)"))
    b.append(c_txt(1010, 330, 800, "HyTES, 13 flights, 520 photos, centre 5.5–7.5 km off", 26))
    b.append(c_stack(1010, 390, 800, 70, [(260, LIME, ""), (258, OLD, ""), (2, RED, "")], 520))
    leg = [("260", LIME, "answered within 8σ (scored points)"), ("258", OLD, "returned as no match (0 points)"),
           ("2", RED, "wrong answers (−20)")]
    for i, (n, col, lab) in enumerate(leg):
        b.append(f'<div style="position:absolute;left:1010px;top:{490 + i * 52}px;display:flex;align-items:center;gap:14px;'
                 f'font-size:24px"><span style="width:22px;height:22px;background:{col};display:inline-block"></span>'
                 f'<b class="num" style="font-size:30px;min-width:70px">{n}</b>{lab}</div>')
    b.append(stat_box(1010, 690, 800, 210, "With the true location outside the search circle", "2",
                      "wrong answers in 520 photos",
                      "0.4 % of photos; the pipeline returned no match instead of guessing on half of them"))
    b.append(c_foot("HyTES: 13 flights with photos at 1 km and up, 40 photos each; submitted code (9cd7c2d), PARAM A100; "
                    "centre placed 5.5–7.5 km from the truth by a fixed hash. σ: the scoring unit in metres, set by height."))
    notes = ("Each photo comes with a rough position, and coarse searches a 5 kilometre circle around it. To test a wrong "
             "position we moved that centre 5.5 to 7.5 kilometres from the truth, so the true location is outside the "
             "circle, on 13 HyTES flights, 40 photos each, 520 photos, on the submitted code. 260 photos were still answered "
             "within 8 sigma, because from high up a photo covers kilometres of ground and the search reaches past the "
             "circle; 258 were returned as no match; 2 were wrong answers, 0.4 percent. "
             "IF PUSHED (do not volunteer): the full benchmark test also had 100 synthetic P4 photos and 40 synthetic "
             "FerraraIT photos; with them it is 660 photos and 6 wrong (P4 3, FerraraIT 1). Below 1 km, on separate "
             "low-height HyTES flights (TargetArea4, Suffolk, North Bakersfield), there were 3 more wrong answers, and the "
             "benchmark does not give how many photos were run. At low height the circle cannot reach the truth and a "
             "look-alike inside it can win, so a wrong prior is a real risk there. Not tested on d1 or d2. A 10 km circle "
             "was never tested: four times the area, time and look-alikes.")
    return slide("".join(b), notes)


EXTRA["CB13"] = c_cb13_slide()
EXTRA["CB14"] = c_cb14_slide()
EXTRA["CB15"] = c_cb15_slide()
EXTRA["CB18"] = c_cb18_slide()
