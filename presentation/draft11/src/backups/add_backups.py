"""Builds the backup slides of draft 10.

Reads ../../index.html, keeps the main slides and the Backup divider untouched, and replaces every slide after the divider
with the backups built here: a contents slide, then six sections. Safe to run again at any time.
../build10.py rewrites index.html with the older backups, so run this script after it.
"""
import os, re, html, json

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "..", "..", "index.html"), encoding="utf-8").read()
OUT = os.path.join(HERE, "..", "..", "index.html")

BK = 10  # data-mod of backup slides
LIME, OLD, GREY, RED, DARK = "var(--lime)", "#5E6F66", "#3A4644", "#D9534F", "#4F7A22"


def slide(body, notes, **d):
    attrs = "".join(f' data-{k}="{v}"' for k, v in d.items())
    return f'<section class="slide f" data-mod="{BK}"{attrs} data-notes="{html.escape(notes)}">\n{body}\n</section>'


def p(text, x, y, w, size=28, cls="", d=0.3, extra=""):
    return (f'<p class="{cls}" data-r="up" style="--d:{d}s;position:absolute;left:{x}px;top:{y}px;width:{w}px;'
            f'font-size:{size}px;line-height:1.3;margin:0;{extra}">{text}</p>')


def box(x, y, w, h, inner, d=0.3, on=False):
    return (f'<div class="card{" on" if on else ""}" data-r="up" style="--d:{d}s;left:{x}px;top:{y}px;width:{w}px;'
            f'height:{h}px;padding:24px 26px">{inner}</div>')


def hbar(x, y, total_w, h, segs, total, d=0.4, label_min=60):
    """Horizontal stacked bar. segs = [(value, colour, label_inside)]."""
    out, cx = [], x
    for i, (v, c, lab) in enumerate(segs):
        w = round(total_w * v / total)
        txt = (f'<span style="position:absolute;left:10px;top:50%;transform:translateY(-50%);font-size:24px;'
               f'font-weight:650;color:#07090A;white-space:nowrap">{lab}</span>') if (lab and w >= label_min) else ""
        out.append(f'<div data-r="grow" style="--d:{d + 0.12 * i:.2f}s;position:absolute;left:{cx}px;top:{y}px;'
                   f'width:{w}px;height:{h}px;background:{c}">{txt}</div>')
        cx += w
    return "".join(out)


def legend(x, y, items, size=24, gap=36):
    out = []
    for i, (c, lab) in enumerate(items):
        out.append(f'<div data-r="up" style="--d:0.3s;position:absolute;left:{x}px;top:{y + i * gap}px;display:flex;'
                   f'align-items:center;gap:12px;font-size:{size}px;color:var(--grey)">'
                   f'<span style="width:22px;height:22px;background:{c};display:inline-block"></span>{lab}</div>')
    return "".join(out)


def foot(text, top=960, size=24):
    return f'<p class="foot" data-r="up" style="--d:1.6s;top:{top}px;font-size:{size}px">{text}</p>'


# ============================================================ COARSE backups (COARSE-ALL.md, CB1-CB19)
COARSE = []

# ---- CB1. What does each search add?
b = ['<h2>Token search builds the list; <em>the vote helps</em></h2>']
b.append(p("Where the right place came from, 500 photos per set", 110, 300, 800, 26, "g"))
for i, (name, s) in enumerate([("dev1", (456, 22, 15, 7)), ("dev2", (387, 41, 63, 9))]):
    y = 360 + i * 120
    b.append(p(name, 110, y + 14, 100, 30))
    b.append(hbar(210, y, 680, 64, [(s[0], LIME, str(s[0])), (s[1], DARK, str(s[1])),
                                    (s[2], OLD, str(s[2])), (s[3], GREY, "")], 500, d=0.4 + i * 0.2))
b.append(legend(110, 620, [(LIME, "sure (z ≥ 6.1): token search's #1 right"),
                           (DARK, "unsure: token search's #1 came first"),
                           (OLD, "unsure: the vote's place came first"),
                           (GREY, "right place not in the list")]))
b.append(p("36 photos reached <b>only</b> through the vote: dev1 10 (40 points), dev2 26 (182 points)", 960, 300, 440, 24, "g"))
b.append(hbar(960, 400, 420, 64, [(28, LIME, "28"), (1, OLD, ""), (7, GREY, "≤ 7")], 36, d=0.8, label_min=40))
b.append(p("<b>28</b>: token list of the photo as logged had it (16 at rank 1)<br><b>1</b>: whole-view search needed (0 points)"
           "<br><b>≤ 7</b>: edge search the only source (≤ 26 points)", 960, 490, 440, 24, "g", d=1.0))
b.append(box(1430, 300, 390, 300,
             '<h3 style="font-size:30px">Whole view off</h3><p class="g" style="font-size:23px;line-height:1.35;margin:0">'
             'submitted code, 28.5 s<br>dev1 <b>4,804 → 4,784</b> (−20)<br>dev2 <b>4,521 → 4,524</b> (+3)<br>'
             'wrong answers 0 → 0<br>within noise</p>', d=1.0))
b.append(box(1430, 630, 390, 300,
             '<h3 style="font-size:30px">Edge search off</h3><p class="g" style="font-size:23px;line-height:1.35;margin:0">'
             'older pipeline, 3 Dec, dev2<br><b>4,147 → 4,113</b> (−34)<br>3 better, 7 worse<br>'
             'slowest 5 %: <b>22.8 → 26.6 s</b></p>', d=1.2))
b.append(p("When token search is sure, the other lists cannot change the list. When it is unsure, the token list of the "
           "photo as logged does most of the rescuing; edges and whole view add little on dev1 and dev2, and stay as "
           "independent evidence for a new map.", 110, 800, 1280, 26, d=1.4))
b.append(foot("Submitted code, A100 benchmark, search centre within 5 km of the truth. A place counts if within half the "
              "photo's shorter ground side of the truth. 95 % ranges: whole view off dev1 [−50, 0], dev2 [0, +9].", 990, 22))
COARSE.append(("CB1", slide("".join(b),
    "Backup: what each search adds. On 84 percent of photos token search is sure and the other two lists cannot change "
    "anything. On the unsure 16 percent, the vote put the right place in the list for 36 photos; for 28 of them the token "
    "list of the photo as logged already had it, whole view was needed once, and edges can be the only source on at most 7. "
    "Switching whole view off is noise: minus 20 and plus 3 points. If asked 'then why keep them': they are independent "
    "evidence for a new map and sensor, and edge search off in an older run lost 34 points and made the slowest photos slower.")))

# ---- CB2. Why DINOv2 patch search, not a place-recognition network alone?
b = ['<h2>Why patch search, <em>not a whole-view network</em></h2>']
b.append(p("Right place in the first 5, over the 5 km circle", 110, 300, 1000, 26, "g"))
groups = [("token search", .960, .896), ("BoQ alone", .542, .510), ("MegaLoc alone", .430, .354), ("BoQ + MegaLoc", .606, .554)]
base, H = 860, 460
b.append(f'<div style="position:absolute;left:110px;top:{base}px;width:1000px;height:2px;background:var(--line)"></div>')
for i, (name, a, c) in enumerate(groups):
    x = 140 + i * 245
    for j, (v, col) in enumerate([(a, LIME), (c, OLD)]):
        h = round(H * v)
        b.append(f'<div data-r="grow" style="--d:{0.4 + 0.15 * i:.2f}s;position:absolute;left:{x + j * 90}px;top:{base - h}px;'
                 f'width:80px;height:{h}px;background:{col};transform-origin:bottom"></div>')
        b.append(p(f"{v:.2f}".lstrip("0") if v < 1 else f"{v:.2f}", x + j * 90 - 10, base - h - 40, 100, 26, "num", 0.9,
                   "text-align:center"))
    b.append(p(name, x - 20, base + 14, 220, 24, "g", 0.5, "text-align:center"))
b.append(legend(820, 300, [(LIME, "dev1"), (OLD, "dev2")]))
cards = [("Earlier test, 3 Nov", "frozen networks, 500 real thermal photos on an optical map: token search within 8σ "
          "<b>0.928</b>, BoQ alone <b>0.086</b>"),
         ("Why block 9", "middle layers match across kinds of image (AnyLoc). On 200 Thermal-UAV photos, block 9's value "
          "vector put the right window first <b>0.945</b>; the block's output 0.485"),
         ("Why ViT-B", "base size, 86 M parameters. Small, Large and Giant were never compared: <b>not tested</b>")]
for i, (h, t) in enumerate(cards):
    b.append(box(1170, 290 + i * 215, 650, 195, f'<h3 style="font-size:28px">{h}</h3>'
                 f'<p class="g" style="font-size:23px;line-height:1.35;margin:0">{t}</p>', d=0.8 + 0.2 * i))
b.append(foot("A whole-view network squeezes the view into one list of numbers, so a 100 m photo (about 160 m of ground) loses "
              "its layout; patch search keeps where each thing sits. Under 150 m on dev1: token search 0.930, BoQ + MegaLoc "
              "0.422. Submitted code, A100 benchmark.", 950, 22))
COARSE.append(("CB2", slide("".join(b),
    "Backup: why our main search is DINOv2 patches and not a place-recognition network. Over a 5 km circle BoQ and MegaLoc "
    "put the right window in their top 5 for 35 to 61 percent of photos; token search for 90 to 96 percent. A whole-view "
    "network keeps one vector per view and loses the layout of small low photos. If asked about training them: we trained "
    "photo-side adapters on both and new heads; in the pipeline they were neutral or worse. If asked why ViT-B: not tested, "
    "say so.")))

# ---- CB3. Adapter W
b = ['<h2>Adapter W: <em>small gain, one −20 removed</em></h2>']
b.append(p("Points gained with W (95 % range)", 110, 300, 800, 26, "g"))
zero_x, scale = 420, 3.2   # px per point; axis −50 .. +100
b.append(f'<div style="position:absolute;left:{zero_x}px;top:360px;width:2px;height:260px;background:var(--grey)"></div>')
b.append(p("0", zero_x - 10, 625, 40, 22, "g"))
for i, (name, m, lo, hi) in enumerate([("dev1", 30, -14, 78), ("dev2", 18, -37, 79)]):
    y = 390 + i * 120
    b.append(p(name, 110, y + 6, 120, 30))
    b.append(f'<div data-r="grow" style="--d:{0.4 + 0.2 * i}s;position:absolute;left:{zero_x}px;top:{y}px;width:{round(m * scale)}px;'
             f'height:52px;background:{LIME}"></div>')
    b.append(f'<div data-r="fade" style="--d:1s;position:absolute;left:{zero_x + round(lo * scale)}px;top:{y + 24}px;'
             f'width:{round((hi - lo) * scale)}px;height:4px;background:var(--text)"></div>')
    b.append(p(f"+{m} &nbsp;<span class='g' style='font-size:22px'>[{lo}, +{hi}]</span>",
               zero_x + round(hi * scale) + 20, y + 6, 300, 30, "num lime", 1.1))
b.append(p("Every range includes 0: <b>within noise</b>. We say so.", 110, 660, 800, 28, d=1.2))
b.append(p("28 of 1,000 photos change (17 better, 11 worse) · removes the one wrong answer the pipeline gives without it "
           "(a dev2 photo at 1,057 m, 7.2 km off) · first place within 128 m: dev1 474 → 483, dev2 448 → 459 · time: none",
           110, 730, 820, 24, "g", d=1.3))
b.append(box(980, 300, 840, 250,
             '<h3 style="font-size:28px">Photo side only</h3><p class="g" style="font-size:24px;line-height:1.4;margin:0">'
             'photo → DINOv2 <b>+ W</b> (rank-4 LoRA, merged at load) → tokens<br>map → plain DINOv2 → stored tokens<br>'
             'retraining W never rebuilds the map; edge and whole-view search use plain DINOv2</p>', d=0.9))
b.append(box(980, 580, 840, 230,
             '<h3 style="font-size:28px">Trained on</h3><p class="g" style="font-size:24px;line-height:1.4;margin:0">'
             'HyTES and Thermal-UAV only, never dev1 or dev2; 240 steps, to raise z at the true place and lower it at '
             'look-alikes</p>', d=1.1))
b.append(foot("Submitted code with an answer limit of 120 s, so timing noise cannot change answers (why these points differ "
              "from the 28.5 s benchmark). Whether a dev1 check picked step 240 is not documented.", 950, 22))
COARSE.append(("CB3", slide("".join(b),
    "Backup: what fine-tuning DINOv2 for thermal bought. W adds 30 points on dev1 and 18 on dev2, but every 95 percent range "
    "includes zero, so it is within noise, and we say so. It removed the one wrong answer the pipeline makes without it, and "
    "costs no time. It is photo side only, trained on HyTES and Thermal-UAV, never on dev1 or dev2. If asked whether dev1 "
    "was used to pick the training step: not documented.")))

# ---- CB6. Look-alike ground
b = ['<h2>Look-alikes fool coarse <em>only when z is low</em></h2>']
b.append(p("Token search's #1, all 1,000 dev1 + dev2 photos, by confidence z", 110, 300, 1300, 26, "g"))
bands = [("z under 4", 8, 58), ("4 to 6.1", 59, 32), ("6.1 to 8", 161, 0), ("8 and up", 682, 0)]
for i, (name, r, w) in enumerate(bands):
    y = 370 + i * 105
    b.append(p(name, 110, y + 12, 200, 30))
    b.append(hbar(330, y, round(1.5 * (r + w)), 64, [(r, LIME, str(r)), (w, RED, str(w) if w else "")], r + w,
                  d=0.4 + 0.15 * i, label_min=44))
    b.append(p(f"{r + w}", 330 + round(1.5 * (r + w)) + 18, y + 14, 120, 28, "g", 0.9))
b.append(f'<div data-r="fade" style="--d:1.2s;position:absolute;left:110px;top:577px;width:1300px;height:3px;background:{LIME}"></div>')
b.append(p("below the line: z ≥ 6.1, coarse may answer on its own", 1000, 586, 420, 22, "lime", 1.2))
b.append(legend(1450, 370, [(LIME, "#1 is the right place"), (RED, "#1 is a far wrong place (a −20 if sent)")]))
b.append(box(1450, 480, 370, 330,
             '<p class="g" style="font-size:24px;line-height:1.4;margin:0">Highest z of any far-wrong #1: <b class="lime">5.31</b><br>'
             'far-wrong #1: dev1 22, dev2 68, median 4–5 km away<br>wrong answers sent from them: <b>0</b></p>', d=1.3))
b.append(foot("Fine matching found the right place for 64 of those 90; the rest ended as no match. Far = beyond 8σ and beyond "
              "half the photo's ground side. Two flights only; the truth-hidden tests are on the next coarse backup.", 950, 22))
COARSE.append(("CB6", slide("".join(b),
    "Backup: look-alike ground. On 9 percent of photos token search's first place is a far wrong place, but always with z "
    "below 5.31, under the 6.1 line where coarse may answer on its own. None of them became a wrong answer: fine matching "
    "found the right place for 64, the rest ended as no match. Above 6.1, z was never wrong on 843 photos. Caveat: two "
    "flights; truth-hidden tests are separate.")))


def table(x, y, w, head, rows, size=26, d=0.5, on=(), pad=""):
    """head = [str]; rows = [[str]]; first column left-aligned; rows whose index is in `on` get the lime marker."""
    th = "".join(f'<th style="{"text-align:left" if i == 0 else ""}">{h}</th>' for i, h in enumerate(head))
    trs = []
    for r, row in enumerate(rows):
        tds = "".join(f'<td style="{"text-align:left;" if i == 0 else ""}{pad}">{c}</td>' for i, c in enumerate(row))
        trs.append(f'<tr data-r="up" style="--d:{d + 0.12 * r:.2f}s"{" class=on" if r in on else ""}>{tds}</tr>')
    return (f'<table class="res" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;font-size:{size}px">'
            f'<thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>')


def sq(x, y, s, col, dashed=False, d=0.4, width=4):
    return (f'<div data-r="fade" style="--d:{d}s;position:absolute;left:{x}px;top:{y}px;width:{s}px;height:{s}px;'
            f'border:{width}px {"dashed" if dashed else "solid"} {col};box-sizing:border-box"></div>')


# ---- CB5. True spot near the edge of a window: the looks
b = ['<h2>Spot near the edge? <em>Four looks re-centre</em></h2>']
cx, cy, S, off = 470, 650, 250, 126      # #1 crop centre, crop side (px ≈ 1 m), diagonal offset per axis (≈ 160 m along the diagonal)
b.append(sq(cx - S // 2, cy - S // 2, S, LIME, False, 0.4, 5))
b.append(sq(cx - S // 2 + off, cy - S // 2 - off, S, "var(--text)", True, 0.8, 3))      # the one look that holds the spot
for k, (dx, dy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
    lx, ly = cx + dx * off, cy + dy * off
    ang = {(1, 1): 45, (-1, 1): 135, (-1, -1): 225, (1, -1): 315}[(dx, dy)]
    b.append(f'<div data-r="fade" style="--d:{0.5 + 0.1 * k:.1f}s;position:absolute;left:{cx}px;top:{cy}px;width:0;height:0">'
             f'<div style="position:absolute;left:0;top:0;width:{round(off * 1.414)}px;height:2px;background:var(--grey);'
             f'transform-origin:0 0;transform:rotate({ang}deg)"></div></div>')
    b.append(f'<div data-r="fade" style="--d:{0.5 + 0.1 * k:.1f}s;position:absolute;left:{lx - 8}px;top:{ly - 8}px;width:16px;'
             f'height:16px;background:var(--grey)"></div>')
b.append(f'<div style="position:absolute;left:{cx - 6}px;top:{cy - 6}px;width:12px;height:12px;background:{LIME}"></div>')
b.append(p("#1", cx - 60, cy - 16, 50, 26, "lime", 0.4))
tx, ty = cx + 98, cy - 92                   # true spot: near #1's edge, central in the upper-right look
b.append(f'<div data-r="fade" style="--d:0.9s;position:absolute;left:{tx - 11}px;top:{ty - 11}px;width:22px;height:22px;'
         f'border-radius:50%;background:#fff;border:4px solid {RED}"></div>')
b.append(p("true spot", tx - 40, ty + 18, 140, 22, "", 0.9))
b.append(p("160 m", cx + 40, cy + 70, 110, 22, "g", 0.7))
b.append(p("■ look centre", cx + 170, cy + 200, 220, 22, "g", 0.7))
b.append(p("dashed: that look's crop; the spot is near its middle", cx + 270, cy - 250, 190, 20, "g", 0.8))
b.append(p("Fine matching checks #1's crop and four crops moved 160 m along the diagonals; the crop with most agreeing point "
           "pairs wins.", 110, 300, 800, 24, "g", 0.3))
b.append(p("<b class='lime'>z ≥ 6.1</b>: the list is #1 + these 4 only<br><b>z &lt; 6.1</b>: the 4 looks sit at places 6–9",
           110, 900, 800, 24, "", 1.0))
b.append(p("Paired test that set this layout (older end-term pipeline, 60 s limit, 500 photos per row)", 960, 290, 860, 22, "g"))
b.append(table(960, 370, 860, ["Condition", "points", "better / worse", "wrong"],
               [["dev2, clean", "+48", "28 / 16", "0 → 0"],
                ["dev2, heading 10° + size 10 %", "+78", "–", "0 → 0"],
                ["dev2, truth hidden 1 km away", "+30", "4 / 1", "2 → 1"],
                ["dev1, clean", "+63", "–", "0 → 0"],
                ["dev1, with errors", "+48", "–", "4 → 4"]], size=24, d=0.6))
b.append(p("Gain is on sure photos: +51 of +76 points came from z ≥ 6.1, where a look's crop replaced #1's answer with a "
           "better-centred one (median error 24 m → 14 m on the photos it fixed).", 960, 720, 860, 23, "", 1.3))
b.append(p("Looks at the end of the list instead of the top: about −40 on dev1. 160 m is set by hand (just past half of "
           "fine's 256 m crop); looks at 5 % of the footprint landed farther off on HyTES (66 worse, 18 better).",
           960, 840, 860, 22, "g", 1.4))
b.append(foot("Older pipeline evidence, labelled as such. First added 9 Nov: held-out 0.599 → 0.625 (p = 0.005), wrong 7 → 4. "
              "PARAM 817548, 817607 (4 Dec); board J0080–J0084; gain split from an earlier Kaggle run. Looks on / off on the "
              "submitted code: not run.", 990, 20))
COARSE.append(("CB5", slide("".join(b),
    "Backup: what if coarse is a little off and the true spot sits near the edge of #1's crop. Fine matching also checks four "
    "crops moved 160 metres along the diagonals and keeps the one with most agreeing point pairs. In the paired test that set "
    "this layout it gained 30 to 78 points and added no wrong answer; with the truth hidden 1 km away wrong answers fell from 2 "
    "to 1. Most of the gain is on sure photos, where a better-centred crop cut the error. If asked why 160 m: set by hand, just "
    "past half of the 256 m crop; a footprint-scaled version lost. Honest: this is the older end-term pipeline; looks on/off "
    "was not rerun on the submitted code.")))

# ---- CB7. Why up to 30 places
b = ['<h2>Why up to 30 places: <em>the tail is nearly free</em></h2>']
b.append(p("Where the right place first sits in the list, 500 photos per set", 110, 300, 1100, 26, "g"))
cats = [("slot 1", 483, 457), ("2–5", 8, 30), ("6–9", 0, 0), ("10–30", 2, 4), ("not in list", 7, 9)]
base, ppx = 840, 12                          # px per photo; slot 1 is cut (broken bar)
b.append(f'<div style="position:absolute;left:110px;top:{base}px;width:1100px;height:2px;background:var(--line)"></div>')
for i, (name, a, c) in enumerate(cats):
    x = 150 + i * 215
    for j, (v, col) in enumerate([(a, LIME), (c, OLD)]):
        h = 400 if v > 40 else max(round(v * ppx), 2)
        b.append(f'<div data-r="grow" style="--d:{0.4 + 0.12 * i:.2f}s;position:absolute;left:{x + j * 80}px;top:{base - h}px;'
                 f'width:70px;height:{h}px;background:{col};transform-origin:bottom"></div>')
        b.append(p(str(v), x + j * 80 - 15, base - h - 40, 100, 26, "num", 0.9, "text-align:center"))
    b.append(p(name, x - 30, base + 12, 210, 24, "g", 0.5, "text-align:center"))
b.append(f'<div style="position:absolute;left:140px;top:600px;width:170px;height:14px;background:var(--bg);'
         f'transform:skewY(-8deg)"></div>')       # break mark on the cut slot-1 bars
b.append(p("bars at slot 1 cut; scale is the same for the rest", 110, 890, 700, 20, "g", 0.9))
for (x0, x1, lab, col) in [(140, 800, "places 1–9: main pass", LIME), (790, 960, "10–30: only if 1–9 gave nothing", "var(--grey)")]:
    b.append(f'<div data-r="fade" style="--d:1.1s;position:absolute;left:{x0}px;top:370px;width:{x1 - x0 - 20}px;height:14px;'
             f'border:3px solid {col};border-bottom:none"></div>')
    b.append(p(lab, x0, 334, x1 - x0 + 200, 22, "", 1.1, f"color:{col}"))
b.append(legend(1000, 440, [(LIME, "dev1"), (OLD, "dev2")]))
b.append(box(1250, 300, 570, 210,
             '<p class="g" style="font-size:24px;line-height:1.4;margin:0">Right place within the first 9: <b>491 / 487</b><br>'
             'within all 30: <b>493 / 491</b><br>slots 10–30 earned <b>0</b> points on dev1 and <b>26</b> on dev2 '
             '(3 photos at 1.7–2 km)</p>', d=1.0))
b.append(box(1250, 540, 570, 260,
             '<p class="g" style="font-size:24px;line-height:1.4;margin:0">A list longer than 9 exists only when token search '
             'is unsure: 44 dev1, 113 dev2 photos. Places 10–30 run only if time remains, so the tail costs time only on '
             'photos that would otherwise be no match. Older replay (376 photos): places 21–30 added no new photo.</p>', d=1.2))
b.append(foot("Submitted code, A100 benchmark, 28.5 s. A place counts if within half the photo's shorter ground side of the truth.",
              990, 22))
COARSE.append(("CB7", slide("".join(b),
    "Backup: why up to 30 places. Almost every right place is at slot 1, and 491 of 500 on dev1 are within the first 9. "
    "Places 10 to 30 exist only when token search is unsure and run only if time remains, so they cost time only on photos "
    "that would otherwise be no match. They found 6 photos, 3 answered, 26 points on dev2. Why not 100: in an older replay "
    "places 21 to 30 added no new photo, and every place costs fine-matching seconds.")))

# ---- CB8. Recall by height; what the finer level does
b = ['<h2>Recall by height: <em>low photos still in the list</em></h2>']
bands8 = [("dev1", "100–150", 287, 79, .923, .976, .983, .923), ("dev1", "150–300", 123, 164, 1, 1, 1, 1),
          ("dev1", "300–351", 90, 230, 1, 1, 1, 1), ("dev2", "100–150", 40, 69, .975, 1, 1, .975),
          ("dev2", "150–300", 70, 161, 1, 1, 1, 1), ("dev2", "300–1k", 199, 377, .985, 1, 1, .985),
          ("dev2", "1–2 km", 159, 829, .711, .956, .950, .692), ("dev2", "2 km +", 32, 1209, .438, .938, .875, .344)]
base, H = 790, 360
b.append(f'<div style="position:absolute;left:110px;top:{base}px;width:1240px;height:2px;background:var(--line)"></div>')
for i, (ds, band, n, rad, t1, inl, inl128, t128) in enumerate(bands8):
    x = 130 + i * 152 + (30 if ds == "dev2" else 0)
    for j, (v, v128, col) in enumerate([(t1, t128, OLD), (inl, inl128, LIME)]):
        h, h128 = round(H * v), round(H * v128)
        b.append(f'<div data-r="grow" style="--d:{0.4 + 0.08 * i:.2f}s;position:absolute;left:{x + j * 56}px;top:{base - h}px;'
                 f'width:50px;height:{h}px;background:{col};transform-origin:bottom"></div>')
        b.append(f'<div data-r="fade" style="--d:1.1s;position:absolute;left:{x + j * 56 - 4}px;top:{base - h128 - 2}px;'
                 f'width:58px;height:4px;background:var(--text)"></div>')
        if v < 1:
            b.append(p(f"{v:.2f}".lstrip("0"), x + j * 56 - 20, base - h - 34, 90, 20, "", 0.9, "text-align:center"))
    b.append(p(f"{band}<br><span class='g'>{n} · {rad} m</span>", x - 20, base + 10, 150, 20, "", 0.5, "text-align:center"))
for ds, x0, x1 in [("dev1", 120, 570), ("dev2", 580, 1350)]:
    b.append(p(ds, x0, base + 76, x1 - x0, 24, "g", 0.5, "text-align:center;border-top:2px solid var(--line);padding-top:6px"))
b.append(p("Height above ground, m · under each: photos · median hit radius", 110, 300, 1240, 24, "g"))
for k, (c, lab, w) in enumerate([(OLD, "token search's #1 right", 22), (LIME, "right place in the list", 22),
                                  ("var(--text)", "tick: same with a fixed 128 m hit radius", 5)]):
    b.append(f'<div data-r="up" style="--d:0.3s;position:absolute;left:{110 + k * 360}px;top:340px;display:flex;'
             f'align-items:center;gap:12px;font-size:22px;color:var(--grey)">'
             f'<span style="width:22px;height:{w}px;background:{c};display:inline-block"></span>{lab}</div>')
b.append(box(1390, 300, 430, 330,
             '<h3 style="font-size:28px">Lowest and highest</h3><p class="g" style="font-size:22px;line-height:1.4;margin:0">'
             '100–150 m on dev1: in the list <b>0.976</b> (0.983 at 128 m); the misses are 7 photos at 100–126 m, all no '
             'match.<br>2 km and up: in the list 0.938, but token #1 alone is weak (0.344 at 128 m); the vote carries it.</p>',
             d=1.0))
b.append(box(1390, 650, 430, 260,
             '<h3 style="font-size:28px">Finer map level</h3><p class="g" style="font-size:22px;line-height:1.4;margin:0">'
             'Under 1 km the photo is also searched one level finer, but that list only votes: it can act on at most '
             '36 photos (z &lt; 6.1). 134 of 287 dev1 photos at 100–150 m are already on the finest level.</p>', d=1.2))
b.append(p("What helps low photos: the ×1.07 size version (dev1's height bias; at rank 1 it fixes 12 photos and breaks 5). "
           "What helps high photos: the vote.", 110, 920, 1240, 22, "", 1.3))
b.append(foot("Submitted code, A100 benchmark. Hit = within half the photo's shorter ground side (the radius under each band). "
              "dev2 stops at 2,017 m; recall at 3 km is on HyTES (next backup). Finer level on / off: not rerun.", 990, 20))
COARSE.append(("CB8", slide("".join(b),
    "Backup: does coarse work for low and high photos. At 100 to 150 m a photo covers only about 160 by 128 m, yet the right "
    "place is in the list for 97.6 percent of dev1; the 7 misses are at 100 to 126 m and all ended as no match, not wrong. At "
    "2 km and up token search's first place is weak, but the vote still puts the right place in the list for 94 percent "
    "(88 percent with a fixed 128 m radius). If asked about the finer map level: it only votes, so it can act only on photos with z under 6.1 (d1 44, d2 113) "
    "; its old evidence predates the z gate. If asked about 3 km: dev2 stops at 2 km; HyTES is on the next backup.")))


# ============================================================ slides from Haiku-written JSON (<section>_text.json)
SERIES_COL = [LIME, OLD, DARK, GREY, "#A9C97A"]


def _num(v):
    try:
        return float(str(v).replace(",", "").replace("−", "-").replace("+", "").rstrip("%s"))
    except ValueError:
        return None


def _fmt(v, dec=None):
    if dec is not None and isinstance(v, (int, float)) and 0 <= v <= 1:
        return f"{v:.{dec}f}"
    return str(v)


def _dec(c):
    """If every value in a chart is a fraction 0..1, return the longest decimal count used, else None."""
    vs = [v for s in c["series"] for v in s["values"]]
    if vs and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in vs):
        return max(len(str(v).split(".")[1]) if "." in str(v) else 0 for v in vs) or None
    return None


def _legend_row(x, y, names):
    out, cx = [], x
    for k, n in enumerate(names):
        out.append(f'<div style="position:absolute;left:{cx}px;top:{y}px;display:flex;align-items:center;gap:10px;'
                   f'font-size:20px;color:var(--grey);white-space:nowrap"><span style="width:18px;height:18px;'
                   f'background:{SERIES_COL[k % 5]};display:inline-block"></span>{n}</div>')
        cx += 11 * len(n) + 70
    return "".join(out)


def chart_bars(c, x, y, w, h):
    """Vertical grouped bars (one group per category, one bar per series), zero line handles negatives."""
    out = [p(c.get("title", ""), x, y, w, 24, "g")]
    cats, ser = c["categories"], c["series"]
    vals = [[_num(v) for v in s["values"]] for s in ser]
    flat = [v for row in vals for v in row if v is not None] or [1]
    lo, hi = min(0, min(flat)), max(0, max(flat))
    top, bot = y + 90, y + h - (100 if c.get("note") else 70)                     # plot area (leave room for value labels and category labels)
    span = (hi - lo) or 1
    zero = top + (bot - top) * hi / span
    out.append(f'<div style="position:absolute;left:{x}px;top:{round(zero)}px;width:{w}px;height:2px;background:var(--line)"></div>')
    gw = w / len(cats)
    bw = min(90, (gw - 30) / len(ser))
    for i, cat in enumerate(cats):
        gx = x + i * gw + (gw - bw * len(ser)) / 2
        for j, s in enumerate(ser):
            v = vals[j][i] if i < len(vals[j]) else None
            if v is None:
                continue
            bh = max(abs(v) / span * (bot - top), 2)
            by = zero - bh if v >= 0 else zero
            col = RED if (v < 0 and "point" in c.get("unit", "")) else SERIES_COL[j % 5]
            out.append(f'<div style="position:absolute;left:{gx + j * bw:.0f}px;top:{by:.0f}px;width:{bw - 6:.0f}px;'
                       f'height:{bh:.0f}px;background:{col}"></div>')
            ly = by - 30 if v >= 0 else by + bh + 4
            fs = 20 if bw >= 60 else (15 if bw >= 48 else 13)
            out.append(p(_fmt(s["values"][i], _dec(c)), gx + j * bw - 20, ly + (20 - fs), bw + 34, fs, "", 0,
                         "text-align:center;font-weight:650"))
        out.append(p(cat, x + i * gw + 4, bot + 10, gw - 8, 19 if len(cats) > 4 else 21, "g", 0,
                     "text-align:center;line-height:1.15"))
    if len(ser) > 1:
        out.append(_legend_row(x, y + 38, [s["name"] for s in ser]))
    if c.get("note"):
        out.append(p(c["note"], x, y + h - 26, w, 19, "g"))
    return "".join(out)


def chart_stacked(c, x, y, w, h):
    """One horizontal stacked bar per series; categories are the segments."""
    out = [p(c.get("title", ""), x, y, w, 24, "g")]
    cats, ser = c["categories"], c["series"]
    if all(len(s["values"]) == 1 for s in ser):
        mx = max(_num(s["values"][0]) or 0 for s in ser) or 1
        rh = min(48, (h - 100) / len(ser) - 14)
        for i, s in enumerate(ser):
            v = _num(s["values"][0]) or 0
            ry = y + 50 + i * (rh + 14)
            out.append(p(s["name"], x, ry + rh / 2 - 13, 220, 22))
            bw = round((w - 330) * v / mx)
            out.append(f'<div style="position:absolute;left:{x + 230}px;top:{ry:.0f}px;width:{bw}px;height:{rh:.0f}px;'
                       f'background:{LIME}"></div>')
            out.append(p(f'{s["values"][0]} {c.get("unit", "")}', x + 240 + bw, ry + rh / 2 - 13, 160, 22, "", 0,
                         "font-weight:650"))
        if c.get("note"):
            out.append(p(c["note"], x, y + h - 26, w, 19, "g"))
        return "".join(out)
    rh = min(70, (h - 140) / max(len(ser), 1) - 20)
    for i, s in enumerate(ser):
        vs = [_num(v) or 0 for v in s["values"]]
        tot = sum(vs) or 1
        ry = y + 50 + i * (rh + 24)
        out.append(p(s["name"], x, ry + rh / 2 - 14, 160, 24))
        out.append(hbar(x + 170, round(ry), w - 170, round(rh),
                        [(v, SERIES_COL[k % 5], _fmt(s["values"][k])) for k, v in enumerate(vs)], tot, label_min=50))
    ly = y + 50 + len(ser) * (rh + 24) + 6
    out.append("".join(
        f'<div style="position:absolute;left:{x + (k % 3) * 330}px;top:{ly + (k // 3) * 30}px;display:flex;align-items:center;'
        f'gap:10px;font-size:20px;color:var(--grey)"><span style="width:18px;height:18px;background:{SERIES_COL[k % 5]};'
        f'display:inline-block"></span>{cat}</div>' for k, cat in enumerate(cats)))
    if c.get("note"):
        out.append(p(c["note"], x, y + h - 26, w, 19, "g"))
    return "".join(out)


def chart_table(c, x, y, w, h):
    rows = [[s["name"]] + [str(v) for v in s["values"]] for s in c["series"]]
    head = c["categories"]
    if len(head) == len(rows[0]) - 1:
        head = [""] + head
    compact = len(rows) > 8 or (h and h < 400)
    size = 19 if compact or len(rows) > 6 else 22
    out = [p(c.get("title", ""), x, y, w, 24, "g"),
           table(x, y + 40, w, head, rows, size=size, d=0, pad="padding:5px 12px" if compact else "")]
    if c.get("note") and h:
        head_lines = max(len(str(h)) // 18 + 1 for h in head)
        out.append(p(c["note"], x, y + 40 + 50 + 22 * head_lines + len(rows) * (39 if compact else 56), w, 17, "g"))
    return "".join(out)


def slide_from_json(key, j):
    # heading = the question the slide answers; nothing else above the content
    b = [f'<h2 style="font-size:46px;line-height:1.15;max-width:1700px">{j.get("question", "")}</h2>']
    charts = j.get("charts", [])
    if len(charts) == 1 and charts[0].get("kind") == "table":
        c = charts[0]
        b.append(chart_table(c, 110, 280, 1700, 0))
        rows = len(c["series"])
        qy = 280 + 44 + 50 + rows * (38 if rows > 8 else 56) + 20
        if c.get("note"):
            b.append(p(c["note"], 110, qy - 6, 1700, 19, "g"))
            qy += 40
        qs = j.get("contentions", [])
        cw = 1700 // max(len(qs), 1)
        for i, x in enumerate(qs):
            b.append(f'<div style="position:absolute;left:{110 + i * cw}px;top:{qy}px;width:{cw - 40}px">'
                     f'<p style="margin:0;font-size:20px;line-height:1.3">•&nbsp; {x["a"]}</p></div>')
        b.append(foot(j.get("footnote", ""), 1015, 19))
        return slide("".join(b), j.get("notes", ""))
    L, R = (110, 1000), (1050, 1810)                  # left: charts · right: contentions
    ch_h = 640 / max(len(charts), 1)
    for i, c in enumerate(charts):
        fn = {"table": chart_table, "stacked_bar": chart_stacked}.get(c.get("kind"), chart_bars)
        b.append(fn(c, L[0], 290 + i * ch_h, L[1] - L[0], ch_h - 20))
    qa = "".join(f'<p style="margin:0 0 14px;font-size:20px;line-height:1.3;color:var(--text);padding-left:18px;'
                 f'text-indent:-18px">•&nbsp; {x["a"]}</p>' for x in j.get("contentions", []))
    st = j.get("side_text", [])
    side = "".join(f'<p class="g" style="margin:0 0 5px;font-size:16px;line-height:1.25">{t}</p>' for t in st[:6])
    if st[6:]:                                          # what does not fit goes to the speaker notes
        j = dict(j, notes=j.get("notes", "") + " Also: " + " ".join(st[6:]))
    b.append(f'<div style="position:absolute;left:{R[0]}px;top:290px;width:{R[1] - R[0]}px">'
             f'<p class="g" style="margin:0 0 12px;font-size:19px;letter-spacing:.06em;text-transform:uppercase">'
             f'</p>{qa}{side}</div>')
    b.append(foot(j.get("footnote", ""), 1012, 16))
    return slide("".join(b), j.get("notes", ""))


def load_json_slides(name, bucket):
    path = os.path.join(HERE, f"{name}_text.json")
    if os.path.exists(path):
        import json
        for k, j in json.load(open(path, encoding="utf-8")).items():
            bucket[:] = [(kk, v) for kk, v in bucket if kk != k]      # JSON version replaces a hand-built one
            bucket.append((k, slide_from_json(k, j)))


load_json_slides("coarse", COARSE)


# ============================================================ clean design (prototype, 12 Dec): question heading,
# big horizontal bar panels, one short caption per panel, one footnote line. No paragraphs.
def panel(x, y, w, title, rows, caption, unit="", rh=84, gap=30):
    """rows = [(label, value, shown_text, colour)]; negatives grow left of a zero line."""
    out = [f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;font-size:26px;color:var(--grey)">{title}</p>']
    lab_w, val_w = 300, 110
    area = w - lab_w - val_w
    vals = [r[1] for r in rows]
    lo, hi = min(0, min(vals)), max(0, max(vals))
    span = (hi - lo) or 1
    zero = x + lab_w + area * (-lo) / span
    top = y + (100 if len(title) * 13 > w else 60)
    out.append(f'<div style="position:absolute;left:{zero:.0f}px;top:{top - 10}px;width:2px;'
               f'height:{len(rows) * (rh + gap) + 4}px;background:var(--grey)"></div>')
    for i, (lab, v, txt, col) in enumerate(rows):
        ry = top + i * (rh + gap)
        bw = max(abs(v) / span * area, 4)
        bx = zero if v >= 0 else zero - bw
        out.append(f'<p style="position:absolute;left:{x}px;top:{ry + 24}px;width:{lab_w - 20}px;margin:0;font-size:24px;'
                   f'line-height:1.15">{lab}</p>')
        out.append(f'<div style="position:absolute;left:{bx:.0f}px;top:{ry}px;width:{bw:.0f}px;height:{rh}px;background:{col}"></div>')
        tx = bx + bw + 14 if v >= 0 else zero + 14
        al = "left"
        out.append(f'<p style="position:absolute;left:{tx:.0f}px;top:{ry + 22}px;width:{val_w}px;margin:0;font-size:30px;'
                   f'font-weight:700;text-align:{al}">{txt}</p>')
    cy = top + len(rows) * (rh + gap) + 20
    out.append(f'<p style="position:absolute;left:{x}px;top:{cy}px;width:{w}px;margin:0;font-size:28px;line-height:1.3">{caption}</p>')
    return "".join(out)


def clean_slide(question, stat, panels, footnote, notes):
    b = [f'<h2 style="font-size:52px;line-height:1.15;max-width:1700px">{question}</h2>']
    if stat:
        big, rest = stat
        b.append(f'<p style="position:absolute;left:110px;top:270px;margin:0;font-size:30px">'
                 f'<span style="font-size:64px;font-weight:700;color:var(--lime);vertical-align:-6px">{big}</span>&nbsp; {rest}</p>')
    y = 400 if stat else 300
    w = (1700 - 90 * (len(panels) - 1)) // len(panels)
    for i, pn in enumerate(panels):
        b.append(panel(110 + i * (w + 90), y, w, *pn))
    b.append(f'<p style="position:absolute;left:110px;top:1000px;width:1700px;margin:0;font-size:19px;color:var(--grey)">{footnote}</p>')
    return slide("".join(b), notes)


import random


def three_searches_cards(y=250):
    """Three looping animated cards: how token search, edge search and BoQ + MegaLoc compare a photo with the map."""
    rnd = random.Random(7)
    terr = ["#24312b", "#33463b", "#4a6352", "#1c2421", "#5f7350", "#3b4f3a"]
    cols, rows_, c = 12, 6, 25
    cell = [[rnd.choice(terr) for _ in range(cols)] for _ in range(rows_)]
    mx, my, pc, pr = 170, 10, 7, 2                  # map origin; the photo is map cells cols 7-10, rows 2-4
    tok = []
    for r in range(rows_):
        for k in range(cols):
            tok.append(f'<rect x="{mx + k * c}" y="{my + r * c}" width="{c - 2}" height="{c - 2}" fill="{cell[r][k]}"/>')
    for r in range(3):
        for k in range(4):
            tok.append(f'<rect x="{10 + k * c}" y="{45 + r * c}" width="{c - 2}" height="{c - 2}" fill="{cell[pr + r][pc + k]}"/>')
    tok.append('<text x="58" y="138" fill="#9aa5a0" font-size="15" text-anchor="middle">photo</text>')
    tok.append(f'<text x="{mx + 150}" y="178" fill="#9aa5a0" font-size="15" text-anchor="middle">map</text>')
    tok.append(f'<rect class="tk-frame" x="0" y="0" width="{4 * c - 2}" height="{3 * c - 2}" fill="none" stroke="#8CC63F" '
               f'stroke-width="4"/>')
    edge = ['<rect x="10" y="35" width="110" height="80" fill="#151b19" stroke="#3a4644"/>',
            '<rect x="170" y="10" width="320" height="150" fill="#151b19" stroke="#3a4644"/>']
    shapes = ['M15,95 C40,70 70,80 115,45', 'M40,45 h35 v30 h-35 z']
    for d in shapes:
        edge.append(f'<path class="ed-draw" d="{d}" fill="none" stroke="#e8ece9" stroke-width="3"/>')
        edge.append(f'<path class="ed-draw" d="{d}" transform="translate(220,20)" fill="none" stroke="#e8ece9" stroke-width="3"/>')
    for d in ['M180,30 L300,42 L480,22', 'M400,150 C420,100 450,90 485,60', 'M420,110 h40 v30 h-40 z', 'M190,140 L250,150']:
        edge.append(f'<path class="ed-draw" d="{d}" fill="none" stroke="#6f7c77" stroke-width="3"/>')
    edge.append('<rect class="ed-frame" x="230" y="55" width="110" height="80" fill="rgba(140,198,63,.12)" stroke="#8CC63F" stroke-width="4"/>')
    edge.append('<text x="65" y="138" fill="#9aa5a0" font-size="15" text-anchor="middle">photo</text>')
    edge.append('<text x="330" y="178" fill="#9aa5a0" font-size="15" text-anchor="middle">map</text>')
    vec = [rnd.choice(["#8CC63F", "#4F7A22", "#5E6F66", "#A9C97A", "#2f3b36"]) for _ in range(8)]
    boq = [f'<rect x="10" y="40" width="90" height="70" fill="{terr[2]}"/>',
           '<rect x="22" y="52" width="30" height="22" fill="#33463b"/><rect x="58" y="80" width="30" height="20" fill="#1c2421"/>',
           '<text x="55" y="132" fill="#9aa5a0" font-size="15" text-anchor="middle">photo</text>',
           '<path d="M104,75 L120,75" stroke="#9aa5a0" stroke-width="3"/>']
    boq += [f'<rect class="bq-vec" x="{124 + i * 13}" y="65" width="12" height="22" fill="{v}"/>' for i, v in enumerate(vec)]
    boq.append('<text x="176" y="108" fill="#9aa5a0" font-size="14" text-anchor="middle">one summary</text>')
    for w in range(4):
        wx = 250 + w * 62
        bar = vec if w == 2 else [rnd.choice(["#8CC63F", "#4F7A22", "#5E6F66", "#A9C97A", "#2f3b36"]) for _ in range(8)]
        boq.append(f'<rect x="{wx}" y="20" width="54" height="44" fill="{rnd.choice(terr)}"/>')
        boq += [f'<rect x="{wx + i * 6.6:.1f}" y="72" width="6" height="16" fill="{v}"/>' for i, v in enumerate(bar)]
    boq.append('<rect class="bq-hl" x="0" y="0" width="60" height="76" fill="none" stroke="#8CC63F" stroke-width="4"/>')
    boq.append('<text x="370" y="112" fill="#9aa5a0" font-size="15" text-anchor="middle">map windows, one summary each</text>')
    css = """<style>
.s3 svg{overflow:visible}
.tk-frame{animation:tk 6s ease-in-out infinite}
@keyframes tk{0%{transform:translate(170px,10px)}25%{transform:translate(220px,85px)}50%{transform:translate(295px,10px)}
 72%,100%{transform:translate(345px,60px);fill:rgba(140,198,63,.25)}}
.ed-draw{stroke-dasharray:400;stroke-dashoffset:400;animation:ed 6s linear infinite}
@keyframes ed{0%{stroke-dashoffset:400}45%,100%{stroke-dashoffset:0}}
.ed-frame{opacity:0;animation:edf 6s linear infinite}
@keyframes edf{0%,55%{opacity:0}65%,100%{opacity:1}}
.bq-vec{transform-box:fill-box;transform-origin:left;animation:bqv 6s ease-out infinite}
@keyframes bqv{0%{transform:scaleX(0)}20%,100%{transform:scaleX(1)}}
.bq-hl{animation:bqh 6s ease-in-out infinite}
@keyframes bqh{0%,25%{transform:translate(247px,16px)}40%{transform:translate(309px,16px)}55%{transform:translate(371px,16px)}
 65%{transform:translate(433px,16px)}80%,100%{transform:translate(371px,16px);fill:rgba(140,198,63,.2)}}
</style>"""
    cards = [("Token search (DINOv2)", "compares small patches of the photo with patches of the map", tok,
              "the main search: decides alone when it is confident"),
             ("Edge search", "compares outlines: roads, field borders, buildings", edge,
              "uses edge direction, not brightness: unchanged when heat flips dark ↔ bright"),
             ("BoQ + MegaLoc", "compare one summary of the whole photo with one per map window", boq,
              "whole-view summary: small local changes matter less")]
    out = [css]
    for i, (t, sub, svg, why) in enumerate(cards):
        x = 110 + i * 580
        out.append(f'<div class="card s3" style="left:{x}px;top:{y}px;width:540px;height:340px;padding:20px 20px">'
                   f'<h3 style="font-size:30px;margin:0 0 4px">{t}</h3>'
                   f'<p style="margin:0 0 6px;font-size:20px;line-height:1.25;color:var(--grey)">{sub}</p>'
                   f'<svg width="440" height="167" viewBox="0 0 500 190">{"".join(svg)}</svg>'
                   f'<p style="margin:6px 0 0;font-size:21px;line-height:1.25;color:var(--lime)">{why}</p></div>')
    return "".join(out)


def wrrf_diagram(x, y):
    """Five ranked lists (green = true location) merged by WRRF into one list; green ends on top."""
    lists = [("Token", "×2", 3), ("BoQ+MegaLoc<br>", "×2", 2), ("Edge<br>fine", "×1", 1),
             ("Edge<br>coarse", "×1", 2), ("Edge<br>structural", "×1", 4)]
    out = [f'<p style="position:absolute;left:{x}px;top:{y}px;margin:0;font-size:28px">'
           f'<b>WRRF</b> merges five lists on the other 16 %</p>',
           f'<p style="position:absolute;left:{x}px;top:{y + 40}px;margin:0;font-size:22px;color:var(--grey)">'
           f'each place gets &nbsp;<b style="color:var(--text)">Σ w / (60 + rank)</b>&nbsp; over the lists it is on</p>']
    sy, sq_h, sq_g = y + 84, 28, 6
    for i, (name, w, hit) in enumerate(lists):
        cx = x + i * 112
        for r in range(4):
            col = LIME if r + 1 == hit else OLD
            out.append(f'<div style="position:absolute;left:{cx}px;top:{sy + r * (sq_h + sq_g)}px;width:78px;height:{sq_h}px;'
                       f'background:{col};font-size:18px;line-height:{sq_h}px;text-align:center;color:#111">{r + 1}</div>')
        out.append(f'<p style="position:absolute;left:{cx - 10}px;top:{sy + 4 * (sq_h + sq_g) + 4}px;width:98px;margin:0;'
                   f'font-size:17px;line-height:1.15;text-align:center">{name} <b>{w}</b></p>')
    ax = x + 5 * 112 + 4
    out.append(f'<p style="position:absolute;left:{ax}px;top:{sy + 30}px;margin:0;font-size:54px;color:var(--grey)">→</p>')
    mx = ax + 80
    for r in range(4):
        col = LIME if r == 0 else OLD
        out.append(f'<div class="wr-m" style="position:absolute;left:{mx}px;top:{sy + r * (sq_h + sq_g)}px;width:110px;'
                   f'height:{sq_h}px;background:{col};font-size:18px;line-height:{sq_h}px;text-align:center;color:#111">{r + 1}</div>')
    out.append(f'<p style="position:absolute;left:{mx - 20}px;top:{sy + 4 * (sq_h + sq_g) + 4}px;width:150px;margin:0;'
               f'font-size:18px;line-height:1.15;text-align:center">one list,<br>up to 30</p>')
    out.append(f'<div style="position:absolute;left:{mx - 10}px;top:{y + 44}px;display:flex;align-items:center;'
               f'gap:10px;font-size:18px;color:var(--grey)"><span style="width:18px;height:18px;background:{LIME};'
               f'display:inline-block"></span>true location</div>')
    out.append(f'<p style="position:absolute;left:{x}px;top:{sy + 4 * (sq_h + sq_g) + 58}px;margin:0;font-size:24px">'
               f'→ put the true location back in the list for <b class="num" style="font-size:32px;color:var(--lime)">36</b>'
               f' photos (d1 10 · d2 26)</p>')
    return "".join(out)


def stat_box(x, y, w, h, title, big, line, sub):
    return box(x, y, w, h,
               f'<h3 style="font-size:26px;margin:0 0 10px">{title}</h3>'
               f'<p style="margin:0;font-size:24px;line-height:1.35"><b class="num" style="font-size:56px;color:var(--lime)">{big}</b>'
               f'&nbsp; {line}</p><p style="margin:10px 0 0;font-size:21px;line-height:1.3;color:var(--grey)">{sub}</p>', d=0)


def cb1_slide():
    b = ['<h2 style="font-size:52px;line-height:1.15;max-width:1700px">Coarse runs three searches: is the extra complexity worth it?</h2>']
    b.append(three_searches_cards(212))
    b.append('<p style="position:absolute;left:110px;top:566px;width:1700px;margin:0;font-size:28px">'
             '<span style="font-size:56px;font-weight:700;color:var(--lime);vertical-align:-6px">84 %</span>&nbsp; of photos '
             '(843 of 1,000, d1 + d2): token search is confident and decides alone; its #1 was right on all 843.</p>')
    b.append('<p style="position:absolute;left:110px;top:630px;width:1700px;margin:0;font-size:25px;color:var(--grey)">'
             'Coarse cannot lose the true location: fine matching only searches the places coarse hands it.</p>')
    b.append(wrrf_diagram(110, 684))
    b.append(stat_box(1000, 684, 385, 285, "BoQ + MegaLoc windows off", "−33", "points",
                      "d1 −30 · d2 −3, submitted code<br>95 %: −70 to −3"))
    b.append(stat_box(1425, 684, 385, 285, "Edge search off", "−34", "points",
                      "slowest 5 % of photos:<br><b style=\"color:var(--text)\">22.8 s → 26.6 s</b><br>d2, 500 photos"))
    b.append('<p style="position:absolute;left:110px;top:1006px;width:1700px;margin:0;font-size:18px;color:var(--grey)">'
             'd1, d2: 500 photos each, A100. BoQ + MegaLoc map windows off: submitted code. Edge search off: d2, earlier pipeline.</p>')
    notes = ("Coarse runs three searches because each reads the photo differently: token search (DINOv2) matches the layout "
             "of small patches and is the main search; edge search matches edge direction, not brightness, so a heat flip "
             "between dark and bright does not change it; BoQ and MegaLoc match one summary of the whole view. Coarse cannot "
             "lose the true location, because fine matching only searches the places coarse hands it, so when token search "
             "is unsure we want independent evidence, also for a new map and sensor. On 84 percent of d1 and d2 photos (843 "
             "of 1,000) token search is confident (z at least 6.1) and its first place was right on all 843, so it decides "
             "alone. On the other 16 percent, WRRF, weighted reciprocal-rank fusion, merges five lists: token search on the "
             "photo as logged (weight 2), BoQ plus MegaLoc (weight 2), and three edge lists, fine, coarse and structural "
             "(weight 1 each). Each place gets w over 60 plus its rank from every list it is on; ranks, not scores, because "
             "the searches score on different scales; the 60 makes agreement between lists count more than any one list's "
             "order. WRRF put the true location back in the list for 36 photos (d1 10, d2 26). Switching off the BoQ plus "
             "MegaLoc list on the submitted code cost 33 points on d1 plus d2 (d1 minus 30, d2 minus 3; 95 percent range "
             "minus 70 to minus 3), no new wrong answers. Switching off edge search on 500 d2 photos cost 34 points and the "
             "slowest 5 percent went from 22.8 to 26.6 seconds. "
             "IF PUSHED (do not volunteer): the BoQ plus MegaLoc test used a 120 second answer limit, not 28.5, and only 4 "
             "photos changed; with BoQ and MegaLoc fully unloaded at 28.5 seconds it was d1 minus 20, d2 plus 3. Of the 36 "
             "rescued, 28 were on token search's own photo-as-logged list, edge search was the only source for up to 7, BoQ "
             "plus MegaLoc for 1. The edge-off run (3 Dec) was on the earlier pipeline, not the submitted code. No run has "
             "compared the three searches under image noise.")
    return slide("".join(b), notes)

def vbars(x, y, w, h, groups, series, top=1.0, fmt=lambda v: f"{v * 100:.0f} %"):
    """Grouped vertical bars. groups = [label], series = [(name, colour, [values])]."""
    out = []
    base = y + h
    gw = w / len(groups)
    bw = min(90, (gw - 50) / len(series))
    out.append(f'<div style="position:absolute;left:{x}px;top:{base}px;width:{w}px;height:2px;background:var(--grey)"></div>')
    for g, lab in enumerate(groups):
        gx = x + g * gw + (gw - bw * len(series)) / 2
        for k, (_, col, vals) in enumerate(series):
            v = vals[g]
            bh = v / top * (h - 50)
            bx = gx + k * bw
            out.append(f'<div style="position:absolute;left:{bx:.0f}px;top:{base - bh:.0f}px;width:{bw - 8:.0f}px;height:{bh:.0f}px;'
                       f'background:{col}"></div>')
            out.append(f'<p style="position:absolute;left:{bx - 10:.0f}px;top:{base - bh - 38:.0f}px;width:{bw + 12:.0f}px;margin:0;'
                       f'font-size:26px;font-weight:700;text-align:center">{fmt(v)}</p>')
        out.append(f'<p style="position:absolute;left:{x + g * gw:.0f}px;top:{base + 12}px;width:{gw:.0f}px;margin:0;font-size:23px;'
                   f'line-height:1.2;text-align:center">{lab}</p>')
    return "".join(out)


def legend_inline(x, y, items):
    return "".join(f'<div style="position:absolute;left:{x + i * 150}px;top:{y}px;display:flex;align-items:center;gap:10px;'
                   f'font-size:22px;color:var(--grey)"><span style="width:20px;height:20px;background:{c};display:inline-block">'
                   f'</span>{n}</div>' for i, (n, c) in enumerate(items))


def patch_vs_summary(x, y, w, h):
    """Card: token search keeps one token per patch at its place; BoQ/MegaLoc squeeze the view into one vector (animated)."""
    rnd = random.Random(3)
    terr = ["#24312b", "#33463b", "#4a6352", "#1c2421", "#5f7350", "#3b4f3a"]
    cells = [rnd.choice(terr) for _ in range(9)]
    c = 34
    svg1 = [f'<rect x="{10 + (i % 3) * c}" y="{10 + (i // 3) * c}" width="{c - 3}" height="{c - 3}" fill="{cells[i]}"/>' for i in range(9)]
    svg1.append('<path d="M120,60 L160,60" stroke="#9aa5a0" stroke-width="3"/>')
    svg1 += [f'<rect class="pv-tok" style="animation-delay:{i * 0.25:.2f}s" x="{175 + (i % 3) * c}" y="{10 + (i // 3) * c}" '
             f'width="{c - 3}" height="{c - 3}" fill="none" stroke="#8CC63F" stroke-width="3"/>' for i in range(9)]
    svg1 += [f'<text x="{175 + (i % 3) * c + 15}" y="{10 + (i // 3) * c + 22}" fill="#c9d1cd" font-size="13" '
             f'text-anchor="middle">t{i + 1}</text>' for i in range(9)]
    svg2 = [f'<rect class="pv-sq" style="--dx:{165 + i * 14 - (10 + (i % 3) * c)}px;--dy:{44 - (10 + (i // 3) * c)}px" '
            f'x="{10 + (i % 3) * c}" y="{10 + (i // 3) * c}" width="{c - 3}" height="{c - 3}" fill="{cells[i]}"/>' for i in range(9)]
    svg2.append('<path d="M120,60 L160,60" stroke="#9aa5a0" stroke-width="3"/>')
    svg2.append('<rect x="163" y="42" width="130" height="36" fill="none" stroke="#8CC63F" stroke-width="3"/>'
                '<text x="228" y="100" fill="#9aa5a0" font-size="14" text-anchor="middle">one vector</text>')
    css = """<style>
.pv-tok{opacity:0;animation:pvt 5s linear infinite}
@keyframes pvt{0%{opacity:0}8%,100%{opacity:1}}
.pv-sq{animation:pvs 5s ease-in-out infinite}
@keyframes pvs{0%,20%{transform:none}60%,100%{transform:translate(var(--dx),var(--dy)) scale(.4,.9)}}
</style>"""
    return (css + f'<div class="card" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;padding:22px 24px">'
            f'<h3 style="font-size:28px;margin:0 0 14px">What each one keeps of the photo</h3>'
            f'<div style="display:flex;align-items:center;gap:16px"><svg width="300" height="120" viewBox="0 0 300 120">{"".join(svg1)}</svg>'
            f'<p style="margin:0;font-size:22px;line-height:1.3"><b>Token search</b><br><span class="g">one token per patch, each at its place</span></p></div>'
            f'<div style="display:flex;align-items:center;gap:16px;margin-top:10px"><svg width="300" height="120" viewBox="0 0 300 120">{"".join(svg2)}</svg>'
            f'<p style="margin:0;font-size:22px;line-height:1.3"><b>BoQ + MegaLoc</b><br><span class="g">one vector for the whole view</span></p></div>'
            f'<p style="margin:14px 0 0;font-size:22px;line-height:1.3;color:var(--lime)">One vector loses where things sit in a small view; '
            f'patch search keeps it.</p></div>')


def cb2_slide():
    b = ['<h2 style="font-size:52px;line-height:1.15;max-width:1700px">Why is token search the main search, not BoQ + MegaLoc?</h2>']
    b.append('<p style="position:absolute;left:110px;top:225px;margin:0;font-size:28px">True location in the first 5 places</p>')
    b.append(legend_inline(620, 230, [("d1", LIME), ("d2", DARK)]))
    b.append(vbars(110, 300, 940, 560, ["Token search<br>(DINOv2)", "BoQ<br>alone", "MegaLoc<br>alone", "BoQ +<br>MegaLoc"],
                   [("d1", LIME, [0.96, 0.542, 0.43, 0.606]), ("d2", DARK, [0.896, 0.51, 0.354, 0.554])]))
    b.append(patch_vs_summary(1110, 225, 700, 440))
    low = [("d1, 287 photos", 0.93, 0.422), ("d2, 40 photos", 0.975, 0.275)]
    rows = []
    for i, (lab, t, q) in enumerate(low):
        ry = 760 + i * 110
        rows.append(f'<p style="position:absolute;left:1110px;top:{ry}px;margin:0;font-size:22px;color:var(--grey)">{lab}</p>')
        for k, (v, col, name) in enumerate([(t, LIME, "Token search"), (q, OLD, "BoQ + MegaLoc")]):
            yy = ry + 32 + k * 34
            rows.append(f'<div style="position:absolute;left:1290px;top:{yy}px;width:{v * 280:.0f}px;height:28px;background:{col}"></div>'
                        f'<p style="position:absolute;left:{1300 + v * 280:.0f}px;top:{yy - 2}px;margin:0;font-size:22px">'
                        f'<b>{v * 100:.0f} %</b> <span class="g">{name}</span></p>')
    b.append('<p style="position:absolute;left:1110px;top:700px;margin:0;font-size:28px">Low flights, under 150 m: first 5</p>')
    b.append("".join(rows))
    b.append('<p style="position:absolute;left:110px;top:960px;width:940px;margin:0;font-size:24px">'
             'BoQ + MegaLoc stay in as a backup list for WRRF (slide @@Coarse runs three searches: is the ext@@).</p>')
    b.append('<p style="position:absolute;left:110px;top:1006px;width:1700px;margin:0;font-size:18px;color:var(--grey)">'
             'd1, d2: 500 photos each, submitted code, A100; search centre within 5 km of the truth. '
             'Hit: within half the photo\'s shorter ground side.</p>')
    notes = ("Place-recognition networks like BoQ and MegaLoc are built for this, so the question is fair. The design reason: "
             "they squeeze the whole view into one vector, and a low photo covers only about 160 metres of ground, so one "
             "vector loses where things sit; token search keeps one DINOv2 token per patch at its place and slides the "
             "photo's tokens over the map's. The measurement, on the submitted code: the true location is in token search's "
             "first 5 places for 96 percent of d1 and 90 percent of d2 photos; BoQ and MegaLoc together reach 61 and 55 "
             "percent. Under 150 metres the gap is widest: 93 against 42 percent on d1 (287 photos), 98 against 28 percent on "
             "d2 (40 photos). First place only: token search 96 and 86 percent, BoQ plus MegaLoc 43 and 25. They are still "
             "useful as a second opinion, so they feed WRRF (slide @@Coarse runs three searches: is the ext@@). "
             "IF PUSHED (do not volunteer): we used DINOv2 Base (ViT-B); Small did worse (slide @@Why DINOv2-B, read at block 9@@), Large and Giant were never compared. We "
             "retrained BoQ and MegaLoc heads on 25 Nov; in the pipeline that was neutral or worse on d1 (minus 0.010 to "
             "minus 0.026), so the shipped version keeps only small photo-side adapters. Block 9 was chosen on a probe on "
             "200 Thermal-UAV photos.")
    return slide("".join(b), notes)


PROTO = {"CB1": cb1_slide(), "CB2": cb2_slide()}
# hand-built slides in separate files: each file fills EXTRA[key] = slide html (and may add new keys, e.g. CB20)
EXTRA = {}
DROP = set()
import glob as _glob
for _f in sorted(_glob.glob(os.path.join(HERE, "coarse_slides_*.py"))):
    exec(open(_f, encoding="utf-8").read(), globals())
PROTO.update(EXTRA)
_have = {k for k, _ in COARSE}
COARSE[:] = [(k, PROTO.get(k, v)) for k, v in COARSE] + [(k, v) for k, v in PROTO.items() if k not in _have]
COARSE[:] = [kv for kv in COARSE if kv[0] not in DROP]
COARSE.sort(key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0))


# ============================================================ assemble
COARSE.sort(key=lambda t: (int(re.sub(r"\D", "", t[0])), t[0]))
STATIC = lambda h: re.sub(r' data-r="[^"]*"', "", h)   # backups are static: no reveal animations
for _f in sorted(_glob.glob(os.path.join(HERE, "sections_*.py"))):
    exec(open(_f, encoding="utf-8").read(), globals())

MARK = 'data-bk="q" '   # marks the slides built here, so a re-run replaces only these
secs = re.findall(r"<section.*?</section>", SRC, re.S)
_div = [i for i, s in enumerate(secs) if re.match(r'<section class="[^"]*\bs-div\b', s)]
assert _div, "expected a Backup divider"
new = [s for s in secs if MARK not in s]   # every slide not built here (main slides, the team's own backups), exactly as in index.html
kept = len(new)
GROUPS = [("Coarse retrieval", [t for _, t in COARSE]), ("Fine matching", FINE_MATCH), ("Abstention", ABSTAIN),
          ("Answer correction", FINE_POS), ("Data and preprocessing", DATA_PREP), ("Edge: Jetson Orin NX", EDGE_BK)]
_h2 = lambda t: re.search(r"<h2[^>]*>(.*?)</h2>", t, re.S).group(1)
_plain = lambda t: re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", _h2(t)))).strip()

# ---- the team's own backups (team_backups.json, cut from index.html on 12 Dec), each placed next to our slide on the same question
TEAM = json.load(open(os.path.join(HERE, "team_backups.json"), encoding="utf-8"))
_teamset = set()
for _t in TEAM:
    _hit = [(k, i) for k, (_, g) in enumerate(GROUPS) for i, t in enumerate(g) if _plain(t).startswith(_t["anchor"])]
    assert len(_hit) == 1, (_t["anchor"], _hit)
    _k, _i = _hit[0]
    GROUPS[_k][1].insert(_i + (_t["where"] == "after"), _t["html"])
    _teamset.add(_t["html"])

# ---- numbers kept from the team slides that repeated ours: added to our slide's notes ("before" = ahead of IF PUSHED)
NOTE_ADD = {
    "Why switch matchers at 1 km": ("The low adapter against the thermal base: +0.013 on our own 1,551 held-out photos below 1 km, +0.005 on 2,257 "
                                    "Thermal-UAV test photos, and −0.024 on 377 held-out photos at 1 km and above, which is why it stops at 1 km.", "before"),
    "When LoFTR finds nothing": ("The MIND descriptor as a second matcher placed 998 instead of 846 of 1,260 HyTES pairs, but gave 4 wrong answers.", "before"),
    "The median error is 21 m": ("On d1 the errors are smaller: median 4.0 metres below 300 metres and 4.5 metres from 300 metres to 1 kilometre.", "before"),
    "Why a bar of 145 pairs": ("Look-alikes accepted on copies with the true place removed: 19 at a bar of 100, 13 at 145, 7 at 200, 4 at 250.", "end"),
    "Why hand fine matching up to 30": ("In the answer-rule replay, 3,733 photos including copies with the true place removed, where any answer counts −20, "
                                        "keeping places 10 to 30 netted −15 points.", "end"),
    "How far do you trust the match's tilt": [("Over whole sets the blend gains most on d2, from 0.809 to 0.904 (main slide 10); "
                                              "no gain on Thermal-UAV, whose camera points straight down. "
                                              "Why the IMU's error is one fixed value: the flight logs give the angles but no accuracy for each photo, and the test drone is unknown, "
                                              "so one value is used for every photo. What changes per photo is u, from that photo's own match. Only the ratio matters: "
                                              "the blend acts as if the IMU tilt were good to about a quarter of a degree, one over the square root of 17.49.", "before"),
                                             ("Real IMU error does vary by drone, height and manoeuvre. Even a perfect weight for every single photo would gain at most about "
                                              "95 points, on d2's photos above 1 kilometre.", "end")],
    "Does the 6.1 bar on z hold on other flights": ("In a replay of the answer rules, 6.0 and 6.1 give the same answers. 6.5 may score a little more there, "
                                                    "but it was not checked on fresh flights, so we kept 6.1.", "end"),
    "Which answer rules earn their place": ("These effects come from replaying full logs, in which every candidate was matched, with one rule changed; "
                                            "they are not separate end-to-end runs. The veto's effect is measured the same way. The 95 percent ranges resample photos, "
                                            "not flights, so ranges by flight would be wider.", "end"),
    "Why ask for 1.5 times more pairs below 1 km": ("In a replay, 1.25 times scored a little higher than 1.5 with the same number of look-alikes. "
                                                    "We kept 1.5 for the test with the true place removed, where it halves the wrong answers on Thermal-UAV, 8 to 4.", "end"),
    "Answers rescued from below the bar": ("The z-rescue's bar of 5 is a cautious choice from a sweep of 3.5 to 6.0: 4.0 and 4.5 scored slightly more, within noise. "
                                           "The near-miss second look matches a crop 1.5 times the predicted footprint; 1.5 was not swept. A sweep needs a new run, "
                                           "because crops of other sizes were never matched; only near-miss photos reach this step.", "end"),
    "From 0.884 to 0.967": ("The first-run median here, 24.8 seconds, is over these 500 d1 photos; main slide 11's 25.3 seconds is over a different photo set.", "before"),
    "Does the time hold for every photo": ("468 of the 500 photos finished in under 20 seconds, all answered; the 13 that ran past 26 seconds all ended as "
                                           "no match. Our first board run had 24 photos over 30 seconds; none now.", "before"),
    "Preprocessing a big map takes hours": ("Measured on our own maps: dev1 15.6 GB in 2.97 hours for 890 km², dev2 7.8 GB in 0.48 hours for 430 km², "
                                            "so 17.5 and 18.0 MB per km², as the size model predicts.", "before"),
    "What did earlier coarse pipelines try": ("Also dropped earlier: new descriptor heads (own top-5 0.835, d1 −0.010 to −0.026); no inverted-heat versions "
                                              "(12 versions, 7.35 against 7.50 points per photo); looks at 5 % of the footprint (farther from the truth on 66 "
                                              "photos against 18).", "before"),
}


def _add_note(t):
    for pre, items in NOTE_ADD.items():
        if _plain(t).startswith(pre):
            m = re.search(r'data-notes="([^"]*)"', t)
            n = html.unescape(m.group(1))
            for txt, where in (items if isinstance(items, list) else [items]):
                if where == "before" and "IF PUSHED" in n:
                    n = n.replace("IF PUSHED", txt + " IF PUSHED", 1)
                elif "IF PUSHED" in n or where == "before":
                    n = n.rstrip() + " " + txt
                else:
                    n = n.rstrip() + " IF PUSHED (do not volunteer): " + txt
            return t[:m.start(1)] + html.escape(n, quote=True) + t[m.end(1):]
    return t


_hits = {pre for pre in NOTE_ADD for _, g in GROUPS for t in g if _plain(t).startswith(pre)}
assert _hits == set(NOTE_ADD), set(NOTE_ADD) - _hits
for _, g in GROUPS:
    g[:] = [_add_note(t) for t in g]

# ---- no dates on any slide (speaker notes keep them)
_D = r"\d{1,2}(?:\s?[–-]\s?\d{1,2})?\s(?:Nov|Dec|NOV|DEC)(?:ember|EMBER)?\b(?:\s20\d\d)?"


def _nodate_text(x):
    x = re.sub(r"\s*(?:[,;·]\s*)?" + _D + r"\s?[–-]\s?" + _D, "", x)
    x = re.sub(r"\(\s*" + _D + r"\s*,\s*", "(", x)
    x = re.sub(r"\s*\(\s*" + _D + r"\s*\)", "", x)
    x = re.sub(r"\s*(?:[,;·]\s*)?(?:on |from |since )?" + _D, "", x)
    for pat, rep in [(r"\blate November\b", "earlier"), (r"\bin November\b", "earlier"), (r"\bNovember,", "earlier pipeline,"),
                     (r"\bNovember\b", "earlier"), (r"\bDecember\b", "later")]:
        x = re.sub(pat, rep, x)
    x = re.sub(r",\s*([.)])", r"\1", x)
    x = re.sub(r":\s*,\s*", ": ", x).replace("data and date", "data").replace("pipeline and date", "pipeline")
    return x


def nodates(t):
    parts = re.split(r'(data-notes="[^"]*"|<script.*?</script>|<style.*?</style>)', t, flags=re.S)
    return "".join(p if i % 2 else re.sub(r">([^<]*)<", lambda m: ">" + _nodate_text(m.group(1)) + "<", p) for i, p in enumerate(parts))


LINK ='onclick="event.stopPropagation()" style="color:inherit;text-decoration:none;'   # a click jumps instead of going to the next slide


def _section_label(k):
    """Top left of every slide built here: the section it belongs to; a click goes to that section's list."""
    return (f'<a href="#{_start[k]}" {LINK}position:absolute;left:270px;top:66px;z-index:3;font-size:22px;letter-spacing:.06em;color:var(--lime)">'
            f'{k + 1} · {GROUPS[k][0]}</a>')


def _divider(k):
    name, group = GROUPS[k]
    per = -(-len(group) // 2) if len(group) > 7 else len(group)
    rows = ""
    for n, t in enumerate(group):
        two = len(group) > 7
        rows += (f'<a href="#{_start[k] + 1 + n}" {LINK}position:absolute;left:{110 + (n // per) * 870 if two else 110}px;top:{270 + (n % per) * 66}px;'
                 f'width:{830 if two else 1700}px;display:flex;gap:22px;font-size:{23 if two else 30}px;line-height:1.25;border-top:1px solid var(--line);padding-top:12px">'
                 f'<b style="color:var(--lime);width:52px;flex:none">{_start[k] + 1 + n}</b><span>{_h2(t)}</span></a>')
    return (f'<section class="slide f s-sec" data-mod="{BK}" data-notes="Section divider: {name}. Click a question to jump to it.">\n'
            f'<h2>{k + 1} · <span class="hi">{name}</span></h2>{rows}\n</section>')


def _contents():
    rows = [(f"{k + 1} · {g[0]}", _start[k], _start[k] + len(g[1])) for k, g in enumerate(GROUPS)]
    b = "".join(f'<a href="#{a}" {LINK}position:absolute;left:110px;top:{290 + n * 110}px;width:1700px;display:flex;justify-content:space-between;'
                f'font-size:40px;font-weight:600;border-top:1px solid var(--line);padding-top:22px"><span>{t}</span>'
                f'<span style="color:var(--lime)">{a}–{z}</span></a>' for n, (t, a, z) in enumerate(rows))
    return (f'<section class="slide f s-sec" data-mod="{BK}" data-notes="Contents of the backup slides. Click a section to jump to its list of questions.">\n'
            f'<h2>Backup slides by <span class="hi">section</span></h2>{b}\n</section>')


_start, _n = [], kept + 2          # slide number of each divider; the contents slide is kept + 1
for _, g in GROUPS:
    _start.append(_n)
    _n += len(g) + 1
_mark = lambda t: t.replace("<section ", "<section " + MARK, 1)
new.append(_mark(_contents()))
for k, (name, group) in enumerate(GROUPS):
    new.append(_mark(_divider(k)))
    new += [_mark(t if t in _teamset else STATIC(t)).replace("</section>", _section_label(k) + "</section>") for t in group]
    print(f"{name:24s} divider {_start[k]}, questions {_start[k] + 1}-{len(new)}")
_title = [re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", m.group(1)))) if (m := re.search(r"<h2[^>]*>(.*?)</h2>", t, re.S)) else "" for t in new]


def _ref(m):
    """@@start of a title@@ in a slide or its notes becomes that slide's number."""
    hit = [i + 1 for i, t in enumerate(_title) if t.startswith(html.unescape(m.group(1)))]
    assert len(hit) == 1, (m.group(1), hit)
    return str(hit[0])


new = [re.sub(r"@@(.+?)@@", _ref, t) for t in new]
new = [nodates(t) for t in new]
head = SRC[:SRC.index(secs[0])]
tail = SRC[SRC.index(secs[-1]) + len(secs[-1]):]
open(OUT, "w", encoding="utf-8").write(head + "\n\n".join(new) + tail)
print(f"{len(new)} slides: {kept} main slides kept from index.html, {len(TEAM)} team backups placed by question, {len(new) - kept - 1 - len(GROUPS)} question backups, 1 contents slide, {len(GROUPS)} dividers")
