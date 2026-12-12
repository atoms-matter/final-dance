"""Example draft: insert six "follow one photo" slides into the main flow of index.html and renumber every slide reference.

One real photo (dev2 frame 7332d21a, Pokhran, 106.5 m) is followed through the pipeline. Each example slide shows what happened
to it at that step, with numbers from its logged run, and three "What if...?" cards that point to the backup slide answering them.

Numbers: param-logs/exhaustive/full_log/dev2_exact.jsonl (the_chosen_one_final 4fea84d, every candidate matched), this frame.
Run once on a fresh index.html (it refuses to run twice).
"""
import html
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
IDX = os.path.join(HERE, "..", "..", "index.html")
src = open(IDX, encoding="utf-8").read()
assert "data-ex=" not in src, "example slides already inserted"

PIECES = re.split(r"(<section.*?</section>)", src, flags=re.S)
secs = [x for x in PIECES if x.startswith("<section")]
N0 = len(secs)


def title_of(x):
    m = re.search(r"<h2[^>]*>(.*?)</h2>", x, re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip() if m else ""


# ---------------------------------------------------------------- layout helpers
def t(x, y, w, s, size=24, col="var(--text)", extra=""):
    return (f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;font-size:{size}px;'
            f'line-height:1.3;color:{col};{extra}">{s}</p>')


def img(f, x, y, w, h, extra=""):
    return (f'<img src="assets/{f}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
            f'object-fit:contain;border:1px solid var(--line);{extra}">')


def fact(x, y, w, big, label):
    return (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px">'
            f'<p style="margin:0;font-size:54px;font-weight:700;color:var(--lime);line-height:1.05">{big}</p>'
            f'<p style="margin:6px 0 0;font-size:21px;line-height:1.3;color:var(--text)">{label}</p></div>')


def whatifs(cards, x=1010, y=250, w=800):
    out = [t(x, y, w, "What if…?", 30, "var(--lime)", "font-weight:700")]
    yy = y + 60
    for q, a, ref in cards:
        out.append(f'<div class="card" style="left:{x}px;top:{yy}px;width:{w}px;height:212px;padding:20px 24px">'
                   f'<p style="margin:0;font-size:25px;font-weight:700;line-height:1.25">{q}</p>'
                   f'<p style="margin:10px 0 0;font-size:21px;line-height:1.35;color:var(--grey)">{a}</p>'
                   f'<p style="position:absolute;right:22px;bottom:14px;margin:0;font-family:var(--mono);font-size:18px;'
                   f'color:var(--lime)">→ backup @@{ref}@@</p></div>')
        yy += 232
    return "".join(out)


KICK = "Following one photo · step {} of 6 · Pokhran photo 7332, 106.5 m up"
SRC = ("This photo's numbers: logged run of the final settings, in which every candidate place was matched; "
       "error measured against the true drone position.")


def ex_slide(mod, k, title, left, cards, notes):
    body = [f'<h2 style="font-size:50px;line-height:1.15;max-width:1700px">{title}</h2>',
            t(110, 196, 1700, KICK.format(k), 21, "var(--grey)", "font-family:var(--mono)"),
            left, whatifs(cards), t(110, 1010, 1700, SRC, 17, "var(--grey)")]
    return (f'<section class="slide f" data-mod="{mod}" data-ex="{k}" data-notes="{html.escape(notes, quote=True)}">\n'
            + "".join(body) + "\n</section>")


def rank_rows(x, y, rows):
    """rows: (label, rank text, z or None, on). Bar length = z (max 14)."""
    out = []
    for i, (lab, rk, z, on) in enumerate(rows):
        yy = y + i * 62
        out.append(t(x, yy + 4, 300, lab, 22))
        if z is not None:
            wpx = int(360 * z / 14)
            out.append(f'<div style="position:absolute;left:{x + 310}px;top:{yy + 6}px;width:{wpx}px;height:26px;'
                       f'background:{"var(--lime)" if on else "#5f6d6a"}"></div>')
            out.append(t(x + 318 + wpx, yy + 5, 120, f"z {z:.1f}", 19, "var(--grey)"))
        out.append(t(x + 560, yy + 2, 250, rk, 26, "var(--lime)" if on else "var(--grey)", "font-weight:700;text-align:right"))
    return "".join(out)


def check_row(x, y, w, ok, head, sub):
    mark = "✓" if ok else "✗"
    return (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;border-top:1px solid var(--line);padding-top:14px">'
            f'<span style="position:absolute;left:0;top:10px;font-size:44px;color:var(--lime);font-weight:700">{mark}</span>'
            f'<p style="margin:0 0 0 70px;font-size:27px;font-weight:700">{head}</p>'
            f'<p style="margin:6px 0 0 70px;font-size:21px;color:var(--grey);line-height:1.3">{sub}</p></div>')


ARROW = '<p style="position:absolute;left:{}px;top:{}px;margin:0;font-size:56px;color:var(--lime)">→</p>'

# ---------------------------------------------------------------- the six slides
E = {}

E[4] = ex_slide(2, 1, "Our photo: what arrives, and how is it made ready?",
    img("d2_raw.png", 110, 270, 380, 304) + ARROW.format(510, 370) + img("d2_warp.png", 590, 260, 320, 320)
    + t(110, 586, 380, "as taken", 20, "var(--grey)") + t(590, 590, 330, "tilt removed, north-up, map's scale", 20, "var(--grey)")
    + fact(110, 680, 260, "106.5 m", "height above take-off, logged")
    + fact(390, 680, 250, "5.2°", "lean of the camera, from the IMU")
    + fact(660, 680, 260, "79 km²", "search circle, 5 km around the given position"),
    [("What if the photo's pixel size (GSD) does not match the map's?",
      "We rescale the photo to the map's metres per pixel using its height. Coarse also tries 3 sizes, and fine matching "
      "retries an unanswered photo at 1.5× coarser.", "A photo between two zoom levels"),
     ("What if the logged height is off?",
      "Height above ground comes from the terrain map, and the match measures its own scale. Here: 102.8 m measured vs "
      "106.5 m logged, 3.5 % apart, inside the 20 % we accept.", "What if the ground is hilly"),
     ("What if the logged heading is off?",
      "Coarse searches 18 versions of the photo: 3 headings × 3 sizes × 2 heat directions.", "What do the 18 photo versions fix")],
    "We follow one real photo through the whole pipeline. It was taken over Pokhran, 106 and a half metres above take-off, "
    "with the camera leaning about 5 degrees. Before any search, we remove that lean, turn the photo north-up and scale it to "
    "the map's pixel size, using the height. It may be anywhere in a 5 kilometre circle around the given position, 79 square "
    "kilometres. On the right, what happens if the inputs are off: pixel size, height or heading. "
    "IF PUSHED (do not volunteer): the numbers are from a logged run of the final settings in which every candidate place "
    "was matched, so its times are not the board's.")

E[5] = ex_slide(3, 2, "Our photo in coarse: which searches found the right place?",
    t(110, 262, 800, "Rank of the right place in each list", 24, "var(--text)", "font-weight:700")
    + rank_rows(110, 312, [("Token search", "#1", 11.2, True), ("CFOG fine", "#1", 13.4, True),
                           ("CFOG coarse", "#1", 6.4, True), ("CFOG structural", "#1", 10.2, True),
                           ("BoQ + MegaLoc", "#1", 4.4, True)])
    + t(110, 640, 800, "Inside BoQ + MegaLoc, each model alone", 22, "var(--grey)")
    + rank_rows(110, 684, [("BoQ alone", "not in top 20", None, False), ("MegaLoc alone", "#6", None, False)])
    + t(110, 830, 800, "z: how far the best place stands above the 200 best, in standard deviations.", 20, "var(--grey)"),
    [("What if the photo looks nothing like the map: night, flipped heat?",
      "CFOG compares edge directions and ignores whether an edge goes dark-to-bright. Here CFOG was the most "
      "confident search, z 13.4.", "Heat looks different at night"),
     ("What if one model misses the place?",
      "The searches vote. Here BoQ alone missed it and MegaLoc put it 6th; searched together they put it 1st.",
      "Why use BoQ and MegaLoc together"),
     ("What if look-alike ground scores high?",
      "Token search's adapter is trained to push look-alike peaks down, so the true place stands out.",
      "Can look-alike ground make token search")],
    "Now coarse retrieval on our photo. All five lists put the right place first. Token search was sure, z of 11.2; the edge "
    "search, CFOG, was the most sure at 13.4. The interesting line is BoQ and MegaLoc: each model alone missed or ranked it "
    "sixth, but searched together they put it first. That is why we run them together, and why we have three searches: each "
    "fails in different conditions. "
    "IF PUSHED (do not volunteer): the separate BoQ and MegaLoc lists are logged for analysis; the pipeline uses them together.")

E[6] = ex_slide(3, 3, "Our photo after the vote: where does fine matching look?",
    img("d2_peaks_poster.png", 110, 262, 800, 500)
    + t(110, 770, 800, "Token search's best places for this photo; #1 in orange.", 20, "var(--grey)")
    + fact(110, 830, 250, "7 m", "from #1 to the true spot")
    + fact(390, 830, 250, "z 11.2", "above the 6.1 bar: trust #1")
    + fact(660, 830, 260, "5 crops", "#1 and its 4 diagonal looks"),
    [("What if the right place is not #1?",
      "When z is below 6.1, fine matching gets up to 30 places, best first.", "Why hand fine matching up to 30 places"),
     ("What if #1 is a little off-centre?",
      "Fine matching also tries 4 crops shifted 160 m along the diagonals, so an off-centre spot is still inside one.",
      "What if the true spot falls at the edge"),
     ("What if fine matching then finds nothing?",
      "With z of 6.1 or more, coarse's #1 can be the answer on its own. For this photo it alone would have scored "
      "10 points.", "Does the 6.1 bar on z hold")],
    "The five lists are merged by rank. For our photo the winner is 7 metres from the true spot, and z is 11.2, well above "
    "our bar of 6.1, so we trust it and send only number one and its four diagonal looks to fine matching. If z were lower, "
    "fine matching would get up to 30 places. "
    "IF PUSHED (do not volunteer): the 7 metres is coarse's own place, before fine matching.")

E[8] = ex_slide(4, 4, "Our photo in fine matching: how many points agree?",
    img("d2_match.png", 110, 262, 800, 375)
    + t(110, 645, 800, "LoFTR pairs between our photo and the map crop; RANSAC keeps the pairs that agree on one placement.",
        20, "var(--grey)")
    + fact(110, 730, 250, "417", "agreeing pairs on the first crop")
    + fact(390, 730, 250, "218", "the bar below 1 km (145 × 1.5)")
    + fact(660, 730, 260, "&lt; 1 km", "so the low-altitude matcher runs"),
    [("What if the ground is featureless: water, haze, farmland?",
      "Few pairs agree. A second look on a tighter crop can rescue it; if it stays short, we stay silent.",
      "Answers rescued from below the bar"),
     ("What if the photo is taken 2 km up?",
      "Above 1 km a second matcher, trained for high views, takes over.", "Why switch matchers at 1 km"),
     ("What if the crop is far bigger than the photo?",
      "The crop is matched window by window, so the photo meets the map at its own size.", "Why match window by window")],
    "Fine matching on our photo. It is below 1 kilometre, so the low-altitude matcher runs. LoFTR pairs points of the photo "
    "with points of the map crop, and RANSAC keeps the 417 that agree on one placement. Below 1 kilometre the bar is 218, so "
    "this clears it easily, and with more than 322 pairs we stop early: no other crop is needed. "
    "IF PUSHED (do not volunteer): in the logged run all five crops were matched for analysis, and all five placed the photo "
    "within 1 metre of each other.")

E[9] = ex_slide(5, 5, "Our photo at the checks: do we answer or stay silent?",
    check_row(110, 280, 800, True, "Enough agreeing pairs", "417 against a bar of 218")
    + check_row(110, 420, 800, True, "No far rival", "all 5 crops placed the photo within 1 m of each other; no place more than "
                "8σ away got even half the pairs")
    + check_row(110, 590, 800, True, "Answer sent", "the placement goes on to the final position")
    + fact(110, 760, 380, "0", "rival places: nothing to veto"),
    [("What if a look-alike place far away matches almost as well?",
      "If a place more than 8σ away gets at least half the pairs, we refuse to answer. Without this veto, wrong answers "
      "rise from 13 to 98.", "Why does the veto fire at half"),
     ("What if the true place is not on the map at all?",
      "We tested it by blanking the true place from the map: we stay silent instead of answering elsewhere.",
      "True place removed"),
     ("Is staying silent just gaming the score?",
      "A wrong answer costs 20 points, silence 0. We answer only when right is far more likely.",
      "Is staying silent just gaming the score")],
    "Before answering we check two things. Enough agreeing pairs: 417 against 218. And no far rival: if a place more than "
    "8 sigma away got at least half as many pairs, the answer would be ambiguous and we would stay silent. For our photo all "
    "five crops agree to within a metre, so there is nothing to veto, and we answer. "
    "IF PUSHED (do not volunteer): 13 to 98 wrong answers comes from replaying full logs with the veto switched off.")

E[10] = ex_slide(6, 6, "Our photo's final position: where was the drone?",
    fact(110, 280, 380, "5.2°", "lean from the IMU")
    + fact(520, 280, 380, "2.4°", "the match's own tilt differs by this; under 3°, so it is used")
    + fact(110, 470, 380, "67 %", "trust in the match's tilt: 1 ÷ (1 + 17.49 u²), u = 0.17°")
    + fact(520, 470, 380, "9.7 m", "step back from where the camera looked to the drone")
    + f'<div style="position:absolute;left:110px;top:680px;width:800px;height:2px;background:var(--line)"></div>'
    + fact(110, 710, 380, "6.2 m", "from the true drone position")
    + fact(520, 710, 380, "+10", "points, the most a photo can earn"),
    [("What if the ground is hilly?",
      "Height above ground comes from the terrain map at the matched spot, so the step back uses the real height.",
      "What if the ground is hilly"),
     ("What if the match's tilt is far off?",
      "If it disagrees with the IMU by more than 3°, we ignore it. Here it was 2.4°, so it was used.",
      "How far do you trust the match's tilt"),
     ("Why not take PnP's position directly?",
      "From high up a small tilt and a small sideways move look alike, so we take only PnP's tilt.",
      "PnP gives a camera position too")],
    "The match tells us where the camera looked. The camera leaned 5.2 degrees, so the drone is not above that point. PnP "
    "measures the tilt again from the matched points: it differs from the IMU by 2.4 degrees, under our 3 degree limit, and "
    "its fit is tight, so it gets 67 percent of the trust. Stepping back 9.7 metres along the blended tilt gives the drone: "
    "6.2 metres from the truth, the full 10 points. "
    "IF PUSHED (do not volunteer): u is the spread of PnP's tilt from its own fit; 17.49 is one constant fitted on HyTES.")

# ---------------------------------------------------------------- insert and renumber
order, gaps, k = [], [], 0
for x in PIECES:
    if not x.startswith("<section"):
        gaps.append(x); continue
    k += 1
    order.append(x); gaps.append(None)
    if k in E:
        order.append(E[k]); gaps.append(None); gaps.append("\n\n")
ins = sorted(E)


def new_no(n):
    return n + sum(1 for a in ins if a < n)


def renum(x):
    x = re.sub(r'href="#(\d+)"', lambda m: f'href="#{new_no(int(m.group(1)))}"', x)
    x = re.sub(r'(<b style="color:var\(--lime\);width:52px;flex:none">)(\d+)(</b>)',
               lambda m: m.group(1) + str(new_no(int(m.group(2)))) + m.group(3), x)
    x = re.sub(r'(<span style="color:var\(--lime\)">)(\d+)–(\d+)(</span>)',
               lambda m: f"{m.group(1)}{new_no(int(m.group(2)))}–{new_no(int(m.group(3)))}{m.group(4)}", x)
    x = re.sub(r"\b([Mm]ain slides? |[Ss]lides? |[Bb]ackup )(\d{1,3})\b", lambda m: m.group(1) + str(new_no(int(m.group(2)))), x)
    return x


order = [x if "data-ex=" in x else renum(x) for x in order]

titles = [(i, title_of(x)) for i, x in enumerate(order, 1)]


def ref(m):
    key = html.unescape(m.group(1))
    hits = [i for i, tt in titles if key in tt and i > 16]
    assert len(hits) == 1, (key, hits)
    return str(hits[0])


order = [re.sub(r"@@(.+?)@@", ref, x) for x in order]
it = iter(order)
out = "".join(g if g is not None else next(it) for g in gaps)
open(IDX, "w", encoding="utf-8").write(out)
print(f"{N0} -> {len(order)} slides; example slides at", [i for i, x in enumerate(order, 1) if "data-ex=" in x])
