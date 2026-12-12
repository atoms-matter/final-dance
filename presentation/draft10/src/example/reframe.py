"""Example draft v2: keep the 14 main slides, retell chosen ones through one example photo (dev2 frame 7332d21a,
Pokhran, 106.5 m), with "What if...?" cards on the same slide. Replaces slides in place; the slide count never changes.

Numbers: param-logs/exhaustive/full_log/dev2_exact.jsonl (the_chosen_one_final 4fea84d, every candidate matched), this frame.
Run on a fresh index.html from presentation-endterm.
"""
import html
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
IDX = os.path.join(HERE, "..", "..", "index.html")
src = open(IDX, encoding="utf-8").read()
PIECES = re.split(r"(<section.*?</section>)", src, flags=re.S)
SI = [i for i, x in enumerate(PIECES) if x.startswith("<section")]
N0 = len(SI)


def title_of(x):
    m = re.search(r"<h2[^>]*>(.*?)</h2>", x, re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip() if m else ""


TITLES = [(k + 1, title_of(PIECES[i])) for k, i in enumerate(SI)]


def bk(key):
    hits = [n for n, tt in TITLES if key in tt and n > 15]
    assert len(hits) == 1, (key, hits)
    return hits[0]


def t(x, y, w, s, size=24, col="var(--text)", extra=""):
    return (f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;font-size:{size}px;'
            f'line-height:1.3;color:{col};{extra}">{s}</p>')


def img(f, x, y, w, h):
    return (f'<img src="assets/{f}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
            f'object-fit:cover;border:1px solid var(--line)">')


def whatifs(cards, x, y, w, h=150, gap=14):
    out = [t(x, y, w, "What if the photo were different?", 26, "var(--lime)", "font-weight:700")]
    yy = y + 48
    for q, a, ref in cards:
        out.append(f'<div class="card" style="left:{x}px;top:{yy}px;width:{w}px;height:{h}px;padding:16px 22px">'
                   f'<p style="margin:0;font-size:23px;font-weight:700;line-height:1.25">{q}</p>'
                   f'<p style="margin:8px 0 0;font-size:20px;line-height:1.35;color:var(--grey)">{a}</p>'
                   f'<p style="position:absolute;right:18px;bottom:10px;margin:0;font-family:var(--mono);font-size:17px;'
                   f'color:var(--lime)">backup {bk(ref)}</p></div>')
        yy += h + gap
    return "".join(out)


def search_col(x, y, w, num, name, kind, what, rank, z, extra=""):
    return (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px">'
            f'<p style="margin:0;font-family:var(--mono);font-size:20px;color:var(--lime)">{num}</p>'
            f'<p style="margin:2px 0 0;font-size:31px;font-weight:700">{name}</p>'
            f'<p style="margin:2px 0 0;font-size:19px;color:var(--grey)">{kind}</p>'
            f'<p style="margin:14px 0 0;font-size:21px;line-height:1.35;height:150px">{what}</p>'
            f'<div style="border-top:1px solid var(--line);padding-top:12px;margin-top:8px">'
            f'<p style="margin:0;font-size:19px;color:var(--grey)">our photo: rank of the right place</p>'
            f'<p style="margin:2px 0 0;font-size:58px;font-weight:700;color:var(--lime);line-height:1.05">{rank}'
            f'<span style="font-size:24px;color:var(--grey);font-weight:400">&nbsp; z {z}</span></p>'
            f'<p style="margin:4px 0 0;font-size:19px;color:var(--grey);line-height:1.3">{extra}</p></div></div>')


def keep_attrs(old, notes):
    """Same data-mod as the slide it replaces; no scene, so the static layout shows."""
    mod = re.search(r'data-mod="(\d+)"', old).group(1)
    return f'<section class="slide f" data-mod="{mod}" data-ex="1" data-notes="{html.escape(notes, quote=True)}">\n'


EXAMPLE = ("Our example: a thermal photo over Pokhran, 106.5 m up. It may be anywhere in a 5 km circle, 79 km². "
           "Coarse search shrinks that to a handful of places.")

NEW = {}

NEW[5] = lambda old: keep_attrs(old,
    "Taking our photo as the example. It could be anywhere in a 5 kilometre circle, 79 square kilometres, and coarse search "
    "has to shrink that to a few places. The photo is first rectified: tilt removed, turned north-up, at the map's scale. "
    "Then three searches run. One, token search, our own: DINOv2 describes every small patch of the photo and of the map, "
    "and the photo's patches slide over the whole map; the best overlaps become candidates. For our photo the right place "
    "came first, with z 11.2: z says how far the best place stands above the rest. Two, BoQ and MegaLoc: pretrained models "
    "that squeeze a whole view into one vector; we trained only the photo side. Together they put our place first, even "
    "though BoQ alone missed it and MegaLoc alone had it sixth. Three, CFOG edges: hand-built, compares edge directions and "
    "ignores whether an edge goes dark to bright, so flipped heat still matches. On our photo it was the most sure of all, "
    "z 13.4. Why three: each one fails in different conditions, and the right column shows three of those. "
    "IF PUSHED (do not volunteer): the photo's numbers come from a logged run of the final settings in which every candidate "
    "place was matched. BoQ and MegaLoc alone are logged for analysis; the pipeline uses them together.") + "".join([
    '<h2 style="font-size:52px;line-height:1.15">Coarse retrieval: <em>where on 79 km² is our photo?</em></h2>',
    img("d2_warp.png", 110, 205, 120, 120),
    t(250, 215, 760, EXAMPLE, 22, "var(--grey)"),
    t(250, 288, 760, "Rectified first: tilt removed, north-up, at the map's scale.", 20, "var(--grey)"),
    search_col(110, 360, 270, "01", "Token search", "our own: dense patch search",
               "DINOv2 describes every patch; the photo's patches slide over the whole map. 18 versions: 3 headings × 3 "
               "sizes × 2 heat directions.", "#1", "11.2", "adapter trained so the true place stands out"),
    search_col(420, 360, 270, "02", "BoQ + MegaLoc", "pretrained place recognition",
               "Each squeezes a whole view into one vector; the closest map windows rank first. Photo side trained, map "
               "bank never rebuilt.", "#1", "4.4", "BoQ alone: not in top 20<br>MegaLoc alone: #6"),
    search_col(730, 360, 270, "03", "CFOG edges", "hand-built, no training",
               "Edge directions in 9 bins, dark-to-bright and bright-to-dark treated alike, at three settings.", "#1", "13.4",
               "most sure of the three on our photo"),
    t(110, 935, 890, "z: how far the best place stands above the 200 best, in standard deviations. "
      "Each search fails in different conditions, so we run all three and vote.", 19, "var(--grey)"),
    whatifs([
        ("…taken at night, or with flipped heat?",
         "CFOG ignores which side of an edge is warm, so the map still matches.", "Heat looks different at night"),
        ("…logged with a wrong heading or height?",
         "Token search tries 18 versions of the photo, so the right one is among them.", "What do the 18 photo versions fix"),
        ("…over ground with look-alikes?",
         "Token search's adapter pushes look-alike peaks down; the searches must agree.",
         "Can look-alike ground make token search"),
        ("…missed by one model?",
         "BoQ and MegaLoc search together: here BoQ missed it, MegaLoc had it 6th, together 1st.",
         "Why use BoQ and MegaLoc together"),
    ], 1060, 205, 750),
    t(110, 1010, 1700, "Our photo's numbers: logged run of the final settings, every candidate place matched.", 17, "var(--grey)"),
    "\n</section>"])

for k, i in enumerate(SI, 1):
    if k in NEW:
        PIECES[i] = NEW[k](PIECES[i])
out = "".join(PIECES)
assert len(re.findall(r"<section", out)) == N0
open(IDX, "w", encoding="utf-8").write(out)
print(N0, "slides; reframed main slides:", sorted(NEW))
