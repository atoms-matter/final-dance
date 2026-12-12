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

def chip(x, y, w, s):
    return (f'<p style="position:absolute;left:{x}px;top:{y}px;width:{w}px;margin:0;text-align:right;font-family:var(--mono);'
            f'font-size:19px;color:var(--lime);z-index:5">{s}</p>')


def strip(items, y=992):
    """items: (what if, our answer, backup title). One thin row of small pills."""
    cells = "".join(
        f'<span style="display:inline-block;margin:0 8px 0 0;padding:5px 11px;border:1px solid var(--line);border-radius:6px;'
        f'background:rgba(9,12,11,.75)"><b style="color:var(--text)">{q}</b> <span style="color:var(--grey)">→ {a}</span> '
        f'<span style="font-family:var(--mono);color:var(--lime)">b{bk(ref)}</span></span>' for q, a, ref in items)
    return (f'<div style="position:absolute;left:110px;top:{y}px;width:1720px;font-size:17px;line-height:1.3;z-index:5">'
            f'<span style="font-family:var(--mono);color:var(--lime);margin-right:10px">WHAT IF…</span>{cells}</div>')


def add(old, html_bits, note):
    n = re.search(r'data-notes="([^"]*)"', old)
    old = old[:n.start(1)] + html.escape(note + " " + html.unescape(n.group(1)), quote=True) + old[n.end(1):]
    return old.replace("</section>", html_bits + "\n</section>")


EXLINE = ('<p style="position:absolute;left:460px;top:62px;width:1000px;margin:0;text-align:center;font-size:20px;'
          'color:var(--grey);z-index:5"><span style="font-family:var(--mono);color:var(--lime)">OUR EXAMPLE</span>&nbsp; '
          '{}</p>')

NEW = {}

NEW[5] = lambda old: add(old, "".join([
    EXLINE.format("a photo over Pokhran, 106.5 m up, somewhere in a 79 km² circle"),
    chip(110, 146, 520, "our photo: #1 · z 11.2"),
    chip(700, 146, 520, "our photo: #1 together"),
    chip(1290, 146, 520, "our photo: #1 · z 13.4"),
    strip([("night or flipped heat", "CFOG edges", "Heat looks different at night"),
           ("wrong heading or height", "18 versions", "What do the 18 photo versions fix"),
           ("look-alike ground", "trained adapter", "Can look-alike ground make token search"),
           ("one model misses", "BoQ alone missed ours; together #1", "Why use BoQ and MegaLoc together")])]),
    "EXAMPLE (say first): Taking our photo as the example: it was taken over Pokhran, 106.5 metres up, and could be anywhere "
    "in a 79 square kilometre circle. All three searches put its right place first: token search with z 11.2, BoQ and "
    "MegaLoc together (BoQ alone had missed it, MegaLoc alone had it sixth), and CFOG with z 13.4, the most sure. If the "
    "photo were taken at night, CFOG still matches; with a wrong heading, the 18 versions cover it. "
    "Numbers from a logged run of the final settings in which every candidate place was matched. MAIN NOTES:")

for k, i in enumerate(SI, 1):
    if k in NEW:
        PIECES[i] = NEW[k](PIECES[i])
out = "".join(PIECES)
assert len(re.findall(r"<section", out)) == N0
open(IDX, "w", encoding="utf-8").write(out)
print(N0, "slides; reframed main slides:", sorted(NEW))
