"""Example draft: the 14 main slides told through one example photo (dev2 frame 7332d21a, Pokhran, 106.5 m).

Design (one pass over the deck; slide count never changes, every animation kept):
  1. Example tracker in each main slide's top bar (deck.js 'hud'): photo thumbnail, the five steps with the current one lit,
     and one line on what happened to our photo there.
  2. General words inside the animations reworded to speak about our photo (canvas text overrides in js/edits.js; slide 6's
     fusion example uses our photo's real ranks).
  3. "What if the photo were different?" lines in the speaker notes, each with its backup slide.

Numbers: param-logs/exhaustive/full_log/dev2_exact.jsonl (the_chosen_one_final 4fea84d, every candidate matched), this frame.
Run on fresh copies of index.html, js/edits.js, js/scenes.js, js/deck.js and deck.css from presentation-endterm.
"""
import html
import json
import os
import re

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
P = lambda f: os.path.join(D, f)
src = open(P("index.html"), encoding="utf-8").read()
assert "data-hud=" not in src, "run on a fresh index.html"
PIECES = re.split(r"(<section.*?</section>)", src, flags=re.S)
SI = [i for i, x in enumerate(PIECES) if x.startswith("<section")]


def title_of(x):
    m = re.search(r"<h2[^>]*>(.*?)</h2>", x, re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip() if m else ""


TITLES = [(k + 1, title_of(PIECES[i])) for k, i in enumerate(SI)]


def bk(key):
    hits = [n for n, tt in TITLES if key in tt and n > 15]
    assert len(hits) == 1, (key, hits)
    return hits[0]


# ---------------------------------------------------------------- 1 + 3: tracker line and notes, per main slide
# step: 0 Coarse, 1 Fine (the example is followed on the coarse and fine matching slides only)
SLIDES = {
    5: (0, "right place #1 in all three searches",
        "OUR EXAMPLE: our photo could be anywhere in a 79 square kilometre circle. Token search put its right place first, z 11.2; "
        "BoQ and MegaLoc together put it first, though BoQ alone missed it and MegaLoc alone had it sixth; CFOG put it first and "
        "was the most sure, z 13.4.",
        [("it were taken at night, or the heat flipped", "CFOG ignores which side of an edge is warm, so it still matches",
          "Heat looks different at night"),
         ("its logged heading were wrong", "token search tries 18 versions of the photo", "What do the 18 photo versions fix"),
         ("one model missed the place", "BoQ and MegaLoc search together, as for our photo", "Why use BoQ and MegaLoc together")]),

    6: (0, "z 11.2 ≥ 6.1 → trust #1; #1 is 7 m from the true spot",
        "OUR EXAMPLE: the table now shows our photo's own right place: first in all five lists, so it scores 0.115 and wins. "
        "Its z is 11.2, above our bar of 6.1, so only number one and its four diagonal looks go to fine matching. Number one "
        "is 7 metres from the true spot.",
        [("its right place were not number one", "below z 6.1 fine matching gets up to 30 places",
          "Why hand fine matching up to 30 places"),
         ("number one were off-centre", "the four diagonal looks cover it", "What if the true spot falls at the edge")]),

    7: (1, "417 matched pairs agree on one placement",
        "OUR EXAMPLE: the match on the right is our photo against its map crop: 417 pairs agree on one placement.",
        [("the ground were featureless", "few pairs agree; a second look on a tighter crop may rescue it, otherwise we stay "
          "silent", "Answers rescued from below the bar")]),

    8: (1, "106.5 m up → the low-altitude matcher runs",
        "OUR EXAMPLE: our photo is below 1 kilometre, so the low-altitude matcher runs. With more than 322 agreeing pairs it "
        "stops early.",
        [("it were taken 2 kilometres up", "the high-altitude matcher would take over", "Why switch matchers at 1 km"),
         ("the crop were much bigger than the photo", "it is matched window by window", "Why match window by window")]),

}
SRC = (" Our photo's numbers come from a logged run of the final settings in which every candidate place was matched.")

for k, i in enumerate(SI, 1):
    if k not in SLIDES:
        continue
    step, line, ex, wi = SLIDES[k]
    x = PIECES[i]
    note = ex + "".join(f" WHAT IF {q}? {a} (backup {bk(r)})." for q, a, r in wi) + SRC + " MAIN NOTES: "
    m = re.search(r'data-notes="([^"]*)"', x)
    x = x[:m.start(1)] + html.escape(note + html.unescape(m.group(1)), quote=True) + x[m.end(1):]
    x = x.replace("<section ", f'<section data-hud="{html.escape(line, quote=True)}" data-step="{step}" ', 1)
    PIECES[i] = x
open(P("index.html"), "w", encoding="utf-8").write("".join(PIECES))

# ---------------------------------------------------------------- tracker markup (deck.js) and style (deck.css)
dj = open(P("js/deck.js"), encoding="utf-8").read()
old = '${s.dataset.hud ? `<span class="hud"><img src="assets/d2_raw.png" alt=""><b>${s.dataset.hud}</b></span>` : ""}'
assert old in dj
new = ('${s.dataset.hud ? `<span class="hud"><img src="assets/d2_warp.png" alt=""><span class="hs">${["Coarse", "Fine"].map((n, j) => `<i class="${j < (+s.dataset.step) ? "done" : j == s.dataset.step ? "on" : ""}">'
       '${n}</i>`).join("")}</span><b>${s.dataset.hud}</b></span>` : ""}')
open(P("js/deck.js"), "w", encoding="utf-8").write(dj.replace(old, new))
css = open(P("deck.css"), encoding="utf-8").read()
css += ("\n/* example tracker (example draft) */\n"
        ".hud { gap: 14px; margin-right: 40px; } .hud img { width: 52px; height: 52px; border-radius: 4px; }\n"
        ".hud .hs { display: inline-flex; gap: 4px; } .hud .hs i { font: 600 14px Archivo; font-style: normal; letter-spacing: .02em;"
        " padding: 4px 8px; border: 1px solid var(--line); border-radius: 12px; color: var(--grey); }\n"
        ".hud .hs i.done { color: var(--lime); border-color: rgba(140,198,63,.35); }"
        " .hud .hs i.on { color: #07090A; background: var(--lime); border-color: var(--lime); }\n"
        ".hud b { font: 600 20px Archivo; color: var(--text); max-width: 620px; }\n")
open(P("deck.css"), "w", encoding="utf-8").write(css)

# ---------------------------------------------------------------- 2: words in the animations (canvas overrides, 0-based slide)
ej = open(P("js/edits.js"), encoding="utf-8").read()
m = re.search(r"window\.EDITS = (\{.*\});?\s*$", ej, re.S)
E = json.loads(m.group(1))
TXT = {
    "4|query, rectified": "our photo, rectified",
    "4|The photo’s token grid slides over the map’s;": "Our photo’s token grid slides over the map’s;",
    "4|the best overlaps become candidates.": "its right place comes out #1, z 11.2.",
    "4|The map windows that fit best rank first.": "Our photo: right window #1 (BoQ alone missed it).",
    "4|Same edge directions in photo and map, matched by FFT.": "Our photo and its map: right place #1, z 13.4.",
    "5|EXAMPLE: ONE CANDIDATE PLACE p": "OUR PHOTO’S RIGHT PLACE p",
    "5|#1 is often the right place, a little off-centre.": "Our photo: #1 sits 7 m from the true spot.",
    "6|a candidate place": "our photo’s #1",
    "6|Match: inliers (lime) kept, outliers (red) dropped": "Our photo: 417 inliers (lime) kept, outliers (red) dropped",
    "7|Both start from the Thermal-SAT base; the photo’s height picks one.":
        "Both start from the Thermal-SAT base; our photo, 106.5 m up, gets the low one.",
}
for k, v in TXT.items():
    E["canvas"].setdefault(k, {})["t"] = v
open(P("js/edits.js"), "w", encoding="utf-8").write(ej[:m.start(1)] + json.dumps(E, ensure_ascii=False, indent=1) + ej[m.end(1):])

# slide 6's fusion table: our photo's own ranks (first in all five lists; ranks logged in this frame's coarse lists)
sj = open(P("js/scenes.js"), encoding="utf-8").read()
old = 'const L = [["Tokens", 2, 1], ["BoQ + MegaLoc", 2, 3], ["CFOG fine", 1, 2], ["CFOG coarse", 1, 1], ["Structural", 1, 5]];'
assert old in sj
open(P("js/scenes.js"), "w", encoding="utf-8").write(sj.replace(old, old.replace('2, 3]', '2, 1]').replace('1, 2]', '1, 1]')
                                                                    .replace('1, 5]', '1, 1]')))

# ---------------------------------------------------------------- visible changes: titles and the main visuals (F-054)
sj = open(P("js/scenes.js"), encoding="utf-8").read()
SC = [
    # slide 5: our photo's result under each search's heading
    ('colHead(c, "01", "Token search", "our own: dense patch search", X[0], 150, t, .1);',
     'colHead(c, "01", "Token search", "our own: dense patch search", X[0], 150, t, .1); '
     'tx(c, "Our photo → right place #1 · z 11.2", X[0], 296, { z: 21, w: 700, col: C.k, a: E(t, 2.2) });'),
    ('colHead(c, "02", "BoQ + MegaLoc", "pretrained place recognition", X[1], 150, t, .45);',
     'colHead(c, "02", "BoQ + MegaLoc", "pretrained place recognition", X[1], 150, t, .45); '
     'tx(c, "Our photo → #1 together (BoQ alone missed it)", X[1], 296, { z: 21, w: 700, col: C.k, a: E(t, 2.6) });'),
    ('colHead(c, "03", "CFOG edges", "hand-built edge descriptor", X[2], 150, t, .8);',
     'colHead(c, "03", "CFOG edges", "hand-built edge descriptor", X[2], 150, t, .8); '
     'tx(c, "Our photo → #1 · z 13.4, the most sure", X[2], 296, { z: 21, w: 700, col: C.k, a: E(t, 3) });'),
    # slide 6: the z picture at our photo's real z (11.2), on a scale that fits the panel
    ('const hx = 110, hy = 900, sx = v => hx + v * 52, mu = 3.2, sg = 1.1;',
     'const hx = 110, hy = 900, sx = v => hx + v * 33, mu = 3.2, sg = 1.1;'),
    ('const sv = 9.8, sp', 'const sv = 3.2 + 11.2 * 1.1, sp'),
    ('tx(c, "s", sx(sv), hy - 156,', 'tx(c, "our photo’s s", sx(sv), hy - 156,'),
    ('tx(c, "z · σ", (sx(mu) + sx(sv)) / 2 + 30, 804,', 'tx(c, "z = 11.2", (sx(mu) + sx(sv)) / 2 + 30, 804,'),
    ('["z ≥ 6.1: trust #1, send", C.k], ["only #1 and its looks", C.k]',
     '["ours: 11.2 ≥ 6.1, so we trust #1", C.k], ["and send only #1 and its looks", C.k]'),
    # slide 6: the looks picture shows our photo: true spot 7 m from #1's centre, all five crops found it
    ('tr = [cx0 + 44, cy0 - 36];', 'tr = [cx0 + 4, cy0 - 3];'),
    ('hit = i === 0;', 'hit = true;'),
    ('tx(c, "truth", tr[0] - 14, tr[1] - 18,', 'tx(c, "our true spot", tr[0] - 14, tr[1] - 18,'),
    ('"160 m: the most points; no setting adds a wrong answer"', '"Our photo: all 5 crops found it. Across all photos, 160 m gains most"'),
    # slide 7: panel headings
    ('tx(c, "What LoFTR gets", 1100, 320,', 'tx(c, "What LoFTR gets for our photo", 1100, 320,'),
    ('tx(c, "How LoFTR matches", 1100, 570,', 'tx(c, "How LoFTR matches our photo", 1100, 570,'),
    # slide 8: the drone sits at our photo's height, so the low-altitude branch is the one lit
    ('const alt = t < 40 ? (t > 3 ? 1450 + 1250 * Math.sin((t - 3) * .7 - Math.PI / 2) : 200) : 2400, hi = alt >= 1000',
     'const alt = 106.5, hi = alt >= 1000'),
]
for a, b in SC:
    assert sj.count(a) == 1, a
    sj = sj.replace(a, b)
open(P("js/scenes.js"), "w", encoding="utf-8").write(sj)
idx = open(P("index.html"), encoding="utf-8").read()
for a, b in [("<h2>Candidate selection: <em>fuse, then look around</em></h2>", "<h2>Our photo’s candidates: <em>fuse, then look around</em></h2>"),
             ("<h2>Fine matching with <em>LoFTR</em></h2>", "<h2>Fine matching our photo with <em>LoFTR</em></h2>"),
             ("<h2>A matcher per height, then <em>window by window</em></h2>", "<h2>Our photo’s matcher, then <em>window by window</em></h2>")]:
    assert idx.count(a) == 1, a
    idx = idx.replace(a, b)
open(P("index.html"), "w", encoding="utf-8").write(idx)

print("tracker on slides", sorted(SLIDES), "| canvas rewrites", len(TXT), "| slide 6 ranks: our photo")
