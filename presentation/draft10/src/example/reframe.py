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
# step: -1 none lit, 0 Prepare, 1 Coarse, 2 Fine, 3 Checks, 4 Position, 5 all done
SLIDES = {
    2: (-1, "we follow this photo through every step",
        "OUR EXAMPLE (say first): From here on we follow one real photo, taken over Pokhran from 106.5 metres, through every "
        "step: where it is searched for, how it is matched, why we trust the answer, and where the drone was.", []),
    3: (-1, "our photo: one of dev2's test photos, over Pokhran",
        "OUR EXAMPLE: our photo is one of the organisers' dev2 photos, over Pokhran; it is test data, never used for training.", []),
    4: (0, "106.5 m up, leaning 5.2° → turned north-up, at the map's scale",
        "OUR EXAMPLE: our photo arrives 106.5 metres above take-off, the camera leaning 5.2 degrees. We undistort it, remove the "
        "lean and turn it north-up at the map's scale, which is the strip of four images.",
        [("the logged height were off", "height above ground comes from the terrain map, and the match measures its own scale; "
          "for our photo they agree within 3.5 percent", "What if the ground is hilly"),
         ("the photo's pixel size sat between two map zoom levels", "it is matched at the nearer level, and an unanswered photo is "
          "retried 1.5 times coarser", "A photo between two zoom levels")]),
    5: (1, "right place #1 in all three searches",
        "OUR EXAMPLE: our photo could be anywhere in a 79 square kilometre circle. Token search put its right place first, z 11.2; "
        "BoQ and MegaLoc together put it first, though BoQ alone missed it and MegaLoc alone had it sixth; CFOG put it first and "
        "was the most sure, z 13.4.",
        [("it were taken at night, or the heat flipped", "CFOG ignores which side of an edge is warm, so it still matches",
          "Heat looks different at night"),
         ("its logged heading were wrong", "token search tries 18 versions of the photo", "What do the 18 photo versions fix"),
         ("one model missed the place", "BoQ and MegaLoc search together, as for our photo", "Why use BoQ and MegaLoc together")]),
    6: (1, "z 11.2 ≥ 6.1 → trust #1; #1 is 7 m from the true spot",
        "OUR EXAMPLE: the table now shows our photo's own right place: first in all five lists, so it scores 0.115 and wins. "
        "Its z is 11.2, above our bar of 6.1, so only number one and its four diagonal looks go to fine matching. Number one "
        "is 7 metres from the true spot.",
        [("its right place were not number one", "below z 6.1 fine matching gets up to 30 places",
          "Why hand fine matching up to 30 places"),
         ("number one were off-centre", "the four diagonal looks cover it", "What if the true spot falls at the edge")]),
    7: (2, "417 matched pairs agree on one placement",
        "OUR EXAMPLE: the match on the right is our photo against its map crop: 417 pairs agree on one placement.",
        [("the ground were featureless", "few pairs agree; a second look on a tighter crop may rescue it, otherwise we stay "
          "silent", "Answers rescued from below the bar")]),
    8: (2, "106.5 m → low-altitude matcher; 417 ≥ 322, it stops early",
        "OUR EXAMPLE: our photo is below 1 kilometre, so the low-altitude matcher runs. With more than 322 agreeing pairs it "
        "stops early.",
        [("it were taken 2 kilometres up", "the high-altitude matcher would take over", "Why switch matchers at 1 km"),
         ("the crop were much bigger than the photo", "it is matched window by window", "Why match window by window")]),
    9: (3, "417 ≥ bar 218 · no far rival → we answer",
        "OUR EXAMPLE: our photo passes on the first rung: 417 pairs against a bar of 218 below 1 kilometre, and all five crops "
        "place it within a metre of each other, so there is nothing to veto.",
        [("a look-alike place far away matched almost as well", "the veto refuses to answer",
          "Why does the veto fire at half"),
         ("its true place were missing from the map", "we stay silent instead of answering elsewhere", "True place removed")]),
    10: (4, "trust in the match's tilt 67 % · step back 9.7 m",
         "OUR EXAMPLE: for our photo the match's tilt differs from the IMU's by 2.4 degrees, under the 3 degree limit, and its "
         "fit is tight, so it gets 67 percent of the trust. Stepping back 9.7 metres gives the drone, 6.2 metres from the truth: "
         "full points.",
         [("the ground were hilly", "the step back uses the terrain height at the matched spot", "What if the ground is hilly"),
          ("the match's tilt were far off", "beyond 3 degrees it is ignored", "How far do you trust the match's tilt")]),
    13: (5, "our photo: 6.2 m from the truth, +10 points",
         "OUR EXAMPLE: our photo ended 6.2 metres from the true position, the full 10 points.", []),
    14: (5, "our photo was an easy case; these are the hard ones",
         "OUR EXAMPLE: our photo was an easy case: flat, low, clear edges. These are the photos where the same steps struggle.", []),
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
new = ('${s.dataset.hud ? `<span class="hud"><img src="assets/d2_warp.png" alt=""><span class="hs">${["Prepare", "Coarse", '
       '"Fine", "Checks", "Position"].map((n, j) => `<i class="${j < (+s.dataset.step) ? "done" : j == s.dataset.step ? "on" : ""}">'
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
    "3|Each photo, as it arrives": "Our photo, as it arrives",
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
print("tracker on slides", sorted(SLIDES), "| canvas rewrites", len(TXT), "| slide 6 ranks: our photo")
