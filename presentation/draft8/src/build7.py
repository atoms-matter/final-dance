"""Draft 7: the end-term deck in the team's 14-slide order, built on draft 6 (fine content).

Reads src/index_draft6_fine.html (draft 6 + the hand-made fine-matching slides) and writes ../index.html:
  1 Intro · 2 Full pipeline · 3 Data · 4 Preprocessing · 5-6 Coarse retrieval · 7-8 Fine matching (draft 6, untouched)
  9 Abstention + rescue · 10 Answer correction · 11 Edge · 12 Fine-tuning on the given map (empty) · 13 Results · 14 Limitations + thank you
  then a Backup divider and the draft 6 backups (they do not count toward the 14).
Numbers: DATA-PREP-ALL, COARSE-ALL, FINE-ALL, ABSTENTION-ALL, EDGE-PACK (11 Dec) and the end-term report; see ../NUMBERS.md."""
import os, re, html

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "index_draft6_fine.html"), encoding="utf-8").read()
OUT = os.path.join(HERE, "..", "index.html")

secs = re.findall(r"<section.*?</section>", SRC, re.S)
head = SRC[:SRC.index(secs[0])]
tail = SRC[SRC.index(secs[-1]) + len(secs[-1]):]
title_of = lambda s: re.sub(r"<[^>]+>", "", (re.search(r"<h[12][^>]*>(.*?)</h[12]>", s, re.S) or [None, ""])[1])
by = {title_of(s): s for s in secs}
def old(t): return by[t]

def remod(s, m): return re.sub(r'data-mod="\d+"', f'data-mod="{m}"', s, count=1)
def renote(s, n): return re.sub(r'data-notes="[^"]*"', f'data-notes="{html.escape(n)}"', s, count=1)
def retitle(s, h): return re.sub(r"<h2>.*?</h2>", f"<h2>{h}</h2>", s, count=1, flags=re.S)

def slide(body, notes, mod, cls="f", **d):
    attrs = "".join(f' data-{k}="{v}"' for k, v in d.items())
    return f'<section class="slide {cls}" data-mod="{mod}"{attrs} data-notes="{html.escape(notes)}">\n{body}\n</section>'

def up(s, d, st="", tag="p", c="", r="up"):
    return f'<{tag} class="{c}" data-r="{r}" style="--d:{d}s;{st}">{s}</{tag}>'

OUTS = []

# ------------------------------------------------------------------ 1 Intro (draft 6 title, 3D map)
OUTS.append(renote(old("Finding a thermal photo on a satellite map"),
  "Good morning, we are team 5709. Our task: a drone's thermal photo, a satellite map, and 30 seconds on a 15 watt board to say where the drone is. In one line: we search the whole map three ways, check the best places with matchers we tuned for thermal, and answer only when we are sure. Behind me is the organisers' dev2 map with one of their photos where our system placed it."))

# ------------------------------------------------------------------ 2 Full pipeline (required: first slide after the title)
OUTS.append(renote(old("Search wide, check closely, then locate"),
  "The whole system on one slide. Offline, before the test, the map becomes five products. Online, each photo is cleaned and turned north up. Coarse search looks over the whole 5 km circle three ways, and a vote leaves up to 30 places in order. Fine matching checks those places one by one. If one is convincing, we correct the answer from where the camera looked to where the drone was. If none is, we say no match: a wrong answer costs minus 20 and silence costs nothing. All of it runs on the Jetson inside 30 seconds."))

# ------------------------------------------------------------------ 3 Data
chips = [("320 × 256", "16-bit thermal photo, not calibrated"), ("100 m – 3 km", "flying height"), ("≤ 5 km", "truth from the rough position"), ("0.28 m", "Cartosat-3 grey optical map")]
tu = "".join(f'<div class="plate" data-r="pop" style="position:relative;width:160px;height:140px;--d:{1.6 + .1 * i:.1f}s"><img src="assets/tuavg_{i}.png" alt="" style="object-position:top"></div>' for i in range(4))
hy = "".join(f'<div class="plate" data-r="flip" style="position:relative;width:124px;height:294px;--d:{2.1 + .15 * i:.2f}s"><img src="assets/hytes_{i}.jpg" alt="" style="object-position:top"></div>' for i in range(4))
kinds = ["d1 · Dahisar", "dev2 · Pokhran", "HyTES", "Thermal-UAV", "P4"]
OUTS.append(slide(
  '<h2>Thermal photo, optical map: real drone photos are few, so we <em>made the rest</em></h2>'
  '<div class="plate d7-gap" data-r="swing" style="left:110px;top:330px;width:720px;height:370px;--d:.4s"><img src="assets/wipe_map.jpg" alt=""><img class="wipe-top" src="assets/wipe_thermal.jpg" alt="" style="position:absolute;inset:0"><div class="scan"></div><span class="tag" style="left:14px;top:14px">THERMAL</span><span class="tag" style="right:14px;top:14px">PAN MAP</span></div>'
  + up("Same ground, opposite look: heat against visible light", .9, "position:absolute;left:110px;top:714px;width:720px;font-size:28px", "p", "g")
  + '<div class="d7-chips" style="left:110px;top:772px;width:720px">' + "".join(f'<div data-r="flip" style="--d:{1.1 + .15 * i:.2f}s"><b>{a}</b><span>{b}</span></div>' for i, (a, b) in enumerate(chips)) + '</div>'
  + up("WHAT WE TESTED ON", 1.4, "position:absolute;left:930px;top:330px", "p", "k")
  + f'<div style="position:absolute;left:930px;top:378px;display:grid;grid-template-columns:160px 160px;gap:14px">{tu}</div>'
  + f'<div style="position:absolute;left:1290px;top:378px;display:flex;gap:12px">{hy}</div>'
  + up("<b>Thermal-UAV</b><br><span class='g'>real drone LWIR, 300–350 m</span>", 2.0, "position:absolute;left:930px;top:690px;width:340px;font-size:27px;line-height:1.25")
  + up("<b>HyTES, rendered by us</b><br><span class='g'>NASA airborne heat, re-shot through the dev camera over real terrain, 100 m – 3 km</span>", 2.6, "position:absolute;left:1290px;top:690px;width:520px;font-size:27px;line-height:1.25")
  + '<div class="d7-kinds" style="left:930px;top:806px;width:880px">' + "".join(f'<span data-r="pop" style="--d:{3.0 + .12 * i:.2f}s">{k}</span>' for i, k in enumerate(kinds)) + '</div>'
  + up('<b class="lime num" style="font-size:52px">5,364</b> <span style="font-size:30px">photos · 26 cases · 5 kinds of data</span>', 3.8, "position:absolute;left:930px;top:866px;width:880px"),
  "Each test case is one thermal photo, 320 by 256, from 100 metres to 3 kilometres up, with a rough position: the truth is within 5 kilometres. The map is a grey optical Cartosat-3 photo. That is the core difficulty: thermal sees heat, the map sees light, so the same road can be bright in one and dark in the other. Real thermal drone photos are scarce: Thermal-UAV is real, but only 300 to 350 metres over one city. So we made the rest from HyTES, NASA's airborne thermal imager: a ray caster re-shoots it through the dev camera over real terrain, so we know exactly where every photo is. In all we test on 5,364 photos from five kinds of data.",
  1))

# ------------------------------------------------------------------ 4 Preprocessing (3D stack)
pre = old("The map becomes five products, once")
pre = re.sub(r'<div class="side".*?</div>(?=<div class="lab)',
  '<div class="side" style="top:430px;width:420px">'
  + up("Done once, before the test: one map in metres, one brightness stretch", 4.4, "margin-bottom:18px;font-size:27px", "p", "g")
  + up('<b>18 zoom levels</b>, 0.5 → 22 m per pixel, so every height meets the map at its own scale', 4.9, "margin-bottom:18px;font-size:27px")
  + up('Plus one vector per map window, for whole-view search', 5.4, "margin-bottom:18px;font-size:27px", "p", "g")
  + up('Each photo reads only its own <b>5 km disc</b>: memory does not grow with the map', 5.9, "margin-bottom:24px;font-size:27px")
  + up('<b class="lime">≈ 180 GB</b> for 100 × 100 km', 6.5, "font-size:40px;white-space:nowrap")
  + '</div>', pre, count=1, flags=re.S)
pre = remod(pre, 2)
OUTS.append(renote(pre,
  "The map arrives before the test, so everything slow happens once, offline. We join the tiles into one map in metres, stretch its brightness once, and describe it at 18 zoom levels, so a photo from any height meets the map at its own scale. These are the layers of the dev2 map: the sharp half-metre copy for fine matching, terrain from Copernicus GLO-30, the edge copy for CFOG and the DINOv2 token store, cut to 128 numbers per patch. The fifth product is one descriptor per map window. At run time each photo reads only its own 5 km disc, so memory does not grow with the map. For 100 by 100 kilometres that is about 180 gigabytes."))

# ------------------------------------------------------------------ 5 Coarse retrieval: three ways (draft 6 scene)
c1 = old("We look for the photo in three different ways")
OUTS.append(renote(retitle(c1, "Coarse search turns 79 km² into <em>a few places</em>"),
  "Fine matching is exact, but it needs seconds per place, and the circle we are given is 79 square kilometres. So coarse search decides where fine looks. We turn the photo to true north, undo the tilt and bring it to the map's scale. Then three independent ways to look: token search compares small patches with DINOv2, trying 18 versions of the photo for heading, size and inverted heat; edge search compares edge directions with CFOG, so flipped heat does not matter; whole-view search gives each view one fingerprint with BoQ and MegaLoc."))

# ------------------------------------------------------------------ 6 Coarse retrieval: z gate + vote + recall
svg = '''<svg class="d7-flow" viewBox="0 0 1700 400" style="left:110px;top:300px;width:1700px;height:400px">
<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#8CC63F"/></marker><marker id="ag" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#8C9A98"/></marker></defs>
<path id="pu" d="M560 200 L620 200 L620 70 L760 70" class="wl" data-r="draw" style="--d:1.4s;--len:330" marker-end="url(#ah)"/>
<path id="pl" d="M560 200 L620 200 L620 320 L700 320" class="wg" data-r="draw" style="--d:2.4s;--len:330" marker-end="url(#ag)"/>
<path d="M290 200 L400 200" class="wl" data-r="draw" style="--d:.8s;--len:120" marker-end="url(#ah)"/>
<path id="pf1" d="M1280 70 L1380 70 L1380 170 L1430 170" class="wl" data-r="draw" style="--d:3.6s;--len:260" marker-end="url(#ah)"/>
<path id="pf2" d="M1345 320 L1380 320 L1380 230 L1430 230" class="wg" data-r="draw" style="--d:3.8s;--len:180" marker-end="url(#ag)"/>
<g data-r="pop" style="--d:.3s;transform-origin:145px 200px"><rect x="0" y="125" width="290" height="150" class="bx on"/><text x="145" y="190" class="t1">Token search</text><text x="145" y="232" class="t2">18 photo versions</text></g>
<g data-r="pop" style="--d:1.0s;transform-origin:480px 200px"><path d="M480 120 L560 200 L480 280 L400 200 Z" class="bx on"/><text x="480" y="210" class="t3">z ≥ 6.1?</text></g>
<g data-r="pop" style="--d:1.9s;transform-origin:1020px 70px"><rect x="760" y="10" width="520" height="120" class="bx lime"/><text x="785" y="60" class="t1 l">Sure · 84 % of photos</text><text x="785" y="102" class="t2 l">token #1 + 4 shifted looks = 5 places</text></g>
<g data-r="pop" style="--d:2.9s;transform-origin:760px 320px"><circle cx="760" cy="320" r="58" class="bx"/><text x="760" y="330" class="t3">vote</text></g>
<g data-r="fade" style="--d:3.1s"><text x="840" y="292" class="t2 l">Unsure · 16 %: three lists vote</text><text x="840" y="330" class="t4 l">photo as logged · edges (CFOG) · whole view</text><text x="840" y="366" class="t4 l">→ up to 30 places</text></g>
<g data-r="pop" style="--d:4.2s;transform-origin:1565px 200px"><rect x="1430" y="125" width="270" height="150" class="bx on"/><text x="1565" y="190" class="t1">Fine</text><text x="1565" y="232" class="t2">matching</text></g>
<circle r="8" class="fd"><animateMotion dur="2.4s" repeatCount="indefinite" begin="2.2s"><mpath href="#pu"/></animateMotion></circle>
<circle r="8" class="fd"><animateMotion dur="2.4s" repeatCount="indefinite" begin="4.6s"><mpath href="#pf1"/></animateMotion></circle>
<circle r="7" class="fd g"><animateMotion dur="2.8s" repeatCount="indefinite" begin="3.4s"><mpath href="#pl"/></animateMotion></circle>
</svg>'''
proofs = [("z", "how far #1 stands above the best 200 places"), ("843 / 843", "photos with z ≥ 6.1 had #1 right"), ("36", "photos rescued by the vote")]
recall = [("Right place first", "0.966", "0.914"), ("In the first 5", "0.982", "0.974"), ("In the list", "0.986", "0.982")]
OUTS.append(slide(
  '<h2>Trust the top place when it <em>stands out</em></h2>' + svg
  + '<div class="d7-proof" style="left:110px;top:722px;width:1700px">' + "".join(f'<p data-r="up" style="--d:{4.6 + .3 * i:.1f}s"><b class="lime">{a}</b> {b}</p>' for i, (a, b) in enumerate(proofs)) + '</div>'
  + '<div class="d7-tiles" style="left:110px;top:800px;width:1700px">' + "".join(
      f'<div class="d7-tile" data-r="flip" style="--d:{5.4 + .25 * i:.2f}s"><p class="cap">{a}</p><p class="pair"><span><b class="num lime" data-count="{x}">{x}</b><i>d1</i></span><span><b class="num" data-count="{y}">{y}</b><i>dev2</i></span></p></div>' for i, (a, x, y) in enumerate(recall)) + '</div>',
  "The key number is z: how far the best place stands above the best 200. When z is above 6.1, the best place was right on every one of 843 photos in d1 and dev2, so fine gets just that place and four shifted crops around it. That is 84 percent of photos. When token search is unsure, mostly from high up, three lists vote: token search on the photo exactly as logged, edge search and whole-view search, up to 30 places. The vote put the right place in the list for 36 photos the best version had missed. Result: the right place is first for 97 percent of d1 and 91 percent of dev2, and in the list for 98 to 99 percent.",
  3))

# ------------------------------------------------------------------ 7-8 Fine matching (hand-made slides, unchanged)
OUTS.append(old("We chose LoFTR, then taught it our task"))
OUTS.append(old("From candidate to ground alignment"))

# ------------------------------------------------------------------ 9 Abstention + rescue
rungs = [("0", "Standing answer", "coarse’s top place if it is sure (z ≥ 6.1) and the photo is not flat; else no match"),
         ("1", "Top places, then a bar", "accept at ≥ 145 agreeing pairs (218 below 1 km); the strongest wins"),
         ("2", "Second chances: rescue", "near miss → tighter crop · few pairs but edges line up sharply → z rescue"),
         ("3", "Deeper places", "places 10–30, only if nothing passed and time remains"),
         ("4", "Veto", "another place > 8σ away with ≥ half the pairs → no match")]
lad = "".join(f'<div class="d7-rung{" v" if i == 4 else ""}" data-r="swing" style="left:{110 + 34 * i}px;top:{318 + 104 * i}px;--d:{.5 + .55 * i:.2f}s"><b class="n">{n}</b><div><p class="h">{a}</p><p class="s">{b}</p></div></div>' for i, (n, a, b) in enumerate(rungs))
score = [("+10", "≤ 1σ"), ("+6", "≤ 2σ"), ("+3", "≤ 4σ"), ("0", "≤ 8σ"), ("−20", "beyond 8σ"), ("0", "no match")]
OUTS.append(slide(
  '<h2>One wrong answer cancels two perfect ones, so we <em>answer only on strong proof</em></h2>' + lad
  + '<div class="d7-out" style="left:110px;top:858px"><span class="yes" data-r="pop" style="--d:3.4s">Answer · sent at once</span><span class="no" data-r="pop" style="--d:3.7s">No match · 0 points</span></div>'
  + up("SCORING", .6, "position:absolute;left:1180px;top:318px", "p", "k")
  + '<div class="d7-score" style="left:1180px;top:360px;width:630px">' + "".join(f'<div data-r="flip" class="{"bad" if v == "−20" else "nm" if b == "no match" else ""}" style="--d:{.8 + .1 * i:.1f}s"><b>{v}</b><span>{b}</span></div>' for i, (v, b) in enumerate(score)) + '</div>'
  + up("one −20 cancels two +10", 1.6, "position:absolute;left:1180px;top:478px;font-size:27px", "p", "g")
  + '<div class="d7-tiles col inl" style="left:1180px;top:540px;width:630px">'
  + f'<div class="d7-tile" data-r="flip" style="--d:4.2s"><b class="num lime" style="font-size:66px" data-count="0">0</b><p class="cap">wrong answers on d1 and dev2, 1,000 photos</p></div>'
  + f'<div class="d7-tile" data-r="flip" style="--d:4.5s"><b class="num" style="font-size:66px">16 · 12</b><p class="cap">no match, d1 · dev2</p></div>'
  + f'<div class="d7-tile" data-r="flip" style="--d:4.8s"><b class="num" style="font-size:66px;color:#E5735A">−305</b><p class="cap">points if we had answered those 28 anyway</p></div>'
  + '</div>'
  + up('True area blanked from the map: <b>13</b> answers in 1,368 photos · veto off: <b>98</b>', 5.4, "position:absolute;left:1180px;top:852px;width:630px;font-size:24px", "p", "g"),
  "A wrong answer costs minus 20 and a perfect one earns 10, so one mistake cancels two perfect answers; no match costs nothing. So we answer only on strong proof. From the first second we hold a standing answer: coarse's top place if it is very sure, otherwise no match. Fine matching then tries the top places, and a place is accepted only if at least 145 point pairs agree, 218 below one kilometre. Near misses get a second chance: a tighter crop, or a rescue when the edges line up sharply. If nothing passes we go deeper, to places 10 to 30, while time lasts. Last, a veto: if a place far away has at least half as many agreeing pairs, two places look right and we stay silent. With the true area blanked from the map it let only 13 answers through in 1,368 photos; switched off, 98. Result: zero wrong answers on d1 and dev2, with 16 and 12 left unanswered; answering those anyway would have cost 305 points.",
  5))

# ------------------------------------------------------------------ 10 Answer correction (draft 6 walk scene + whole-set numbers)
w = old("Height and tilt move us from the photo to the drone")
w = retitle(w, "Answer correction: step back <em>to the drone</em>")
w = w.replace("</section>",
  '<div class="d7-tiles inl sm" style="left:870px;top:870px;width:940px">'
  + '<div class="d7-tile" data-r="flip" style="--d:7.9s"><b class="num" style="font-size:44px">78 → <span class="lime">7.9 m</span></b><p class="cap">dev2 median error: photo centre → final answer</p></div>'
  + '<div class="d7-tile" data-r="flip" style="--d:8.4s"><b class="num lime" style="font-size:44px">+0.084</b><p class="cap">score from DEM height above ground, hilly HyTES</p></div>'
  + '<div class="d7-tile" data-r="flip" style="--d:8.9s"><b class="num" style="font-size:44px">3,763 → <span class="lime">4,438</span></b><p class="cap">d1 points: coarse’s sure answers, corrected by fine</p></div>'
  + '</div>\n</section>')
w = remod(w, 6)
OUTS.append(renote(w,
  "A match tells us where the camera looked, point G, not where the drone was. There is no gimbal, so when the drone leans the view slides sideways. We correct the answer: step back by height above ground times the tangent of the tilt, with height from the terrain model, then blend the IMU tilt with the tilt the matched points measure. On this dev2 photo, G was 11 metres off; after the step and the blend, 3 metres, full score. Over all of dev2 the median error goes from 78 metres to 7.9. The terrain height adds 0.084 on hilly HyTES flights. And fine corrects coarse: on the d1 photos where coarse was already sure, fine took the score from 3,763 to 4,438 points."))

# ------------------------------------------------------------------ 11 Edge: Jetson Orin NX
bars = [("first run", 25.3), ("1", 18.4), ("+ 2", 17.2), ("+ 3", 16.0), ("+ 4", 14.4)]
PX, BASE = 14, 800
chart = '<div class="d7-stair" style="left:110px;top:300px;width:880px;height:600px">'
chart += f'<div class="dl" data-r="grow" style="--d:.4s;top:{BASE - 300 - 28.5 * PX:.0f}px"><span>28.5 s · we answer by</span></div>'
for i, (lab, v) in enumerate(bars):
    hgt, x = v * PX, 40 + i * 170
    chart += f'<div class="bar{" first" if i == 0 else ""}{" last" if i == 4 else ""}" data-r="growy" style="--d:{.8 + .45 * i:.2f}s;left:{x}px;top:{BASE - 300 - hgt:.0f}px;height:{hgt:.0f}px"><b>{v}</b></div><p class="bl" style="left:{x}px;top:{BASE - 300 + 14}px">{lab}</p>'
chart += '<p class="cap" style="top:0">median seconds per photo on the board</p></div>'
meth = [("1", "Transform the map once", "C = F⁻¹( F(M) · F(q)* )", "11.0 → 4.1 s", "+2.6 GB"),
        ("2", "RANSAC under the GPU", "T ≈ n · max(GPU, CPU)", "−1.2 s", "+0 GB"),
        ("3", "Start fine matching early", "on token search’s top place", "−0.4 s", "+0.1 GB"),
        ("4", "Fused GPU kernels", "one match window", "282 → 233 ms", "exact or near"),
        ("5", "Never rush an answer", "start only if time left > 1.5 t̂ + 0.5 s", "0 wrong", "out of time = 0")]
rows = '<div class="d7-meth" style="left:1060px;top:300px;width:750px">' + "".join(
  f'<div data-r="swing" style="--d:{1.0 + .45 * i:.2f}s"><b class="n">{n}</b><div class="m"><p class="h">{a}</p><p class="f">{f}</p></div><div class="v"><p class="lime">{tm}</p><p class="g">{ram}</p></div></div>' for i, (n, a, f, tm, ram) in enumerate(meth)) + '</div>'
big = [('<span class="g" style="font-size:44px">0.884 →</span> <span data-count="0.967">0.967</span>', "dev1 score on the board · 0 wrong"), ('<span data-count="15.1">15.1</span> s', "median per photo · max 28.6 s"), ('<span data-count="11.5">11.5</span> GB', "peak memory of 16 GB")]
bot = '<div class="d7-big" style="left:110px;top:858px;width:1700px">' + "".join(f'<div data-r="flip" style="--d:{3.6 + .3 * i:.1f}s"><p class="num lime">{a}</p><p class="cap">{b}</p></div>' for i, (a, b) in enumerate(big)) + '</div>'
OUTS.append(slide('<h2>On the Jetson Orin NX: <em>25 s → 15 s</em> a photo</h2>' + chart + rows + bot,
  "The board is a Jetson Orin NX at 15 watts. Our first full run took 25 seconds a photo and scored 0.884: it lost points to time, not to wrong answers, 24 of 500 photos went over 30 seconds. Five methods. One: transform the map once, and all 18 versions of the photo share it; token search drops from 11 to 4 seconds. Two: RANSAC runs on a CPU thread under the next GPU window. Three: fine matching starts on token search's top place while the other searches finish. Four: fused GPU kernels cut a match window from 282 to 233 milliseconds. Five: we never start a candidate that cannot finish, so running out of time costs zero, never minus twenty. The freed time checks more places: all 500 dev1 photos, 0.967, no wrong answer, 15 seconds a photo, 11.5 gigabytes at peak.",
  7))

# ------------------------------------------------------------------ 12 Final fine-tuning on the given map (kept empty for now)
OUTS.append(slide(
  '<h2>Final fine-tuning on <em>the given map</em></h2>'
  + '<div class="d7-empty" data-r="fade" style="left:110px;top:420px;width:760px;height:470px;--d:.8s"><p class="k">To be added</p></div>',
  "Placeholder: final fine-tuning using the given map. Content to come.",
  8, cls="w", shot="meet", t="6"))

# ------------------------------------------------------------------ 13 Results (required summary, draft 6)
OUTS.append(remod(old("Results: no wrong answers on either region"), 9))

# ------------------------------------------------------------------ 14 Limitations + thank you
lim = [("We lose points by staying silent", "dev1: 170 of the 182 points lost are 17 photos we chose not to answer", True),
       ("Featureless ground", "water, haze and flat farmland give the matcher few points; we abstain on about half", False),
       ("Extreme height", "near 3 km views are wide and heat contrast is low", False),
       ("Repeating ground", "2 wrong answers in more than 3,600 photos from three other sets", False),
       ("Narrow pose search", "token search tries ±10° heading and ±7 % scale around the metadata", False),
       ("Hand-set rules, tight memory", "fixed bars (z ≥ 6.1, 145 pairs); 11.5 of 16 GB used on the board", False)]
OUTS.append(slide(
  '<h2>Where we lose points, and <em>what still limits us</em></h2>'
  + '<div class="d7-lim" style="left:110px;top:300px;width:1700px">' + "".join(f'<div class="{"on" if on else ""}" data-r="flip" style="--d:{.4 + .3 * i:.1f}s"><p class="h">{a}</p><p class="s">{b}</p></div>' for i, (a, b, on) in enumerate(lim)) + '</div>'
  + up('Thank you. <span class="g">Questions welcome.</span>', 2.6, "position:absolute;left:110px;top:842px;font-size:60px;font-weight:800")
  + up('<span class="num lime" style="font-size:60px">5709</span>', 3.0, "position:absolute;right:110px;top:842px"),
  "Where do the missing points go? On dev1, 170 of the 182 points lost are photos where we chose to say no match. Featureless ground is hardest: water, haze and flat fields. Very high flights are next. Repeating ground can still fool the matcher: two wrong answers in more than 3,600 photos from other sets. Token search looks only near the logged heading and scale, our rules are hand-set, and the board leaves little memory for a larger model. Thank you; we are happy to take questions.",
  9))

# ------------------------------------------------------------------ Backup (not counted)
BK = 10
backs = [s for s in secs[secs.index(old("Backup")):]]
for s in backs: OUTS.append(remod(s, BK))
OUTS.append(remod(old("On the Jetson, a photo takes 15 s, never over 30"), BK))  # draft 6 board slide, now a backup

page = head + "\n\n".join(OUTS) + tail
page = page.replace("<title>Team 5709, UAV visual geo-localisation</title>", "<title>Team 5709 · end-term · draft 7</title>")
page = page.replace('<link rel="stylesheet" href="deck.css">', '<link rel="stylesheet" href="deck.css">\n<link rel="stylesheet" href="draft7.css">')
open(OUT, "w", encoding="utf-8").write(page)
main = sum(1 for s in OUTS if f'data-mod="{BK}"' not in s)
print(f"{len(OUTS)} slides: {main} main + {len(OUTS) - main} backup")
