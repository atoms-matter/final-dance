"""Draft 10 (from draft 9, 12 Dec review): title alignment, architecture overview, datasets, preprocessing (photo + DEM), rankers, fusion and z, LoFTR rectification + matching, matchers, abstention wording.
Draft 9 (from draft 8, 11 Dec review 2): title, pipeline, data, preprocessing disc, candidate selection, LoFTR, matchers by height, abstention auto-play, answer-correction points, edge fixes + two edge backups.
Draft 8 (from draft 7): new data, preprocessing, coarse (2), fine (2), abstention (teammate flowchart) and answer-correction slides; backups without 3D.
Draft 7: the end-term deck in the team's 14-slide order, built on draft 6 (fine content).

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
ttl = old("Finding a thermal photo on a satellite map").replace("<span>End-term</span>", "<span></span>").replace('style="--d:1.1s;width:1300px;line-height:1.2"', 'style="--d:1.1s;width:780px;line-height:1.25;font-size:38px;color:#C7F08A"')
OUTS.append(renote(ttl,
  "Good morning, we are team 5709. Our task: a drone's thermal photo, a satellite map, and 30 seconds on a 15 watt board to say where the drone is. In one line: we search the whole map three ways, check the best places with matchers we tuned for thermal, and answer only when we are sure. Behind me is the organisers' dev2 map with one of their photos where our system placed it."))

# ------------------------------------------------------------------ 2 Full pipeline (required: first slide after the title)
OUTS.append(renote(retitle(old("Search wide, check closely, then locate"), "Architecture <em>overview</em>"),
  "The whole system on one slide. Each photo is first rectified: lens undistorted, the tilt in its metadata removed and turned north-up, which is what the animation shows. Coarse retrieval searches the 5 km circle three ways, and rank fusion leaves 30 places in order. Fine matching checks those places with LoFTR, RANSAC consensus and plausibility checks. Only a verified match is corrected, from where the camera looked to the drone, with the metadata tilt and the PnP tilt, and becomes the latitude and longitude. If nothing is verified, the answer is no match: a wrong answer costs minus 20 and silence costs nothing. If coarse is already very sure, z of 6.1 or more, its place is sent early as a provisional answer. Everything is answered by 28.5 seconds on the Jetson."))

# ------------------------------------------------------------------ 3 Data
chips = [("Thermal query", "LWIR, 320 × 256, 16-bit"), ("Satellite map", "Cartosat-3 PAN, 0.28 m"), ("Flying height", "100 m – 3 km"), ("Organiser sets", "dev1 · dev2")]
tu = "".join(f'<div class="plate" data-r="pop" style="position:relative;width:112px;height:92px;--d:{1.0 + .08 * i:.2f}s"><img src="assets/tuavg_{i}.png" alt="" style="object-position:top"></div>' for i in range(4))
hyk = [("barren", "Barren, 1,317 m"), ("urban", "Urban, 486 m"), ("shrub", "Shrubland, 465 m"), ("hills", "Hills, 448 m")]
hy = "".join(f'<div data-r="flip" style="position:relative;width:150px;--d:{1.4 + .1 * i:.2f}s"><div class="plate" style="position:relative;width:150px;height:86px"><img src="assets/hy_{k}_t.jpg" alt=""></div><div class="plate" style="position:relative;width:150px;height:86px;margin-top:4px"><img src="assets/hy_{k}_m.jpg" alt=""></div><p style="font-size:17px;color:#8C9A98;margin-top:6px">{n}</p></div>' for i, (k, n) in enumerate(hyk))
split = [("Thermal-UAV", "real drone thermal, one city", "fine + coarse", "held-out split"), ("HyTES", "NASA airborne thermal, rendered as drone views", "fine + coarse", "held-out sites"), ("NAIP render", "NAIP imagery on 3DEP terrain, rendered", "—", "test only"), ("dev1 · dev2", "organiser flights and maps", "—", "test only, 500 each")]
tbl = '<div data-r="fade" style="position:absolute;left:760px;top:566px;width:1050px;--d:2s;font-size:20px;line-height:1.25">' + '<div style="display:grid;grid-template-columns:190px 1fr 170px 200px;gap:6px 18px;font:400 17px var(--mono);color:#8C9A98;letter-spacing:.08em;border-bottom:1px solid #2B3537;padding-bottom:6px"><span>DATASET</span><span>WHAT IT IS</span><span>TRAIN</span><span>TEST</span></div>' + "".join(f'<div style="display:grid;grid-template-columns:190px 1fr 170px 200px;gap:6px 18px;padding:7px 0;border-bottom:1px solid #1B2426"><b>{a}</b><span style="color:#B9C4BF">{b}</span><span style="color:{"#8CC63F" if c != "—" else "#5E6F66"}">{c}</span><span>{d}</span></div>' for a, b, c, d in split) + '</div>'
OUTS.append(slide(
  '<h2>Datasets we used</h2>'
  '<div class="plate d7-gap" data-r="swing" style="left:110px;top:300px;width:560px;height:240px;--d:.3s"><img src="assets/wipe_map.jpg" alt=""><img class="wipe-top" src="assets/wipe_thermal.jpg" alt="" style="position:absolute;inset:0"><div class="scan"></div><span class="tag" style="left:12px;top:12px">THERMAL</span><span class="tag" style="right:12px;top:12px">PAN MAP</span></div>'
  + '<div class="d7-chips" style="left:110px;top:556px;width:560px">' + "".join(f'<div data-r="flip" style="--d:{.6 + .1 * i:.1f}s"><b>{a}</b><span>{b}</span></div>' for i, (a, b) in enumerate(chips)) + '</div>'
  + up("TRAIN AND TEST SPLIT", .9, "position:absolute;left:760px;top:290px", "p", "k")
  + f'<div style="position:absolute;left:760px;top:330px;display:grid;grid-template-columns:112px 112px;gap:8px">{tu}</div>'
  + up("<b>Thermal-UAV</b><br><span class='g' style='font-size:18px'>real drone, one city</span>", 1.3, "position:absolute;left:760px;top:528px;width:240px;font-size:20px;line-height:1.2;display:none")
  + f'<div style="position:absolute;left:1010px;top:330px;display:flex;gap:12px">{hy}</div>'
  + tbl,
  "Each test case is one thermal photo, 320 by 256, flown from 100 metres to 3 kilometres, and the map is a grey Cartosat-3 photo; thermal sees heat and the map sees light, so the same road can be bright in one and dark in the other. Real thermal drone photos with maps are scarce: Thermal-UAV is real but covers one city. So most training pairs are generated. From a HyTES strip, NASA's airborne thermal imager, bad strips are dropped, the radiance is moved to drone height, strips are joined on a map grid, and frames are ray cast through the dev camera over real terrain at sampled poses, then a sensor model adds the camera's noise. The map half of the pair is NAIP in the US or Sentinel-2 elsewhere, cut at the same footprint, so the position is known exactly. The NAIP render set is made the same way from NAIP imagery on 3DEP terrain, with a map four years older. The split: Thermal-UAV and HyTES train both stages and keep held-out parts for testing; the NAIP render and the organisers' dev1 and dev2 are test only.",
  1, scene="synth"))

# ------------------------------------------------------------------ 4 Preprocessing (3D stack, static camera, labels fixed, few words)
pre = retitle(old("The map becomes five products, once"), "<em>Preprocessing</em>")
pre = re.sub(r'<div class="side".*?</div>(?=<div class="lab)', '', pre, count=1, flags=re.S)
for a, b in (("--d:2.6s", "--d:3.4s"), ("--d:3.0s", "--d:3.6s"), ("--d:3.4s\"><b style=\"font-size:40px\">Edges", "--d:3.8s\"><b style=\"font-size:40px\">Edges"), ("--d:3.8s\"><b style=\"font-size:40px\">Features", "--d:4.0s\"><b style=\"font-size:40px\">Features")):
    pre = pre.replace(a, b, 1)
pre = pre.replace('font-size:40px', 'font-size:34px').replace('font-size:30px', 'font-size:24px')
pre = pre.replace('data-shot="stack"', 'data-shot="stack" data-scene="prep"', 1)
for a, b in (("Sharp map</b><br><span class=\"g\" style=\"font-size:24px\">read by fine matching", "Sharp map</b><br><span class=\"g\" style=\"font-size:24px\">0.5 m, stretched 1st–99.5th %"),
             ("Terrain</b><br><span class=\"g\" style=\"font-size:24px\">gives true height", "Terrain (DEM)</b><br><span class=\"g\" style=\"font-size:24px\">GLO-30, map + 20 km"),
             ("Edges</b><br><span class=\"g\" style=\"font-size:24px\">read by edge search", "Edges</b><br><span class=\"g\" style=\"font-size:24px\">CFOG copies, 2–64 m per pixel"),
             ("Features</b><br><span class=\"g\" style=\"font-size:24px\">read by token search", "Features + window vectors</b><br><span class=\"g\" style=\"font-size:24px\">DINOv2 tokens (int8) · BoQ / MegaLoc bank")):
    assert a in pre, a; pre = pre.replace(a, b)
pre = remod(pre, 2)
OUTS.append(renote(pre,
  "The map arrives before the test, so everything slow happens once, offline. These are the layers of the dev2 map: the sharp half-metre copy for fine matching, stretched between its 1st and 99.5th percentile; terrain from the Copernicus GLO-30 elevation model, cut to the map plus 20 kilometres; the CFOG edge copies; and the features: DINOv2 tokens compressed to 128 numbers in int8, plus one BoQ and MegaLoc vector per map window. The token store has 18 zoom levels, so a photo from any height meets the map at its own scale. About 180 gigabytes for 100 by 100 kilometres, about 45 for the 50 by 50 kilometre test map. Each photo is prepared once: lens undistorted with its five coefficients, stretched between its 1st and 99th percentile, and warped to a straight-down, north-up view from its metadata. The terrain matters: the metadata height is above take-off, not above the ground below; the DEM corrects it, which cuts the scale error of the map crop from 12.6 to 4 percent, and the same height is used again when we correct the answer."))

# ------------------------------------------------------------------ 5 Coarse retrieval: the three rankers (no heading)
OUTS.append(slide('',
  "Coarse retrieval has three rankers. Before any of them runs, the photo is rectified: the tilt in its metadata is removed so it looks straight down, and it is turned to true north using the compass plus the magnetic declination, at the map's scale. One, token search: DINOv2, read at its ninth layer, describes every small patch, and the photo's patches slide over the stored map; the best overlaps become candidate places. This is our own method. Each photo is tried as 18 versions: three headings, three scales, both heat polarities. We added a LoRA adapter, W, on the photo side only, trained on HyTES and Thermal-UAV with a loss on the z-score: the goal is that the true place stands out more, and look-alike peaks are pushed down. It is folded into the weights at load. Two, BoQ and MegaLoc: place-recognition networks that squeeze a whole view into one vector, sharing one DINOv2 trunk. These are pretrained models. We trained only the photo side, with LoRA adapters and a contrastive loss on thermal and map pairs; the map side stays as released, so the map bank never needs rebuilding. The goal: a thermal photo's vector lands next to its own map window. Three, CFOG: a hand-built edge descriptor in nine directions that ignores whether an edge goes dark to bright, so flipped heat still matches. It is pure maths and gives three lists: CFOG at the scale closest to the photo's own, CFOG twice as coarse, and a structural variant that also keeps edge strength. It needs no training.",
  3, scene="rank3"))

# ------------------------------------------------------------------ 6 Coarse retrieval: candidate selection
OUTS.append(slide('<h2>Candidate selection: <em>fuse, then look around</em></h2>',
  "Five lists come out of the three rankers. A weighted reciprocal-rank vote merges them: a place earns weight over 60 plus its rank from every list it appears in; token search and whole-view count double; entries closer than the scoring radius count as one place. Then the confidence, z: take the scores of token search's 200 best peaks; z is how many standard deviations the best one, s, sits above their mean. Weighted rank fusion. Read the left as one candidate place p: it is first in token search's list, third in BoQ plus MegaLoc, second in CFOG fine, and so on. Each list adds w over 60 plus that rank, so agreeing lists beat any single first place. Then z: how far token search's best place stands above the best 200. At z of 6.1 or more we trust number one and send only it and its looks. On the right, the diagonal looks. Number one is often the right place but a little off-centre, so fine matching also tries four crops shifted 160 metres along the diagonals, 113 metres on each axis of a crop of about 600 metres, so they overlap. The graph is the ablation on the submitted code, 1,360 photos: points gained over no looks for each shift; 160 metres gains the most, 156 points, and no setting adds a wrong answer.",
  3, scene="cand"))

# ------------------------------------------------------------------ 7 Fine matching: why LoFTR, and what we trained (one picture)
OUTS.append(slide('<h2>Fine matching with <em>LoFTR</em></h2>',
  "On held-out thermal-satellite pairs, testing the matcher on its own, MINIMA-LoFTR gave the best trade-off among public matchers. We trained it in steps: the Thermal-SAT base, then our two matchers. Points per pair went 4.6, 6.9, 8.7 out of 10, and the final pair is faster than the public model: 29 down to 20 milliseconds. One design choice: we stop after the coarse transformer. LoFTR's own refinement step, the fine transformer, is never run, and there is no confidence cut: every mutual pair goes to RANSAC. On thermal against a map, more than half of the correct matches have low confidence, so the usual cut throws them away; the backup shows this raised correct placements from 0.88 to 0.95 on our pair test. On the right, what LoFTR sees on our real photo. First the photo is rectified: lens undistorted, the metadata tilt removed, turned north-up at the matching scale. Then LoFTR cuts both images into 8 by 8 pixel cells and gives each a feature; the coarse transformer lets every cell compare with cells of its own image and of the map. A cell pairs with the map cell that also picks it back. Same colour means the same place; the white pairs that fade are the outliers RANSAC rejects.",
  4, scene="fine1"))

# ------------------------------------------------------------------ 8 Fine matching: altitude split + RANSAC
OUTS.append(slide('<h2>A matcher per height, then <em>window by window</em></h2>',
  "We switch matcher at one kilometre, using only the photo's own altitude. Above it, the High-altitude backbone-FT: from high up the ground itself looks different, so besides the coarse transformer we also retrain the upper backbone layers, on thermal-satellite pairs from one to three kilometres. Below it, the Low-altitude adapter: the base stays frozen and one small trained block is added, trained on HyTES and Thermal-UAV below one kilometre; close up, a small correction is enough. The map crop around a candidate is matched in 640 by 480 windows. On our example, windows 1 and 2 find only 38 and 41 agreeing pairs; window 3 finds 795, past the 322 early-stop bar, so window 4 is never run. Inside a window, RANSAC fits the one placement, a homography, that most pairs agree with. Pairs within 8 pixels of it are inliers; enough inliers and the place passes.",
  4, scene="fine2"))

# ------------------------------------------------------------------ 9 Abstention + rescue (teammate's flowchart, unchanged)
OUTS.append(slide('<h2>Abstention <em>&amp; Rescue</em></h2><div class="afc" data-r="fade" style="--d:.5s"></div>',
  "Each click adds one part. Thirty places come from coarse search. If coarse is very sure, a provisional answer goes out at once. Fine matching then tries the top nine: the top five and four looks. Every candidate goes through the same test: map crop, LoFTR windows, RANSAC per window, geometry gates, and the inlier bar, 145 at one kilometre and above, 218 below. The first that passes is accepted, then checked by the ambiguity veto: if another place far away has at least half as many agreeing pairs, we cannot tell them apart. If it survives, it is a verified match and the supervisor sends it. If nothing passes: a tighter re-crop for near misses, a z-rescue when edge search agrees sharply, then places 10 to 30. If still nothing, a late z-rescue, else no match, which scores zero. A veto beats everything, including the provisional answer.",
  5))

# ------------------------------------------------------------------ 10 Answer correction
OUTS.append(slide('<h2>Estimating the final <em>latitude and longitude</em></h2>',
  "The match tells us where the camera was looking, point G. There is no gimbal, so when the drone leans the view slides sideways, and we have to step back to the point below the drone: height above ground times the tangent of the tilt. Height above the ground comes from the GLO-30 DEM. The tilt comes from two places. First, the metadata: the pitch and roll logged with every photo, off by about a degree. Second, the match itself: we place the matched points on 3D terrain and solve for the camera angle that best fits them, which is called PnP. That measures this photo's own tilt. We blend the two: the more precise the PnP tilt, the more weight it gets, and if it disagrees with the metadata tilt by more than three degrees we ignore it. The chart is dev2's score at each step, with the median error under each bar. In points: answering at the photo centre would score minus 2,520 on dev2; the step back with the metadata tilt makes it 4,046 and the blend 4,521.",
  6, scene="corr"))

# ------------------------------------------------------------------ 11 Edge: Jetson Orin NX
bars = [("first run", 25.3), ("1", 18.4), ("+ 2", 17.2), ("+ 3", 16.0), ("+ 4", 14.4)]
PX, BASE = 14, 800
chart = '<div class="d7-stair" style="left:110px;top:300px;width:880px;height:600px">'
chart += f'<div class="dl" data-r="grow" style="--d:.3s;top:{BASE - 300 - 30 * PX:.0f}px;border-top:2px solid #8C9A98"><span style="left:0;right:auto;color:#8C9A98">limit 30 s</span></div>'
chart += f'<div class="dl" data-r="grow" style="--d:.4s;top:{BASE - 300 - 28.5 * PX:.0f}px"><span style="top:6px">our stop 28.5 s</span></div>'
for i, (lab, v) in enumerate(bars):
    hgt, x = v * PX, 40 + i * 170
    chart += f'<div class="bar{" first" if i == 0 else ""}{" last" if i == 4 else ""}" data-r="growy" style="--d:{.8 + .45 * i:.2f}s;left:{x}px;top:{BASE - 300 - hgt:.0f}px;height:{hgt:.0f}px"><b>{v}</b></div><p class="bl" style="left:{x}px;top:{BASE - 300 + 14}px">{lab}</p>'
chart += '<p class="cap" style="top:0">median per photo, same photos in every run</p></div>'
meth = [("1", "Transform the map once", "C = F⁻¹( F(M) · F(q)* )", "11.0 → 4.1 s", "+2.6 GB"),
        ("2", "RANSAC under the GPU", "T ≈ n · max(GPU, CPU)", "−1.2 s", "+0 GB"),
        ("3", "Start fine matching early", "on token search’s top place", "−0.4 s", "+0.1 GB"),
        ("4", "Fused GPU kernels", "one match window", "282 → 233 ms", "exact or near")]
rows = '<div class="d7-meth" style="left:1060px;top:330px;width:750px">' + "".join(
  f'<div data-r="swing" style="--d:{1.0 + .45 * i:.2f}s"><b class="n">{n}</b><div class="m"><p class="h">{a}</p><p class="f">{f}</p></div><div class="v"><p class="lime">{tm}</p><p class="g">{ram}</p></div></div>' for i, (n, a, f, tm, ram) in enumerate(meth)) + '</div>'
big = [('<span class="g" style="font-size:44px">0.884 →</span> <span data-count="0.967">0.967</span>', "dev1 score on the board · 0 wrong"), ('<span data-count="15.1">15.1</span> s', "median, all 500 photos · max 28.6 s"), ('<span data-count="11.5">11.5</span> GB', "peak memory of 16 GB")]
bot = '<div class="d7-big" style="left:110px;top:858px;width:1700px">' + "".join(f'<div data-r="flip" style="--d:{3.6 + .3 * i:.1f}s"><p class="num lime">{a}</p><p class="cap">{b}</p></div>' for i, (a, b) in enumerate(big)) + '</div>'
OUTS.append(slide('<h2>On the Jetson Orin NX: <em>25 s → 15 s</em> a photo</h2>' + chart + rows + bot,
  "The board is a Jetson Orin NX at 15 watts. Our first full run took 25 seconds a photo and scored 0.884: it lost points to time, not to wrong answers, 24 of 500 photos went over 30 seconds. Four methods. One: transform the map once, and all 18 versions of the photo share it; token search drops from 11 to 4 seconds. Two: RANSAC runs on a CPU thread under the next GPU window. Three: fine matching starts on token search's top place while the other searches finish. Four: fused GPU kernels cut a match window from 282 to 233 milliseconds. The time limit is 30 seconds; we stop starting work at 28.5, because a GPU step already running cannot be cut. The backups show the proof. The freed time checks more places: all 500 dev1 photos, 0.967, no wrong answer, 15 seconds a photo, 11.5 gigabytes at peak.",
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

# ------------------------------------------------------------------ Backup (not counted): ablations first, by stage; walkthrough at the end
BK = 10
import sys; sys.path.insert(0, HERE); import backups
backs = [s for s in secs[secs.index(old("Backup")):]]
def flat(s):
    t = title_of(s)
    s = re.sub(r' data-shot="[^"]*"', "", s); s = re.sub(r' data-t="[^"]*"', "", s)
    s = s.replace('class="slide s-div w"', 'class="slide s-div"').replace('class="slide  w"', 'class="slide  f"')
    if t.startswith("Now let"):
        s = s.replace("</section>", '<div class="plate" data-r="right" style="left:860px;top:300px;width:950px;height:610px;--d:.4s"><img src="assets/hero.jpg" alt=""></div>\n</section>')
    if t.startswith("On our photo"):
        s = s.replace("</section>", '<div class="plate contain" data-r="right" style="left:860px;top:300px;width:950px;height:610px;--d:.4s"><img src="assets/d2_peaks_poster.png" alt=""></div>\n</section>')
    if t.startswith("First we make"):
        s = s.replace("</section>", '<div class="plate contain" data-r="fade" style="left:1000px;top:330px;width:640px;height:580px;background:#0F1314;--d:.4s"><img src="assets/d2_warp.png" alt=""></div>\n</section>')
    if t.startswith("Every set we have"):
        s = s.replace("5,364 photos, 2 wrong", "two wrong answers in all")
    return s

def kicked(s, k): return re.sub(r'<section class="([^"]*)"', lambda m: f'<section class="{m.group(1)}" data-kick="{k}"', s, count=1)
OLD = {title_of(s): remod(flat(s), BK) for s in backs + [old("On the Jetson, a photo takes 15 s, never over 30")]}
def ob(prefix, k=None):
    hit = [v for t, v in OLD.items() if t.startswith(prefix)]
    assert len(hit) == 1, prefix
    return kicked(hit[0], k) if k else hit[0]
EDGE_EXTRA = []
EDGE_EXTRA.append(slide('<h2>The 28.5 s stop holds: <em>no photo past 30 s</em></h2>',
  "Proof that the stop works, from the final board run on all 500 dev1 photos. 468 photos finished in under 20 seconds and all were answered. The 13 that ran past 26 seconds all ended as no match: zero points, never minus twenty. The slowest photo took 28.6 seconds. The engine stops starting new work at 28.5 seconds and waits at most 1.5 seconds more, because a GPU step already running cannot be cut; the longest is about one second. Against our first board run on the same photos: 24 over 30 seconds then, none now.",
  BK, scene="deadline", kick="Edge · Jetson Orin NX"))
EDGE_EXTRA.append(slide('<h2>Never rush: <em>out of time costs 0, not −20</em></h2>',
  "Before each candidate the engine asks: is the time left more than one and a half times what a candidate costs, plus half a second? The estimate starts at one second on every photo and follows the last candidate. On the board, all 13 photos that ran past 26 seconds ended as no match, none wrong. Did we throw away right answers? The same 500 photos on the A100, where the clock never binds, answer 483; the board with the stop answers 485. The two late photos we traced are no match on the A100 as well, after only six seconds: there was nothing to find. We have not yet run the rule switched off on the board; that is the remaining test.",
  BK, scene="rush", kick="Edge · Jetson Orin NX"))


NEW = backups.build(slide, BK)
sl = ob("The right place makes the shortlist").replace("<h2>The right place makes the shortlist 98% of the time, or better</h2>", "<h2>The right place reaches fine matching on <em>98 % of photos or more</em></h2>")
sl = "0.989<".join(sl.rsplit("0.986<", 1)).replace("Share of photos whose true place is among the 30.", "Share of photos whose true place is among the places handed to fine matching. Weakest sites: HyTES terrain sites 0.974, Suffolk 0.817.")
sl = kicked(sl, "Coarse retrieval")
div2 = backs[0].replace(">Backup<", ">How each part works<").replace("Details for questions", "The step-by-step walkthrough").replace('data-notes="Backup slides."', 'data-notes="Walkthrough slides: how each part works, on one photo."')
div2 = remod(flat(div2), BK)
ORDER = [remod(flat(backs[0]), BK).replace("Details for questions", "Ablations, tuning and what we tried, stage by stage"),
  NEW[0], ob("Every set we have", "How we got here"), ob("By height", "How we got here"), NEW[20],
  NEW[1], NEW[2], ob("Preprocessing 100", "Preprocessing"),
  NEW[3], NEW[4], sl, NEW[5], NEW[6], NEW[7],
  *NEW[8:14], *NEW[14:17],
  NEW[17], NEW[18], ob("Over whole sets", "Answer correction"),
  NEW[19], ob("The GPU and CPU", "Edge · Jetson Orin NX"), ob("On the Jetson, a photo takes", "Edge · Jetson Orin NX"), *EDGE_EXTRA,
  div2] + [ob(t, "How it works") for t in ["Now let", "First we make", "Terrain sets", "Token search compares", "It tries 18", "On our photo", "Edge search compares", "Where they agree", "We check the map", "Zoomed in", "One public model", "A match must", "Two places look", "Height and tilt", "The match measures"]]
used = set(id(x) for x in ORDER)
OUTS.extend(ORDER)

page = head + "\n\n".join(OUTS) + tail
page = page.replace("<title>Team 5709, UAV visual geo-localisation</title>", "<title>Team 5709 · end-term · draft 10</title>")
page = page.replace('<link rel="stylesheet" href="deck.css">', '<link rel="stylesheet" href="deck.css">\n<link rel="stylesheet" href="draft7.css">\n<link rel="stylesheet" href="draft8.css">\n<link rel="stylesheet" href="bk.css">')
page = page.replace("over the IMU alone", "over the metadata tilt alone").replace("IMU tilt", "Metadata tilt").replace("the IMU", "the metadata").replace("IMU", "metadata")
page = page.replace('<script src="js/scenes.js"></script>', '<script src="js/edits.js"></script>\n<script src="js/edit-pre.js"></script>\n<script src="js/scenes.js"></script>')
page = page.replace('<script src="js/deck.js"></script>', '<script src="js/deck.js"></script>\n<script src="js/abstain.js"></script>\n<script src="js/edit.js"></script>\n<script src="js/pptx-probe.js"></script>')
open(OUT, "w", encoding="utf-8").write(page)
main = sum(1 for s in OUTS if f'data-mod="{BK}"' not in s)
print(f"{len(OUTS)} slides: {main} main + {len(OUTS) - main} backup")
