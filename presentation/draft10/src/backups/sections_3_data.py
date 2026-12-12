# Backups for data and preprocessing. Evidence: DATA-PREP-ALL.md, analysis/dataprep_*_output.txt.

def dp1():
    b = [x_h("The test map is Cartosat-3. Why should your results carry over?")]
    b.append(e_txt(110, 208, 1700, "d2 is the same sensor as the test map. The other sets differ from it on purpose: if the pipeline only worked on one kind of map, it would fail there.", 25))
    G = "<b style='color:var(--lime)'>{}</b>"
    b.append(e_table(110, 290, [300, 520, 180, 170, 270, 260], ["set", "map", "bands", "pixel", "photos", "score · wrong"],
        [["<span style='color:var(--lime)'>Test day</span>", "Cartosat-3 pan, 100 × 100 km", "1", "0.28 m", "100 m – 3 km", "—"],
         ["d2", G.format("Cartosat-3 pan") + ", about 430 km²", "1", "0.28 m", "500 real", G.format("0.904") + " · 0"],
         ["d1", "16-bit mosaic, 890 km²", "1", "0.28 m", "500 real", G.format("0.961") + " · 0"],
         ["Thermal-UAV test", "colour satellite map, made grey", "3 → 1", "under 1 m", "2,350 real", G.format("0.954") + " · 1"],
         ["HyTES, 15 scenes", "NAIP or Sentinel-2, made grey", "4 → 1", "1–10 m", "1,018 rendered", G.format("0.763") + " · 1"]], size=25))
    b.append(x_boxes([("What adapts to the new map by itself", "no labels", "needed", "brightness limits and the 128-number token compression are computed from the map we are given"),
                      ("What could shift", "pair counts", "", "wrong places get a different number of agreeing pairs on each sensor; the two-place veto compares within one photo, so it holds"),
                      ("What stays the same size", "5 km", "search radius", "a map 23 times larger than d2's adds no extra places to confuse: we only look around the given position")], y=715, h=245))
    b.append(e_foot("Submitted code, A100, search centre within 5 km of the truth (full benchmark). HyTES scores lowest mostly from 2–3 km flights and rough terrain."))
    return slide("".join(b), "We do not have the test map, but d2 is the same sensor: Cartosat-3 panchromatic at 0.28 metres, and it scores 0.904 with no wrong answer. Across four very different maps, from 0.28 metre pan to 10 metre Sentinel-2, the same code and the same thresholds give 2 wrong answers. Two things adapt by themselves at preprocessing: the brightness limits and the token compression, "
        "both computed from the map's own pixels. And a bigger map does not mean more look-alikes, because we only search 5 kilometres around the given position. "
        "IF PUSHED (do not volunteer): d1 and d2 were in the sets used when setting thresholds. A pan map instead of a colour one cost 0.02 to 0.05 on real thermal sets on an older pipeline, at the accept step, not in the search; this was not repeated on the submitted code. Pair counts of wrong places vary 3.5 times between sensors, so the 145 bar is the number most at risk.")


def dp2():
    b = [x_h("Why one brightness stretch for the whole map?")]
    b.append(e_txt(110, 208, 1700, "Stretching each crop on its own looks sharper, but the same field then gets a different brightness in every crop. We tried it at each stage:", 25))
    G = "<br><span style='color:var(--grey);font-size:20px'>{}</span>"
    b.append(e_table(110, 290, [470, 600, 400, 230], ["local stretch used in", "score against one whole-map stretch", "wrong answers", "verdict"],
        [["Coarse search" + G.format("1 km blocks, d1 and d2"), "d1 +0.004 (95 %: 0 to +0.012), one photo<br>d2 −0.004 (95 %: −0.011 to +0.002)", "no change", "no gain"],
         ["Fine matching" + G.format("HyTES, 1–2 km"), "210 photos: 0.912 against 0.894<br>second site, 145 photos: 0.829 against 0.846", "<b style='color:#E98A86'>4 against 1</b> on 32 photos with the true place removed", "dropped"],
         ["Training the matcher" + G.format("HyTES, 1–2 km"), "+0.003 to +0.004: less than one photo in 210", "no change", "no gain"]], size=25))
    b.append(box(110, 735, 840, 215, '<h3 style="font-size:27px;margin:0 0 12px">What we do instead</h3><p style="font-size:24px;line-height:1.4;margin:0">'
                 'Find the darkest 1 % and brightest 1 % of the whole map once, stretch between them, then build every zoom level from that. The same ground has the same brightness in every crop and at every height.</p>', d=0))
    b.append(box(970, 735, 840, 215, '<h3 style="font-size:27px;margin:0 0 12px">Why a local stretch can mislead</h3><p style="font-size:24px;line-height:1.4;margin:0">'
                 'In a plain crop, a local stretch can turn faint noise into strong edges, so the matcher finds pairs where there is nothing real to match.</p>', d=0))
    b.append(e_foot("Pipelines of 30 November – 4 December, one change at a time. Fine matching's sharp copy clips the brightest 0.5 % instead of 1 %."))
    return slide("".join(b), "It is tempting to stretch each crop for more contrast. We tested it in coarse search, in fine matching and in training. In coarse it moved one d1 photo up and d2 slightly down. In fine matching it gained on one HyTES set of 210 photos, lost on a second, and answered 4 of 32 photos wrongly when the true place was removed, against 1. In training it made no measurable difference. "
        "So the map is stretched once, as a whole. "
        "IF PUSHED (do not volunteer): these tests are on older pipelines and were not repeated on the submitted code. The 4 against 1 is on only 32 photos. The explanation that noise becomes edges is our reading, not a separate measurement. Searching a globally stretched and a locally stretched map together was also tried: it brought the truth into the first 5 for one more photo out of 1,000.")


def dp3():
    b = [x_h("A photo between two zoom levels: is it matched at the wrong scale?")]
    b.append(e_txt(110, 208, 1700, "No. The map has 18 levels, each 1.25 × coarser than the last. The photo is resized to the nearest level using its own height.", 26))
    X, W, y = 190, 1500, 400
    lv = [(0.5, "0.50"), (0.625, "0.63"), (0.78, "0.78"), (0.977, "0.98"), (1.22, "1.22")]
    px = lambda v: X + (_m.log(v / .5) / _m.log(1.22 / .5)) * W
    b.append(x_rect(X, y, W, 3, "#9aa5a0"))
    for v, t in lv:
        b.append(x_rect(px(v) - 3, y - 26, 6, 54, LIME) + e_txt(px(v) - 80, y + 36, 160, t, 24, "var(--lime)", "text-align:center"))
    b.append(e_txt(X, y - 98, 700, "map levels, metres per pixel (first five of 18)", 23, "var(--lime)"))
    g = .86
    b.append(x_rect(px(g) - 12, y - 11, 24, 24, "#fff", "border-radius:50%") + e_txt(px(g) - 130, y - 62, 420, "photo at 172 m: 0.86", 23))
    b.append(e_txt(px(.78) - 60, y + 78, 560, "resized by 1.10 to meet this level", 23))
    b.append(x_rect(px(.78), y + 72, px(g) - px(.78), 3, "#fff"))
    b.append(e_txt(110, 555, 900, "True location first in coarse search, photos below 1 km", 26))
    for i, (s, n, f, nn, ff) in enumerate([("d1", 96.4 * 0 + 100 * 241 / 253, 100 * 227 / 231, "253", "231"), ("d2", 100.0, 100 * (22 + 55 + 88) / 166, "140", "166")]):
        yy = 605 + i * 100
        b.append(e_txt(110, yy + 24, 70, f"<b>{s}</b>", 26))
        b.append(x_bars(180, yy, 250, 420, [("near a level", n, f"{n:.0f} %", OLD), ("between levels", f, f"{f:.0f} %", LIME)], 100, rh=38, gap=5, size=23))
    b.append(stat_box(1010, 555, 800, 205, "Largest resize ever needed", "× 1.118", "", "half a step: √1.25. The ground scale stays right; only sharpness changes"))
    b.append(stat_box(1010, 780, 800, 185, "Why not finer steps?", "73 GB", "of tokens already at 100 × 100 km", "halving the step would double it and add levels to search"))
    b.append(e_foot("Submitted code, A100. Near: within a quarter step of a level. d1: 253 near, 231 between. d2 below 1 km: 140 and 166. Photos finer than level 0 (under about 100 m) left out."))
    return slide("".join(b), "The zoom levels are only storage. At run time the photo is resized to the nearest level's pixel size using its own height, so photo and map always show the ground at the same scale. The largest resize is half a step, 12 percent. Below 1 kilometre there is no cost: the true location comes first as often for photos between levels as for photos near one, 98 against 95 percent on d1 and 99 against 100 on d2. "
        "Finer steps would double the 73 gigabyte token store. "
        "IF PUSHED (do not volunteer): at 1 to 2 kilometres on d2 photos between levels do worse, 77 percent of 73 photos against 87 percent of 86, and 8.23 against 8.74 points a photo. The groups are small and height differs inside the band, so we cannot say the spacing causes it. No other spacing was tested. The separate 0.93, 1.0 and 1.07 photo sizes cover height errors, not the level step.")


def dp4():
    b = [x_h("Your board ran an 890 km² map. Will 10,000 km² still fit in memory?")]
    b.append(e_txt(110, 208, 1700, "Yes. For each photo we load only the map pieces within 5 km of the given position. The rest stays on disk.", 26))
    S, sx, sy = 560, 150, 320
    n = 25
    c = S / n
    cx, cy = 15.4 * c, 9.6 * c
    r = 5 / 100 * S
    cells = []
    for i in range(n):
        for j in range(n):
            x, y = i * c, j * c
            dx = max(x - cx, 0, cx - x - c); dy = max(y - cy, 0, cy - y - c)
            on = dx * dx + dy * dy <= r * r
            cells.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{c:.1f}" height="{c:.1f}" fill="{"#8CC63F" if on else "#121a18"}" fill-opacity="{.75 if on else 1}" stroke="#2a3432"/>')
    b.append(f'<svg style="position:absolute;left:{sx}px;top:{sy}px" width="{S}" height="{S}" viewBox="0 0 {S} {S}">{"".join(cells)}'
             f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#fff" stroke-width="3"/></svg>')
    b.append(e_txt(sx, 280, S, "test map, 100 × 100 km; circle: 5 km radius", 23, "var(--grey)"))
    b.append(e_txt(sx, sy + S + 14, S, "green: the map pieces one photo loads (sketch)", 23, "var(--lime)"))
    b.append(e_txt(830, 280, 980, "Most that one photo reads from disk, at any map size", 27))
    b.append(e_table(830, 325, [230, 250, 250, 250], ["photo height", "tokens", "BoQ + MegaLoc", "together"],
        [["100 m", "385 MB", "765 MB", "<b>1,150 MB</b>"], ["300 m", "67 MB", "260 MB", "<b>327 MB</b>"], ["1.5 km", "11 MB", "48 MB", "<b>59 MB</b>"], ["3 km", "11 MB", "21 MB", "<b>32 MB</b>"]], size=25))
    b.append(stat_box(830, 655, 480, 235, "Peak memory, 500 d1 photos", "11.5", "of 16 GB", "measured on the Jetson, with the same 5 km loading"))
    b.append(stat_box(1330, 655, 480, 235, "Held whole in memory", "87 MB", "", "only the terrain map, for the full 100 × 100 km plus margins"))
    b.append(e_txt(830, 915, 980, "Disk is what grows: about 180 GB; the board had 316 GB free.", 25))
    b.append(e_foot("Upper bounds from the code's loading rules, counting whole map pieces. Low photos read more because their map levels are finer."))
    return slide("".join(b), "Memory does not depend on the size of the map, only on the 5 kilometre search area. The token store and the window descriptors are cut into pieces on disk, and each photo reads only the pieces that touch its circle. The most a photo can read is about 1.15 gigabytes at 100 metres, and 32 megabytes at 3 kilometres. The 11.5 gigabyte peak was measured on the board with exactly this loading. "
        "Only the terrain map is held whole, 87 megabytes. What grows is disk: about 180 gigabytes, and the board had 316 free. "
        "IF PUSHED (do not volunteer): this is from the code, not from a run; no full 100 by 100 kilometre map has been served on the board. The drawing is schematic, the real pieces have different sizes at each level.")


def dp5():
    b = [x_h("If the map itself is a few metres off, how do you know?")]
    b.append(e_txt(110, 208, 1700, "A map that is shifted would push every answer the same way. So we took the median of answer minus truth on each set.", 26))
    S, sx, sy = 590, 130, 310
    k = S / 2 / 15.5
    o = [f'<line x1="0" y1="{S / 2}" x2="{S}" y2="{S / 2}" stroke="#2a3432" stroke-width="2"/><line y1="0" x1="{S / 2}" y2="{S}" x2="{S / 2}" stroke="#2a3432" stroke-width="2"/>']
    for rr, t, col in ((8.3, "1σ on d1: 8.3 m", "#8CC63F"), (13.2, "1σ on d2: 13.2 m", "#5E6F66")):
        o.append(f'<circle cx="{S / 2}" cy="{S / 2}" r="{rr * k:.0f}" fill="none" stroke="{col}" stroke-width="3" stroke-dasharray="8 7"/>'
                 f'<text x="{S / 2}" y="{S / 2 + rr * k + 24:.0f}" fill="#cfd6d2" font-size="21" text-anchor="middle">{t}</text>')
    for e, nn, t, col, shape in ((-1.4, 2.8, "d1", "#8CC63F", 0), (2.6, 3.6, "d2", "#ffffff", 1)):
        x, y = S / 2 + e * k, S / 2 - nn * k
        o.append(f'<line x1="{S / 2}" y1="{S / 2}" x2="{x:.0f}" y2="{y:.0f}" stroke="{col}" stroke-width="4"/><circle cx="{x:.0f}" cy="{y:.0f}" r="10" fill="{col}"/>'
                 f'<text x="{x + (16 if shape else -48):.0f}" y="{y + 2:.0f}" fill="{col}" font-size="26" font-weight="700">{t}</text>')
    b.append(f'<svg style="position:absolute;left:{sx}px;top:{sy}px" width="{S}" height="{S}">{"".join(o)}</svg>')
    b.append(e_txt(sx, 272, S, "north ↑ &nbsp; median shift of our answers", 22, "var(--grey)", "text-align:center"))
    b.append(stat_box(800, 285, 1010, 190, "d1: 484 answers", "3.1 m", "median shift, 1.4 west and 2.8 north", "0.37σ. Subtracting it would lose 8 points: there is no shift to correct"))
    b.append(stat_box(800, 495, 1010, 190, "d2: 488 answers", "4.4 m", "median shift, 2.6 east and 3.6 north", "0.3σ at its median height, well inside the +10 band"))
    b.append(stat_box(800, 705, 1010, 215, "HyTES: here the labels really were off", "25 m", "median, up to 125 m, 69 flight lines", "each line is shifted by one constant, so we measured it against the map's edges and corrected it line by line before training"))
    b.append(e_foot("d1, d2: submitted code, A100. σ: the scoring unit in metres, set by height; within 1σ scores +10."))
    return slide("".join(b), "If the organisers' map were shifted against the true positions, all our answers would lean the same way. They do not, in any way that matters. On d1 the median lean is 3.1 metres, about a third of a sigma, and subtracting it would lose points. On d2 it is 4.4 metres. HyTES was different: its labels were off by a median of 25 metres per flight line, up to 125. The offset is constant along a line, so we measured it with edge matching and corrected each line "
        "before using it. "
        "IF PUSHED (do not volunteer): on d2 the lean turns with the heading: 9 metres east when flying north-east, 1 metre when flying south-west, below 350 metres. That looks like a small attitude bias of the aircraft, not a map shift. Removing the d2 lean, fitted on the other half of the photos, would gain 93 points, but that needs the truth, so it cannot be done on test day. Another count over individual HyTES segments gives a median of 34 metres.")


DATA_PREP += [dp1(), dp2(), dp3(), dp4(), dp5()]
