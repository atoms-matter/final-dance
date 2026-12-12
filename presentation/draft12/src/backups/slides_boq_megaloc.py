"""Backup slides: what BoQ is and what MegaLoc is (13 Dec). Returns HTML sections; insert_backups.py places them."""
import html

BK = 10
LIME, OLD, GREY = "#8CC63F", "#5E6F66", "#9aa5a0"


def slide(body, notes):
    return f'<section class="slide f" data-mod="{BK}" data-notes="{html.escape(notes)}">\n{body}\n</section>'


def p(text, x, y, w, size=26, cls="", d=0.3, extra=""):
    return (f'<p class="{cls}" data-r="up" style="--d:{d}s;position:absolute;left:{x}px;top:{y}px;width:{w}px;'
            f'font-size:{size}px;line-height:1.3;margin:0;{extra}">{text}</p>')


def card(x, y, w, h, d=0.2):
    return f'<div class="card" data-r="up" style="--d:{d}s;left:{x}px;top:{y}px;width:{w}px;height:{h}px;padding:0"></div>'


def svg(x, y, w, h, inner, d):
    return (f'<div data-r="up" style="--d:{d}s;position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px">'
            f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Archivo">{inner}</svg></div>')


def t(x, y, s, size=17, col=GREY, anchor="start", w=400):
    return f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{s}</text>'


def arrow(x1, y, x2):
    return (f'<path d="M{x1},{y} L{x2 - 8},{y}" stroke="{GREY}" stroke-width="3"/>'
            f'<path d="M{x2 - 12},{y - 7} L{x2},{y} L{x2 - 12},{y + 7}" fill="none" stroke="{GREY}" stroke-width="3"/>')


def trunk(x, y, own, own_label):
    """DINOv2's 12 blocks: 1-7 shared (grey), 8-12 the network's own (lime)."""
    s = t(x, y - 16, "DINOv2 ViT-B/14, 12 blocks", 17, "#EEF2EE", w=650)
    for i in range(12):
        s += f'<rect x="{x + i * 20}" y="{y}" width="16" height="110" rx="2" fill="{OLD if i < 7 else LIME}"/>'
    s += t(x, y + 136, "1–7 shared", 16) + t(x + 140, y + 136, own_label, 16, LIME, w=650)
    return s


def grid(x, y, n=8, c=14):
    s = "".join(f'<rect x="{x + (i % n) * c}" y="{y + (i // n) * c}" width="{c - 2}" height="{c - 2}" fill="#33463b"/>' for i in range(n * n))
    return s


def boq_slide(label):
    # ---- left card: what BoQ does to one image
    L = ""
    L += f'<image href="assets/d2_warp.png" x="10" y="252" width="130" height="130" preserveAspectRatio="xMidYMid meet"/>'
    L += t(0, 406, "our photo, made", 16) + t(0, 426, "nadir and north-up", 16)
    L += arrow(160, 320, 200)
    L += trunk(208, 265, 5, "8–12 BoQ only")
    L += arrow(452, 320, 492)
    L += grid(500, 264)
    L += t(500, 401, "23 × 23 patch tokens,", 16) + t(500, 421, "768 numbers each", 16)
    qx, qs = 760, [260 + k * 13 for k in range(9)]
    for k, qy in enumerate(qs):
        for j in (0, 3, 6, 9, 12, 15):
            gx, gy = 500 + (j % 8) * 14 + 6, 264 + ((j * 3 + k) % 8) * 14 + 6
            L += f'<path d="M{qx},{qy} L{gx},{gy}" stroke="{LIME}" stroke-opacity=".22" stroke-width="1.2"/>'
    for qy in qs:
        L += f'<circle cx="{qx}" cy="{qy}" r="5.5" fill="{LIME}"/>'
    L += t(qx + 16, 268, "64 learned queries", 17, "#EEF2EE", w=650) + t(qx + 16, 290, "each one asks", 16) + t(qx + 16, 310, "all the patches,", 16) + t(qx + 16, 330, "two rounds", 16)
    L += arrow(760, 372, 800)
    L += "".join(f'<rect x="{806 + i * 6}" y="356" width="4" height="32" fill="{LIME if i % 3 else OLD}"/>' for i in range(30))
    L += t(806, 414, "one fingerprint:", 16) + t(806, 434, "12,288 numbers", 17, "#EEF2EE", w=650)
    # matching row
    L += f'<path d="M0,560 L1000,560" stroke="#2B3537" stroke-width="2"/>'
    L += t(0, 620, "Same place, same direction", 20, "#EEF2EE", w=700)
    L += t(0, 652, "A photo and a map window of the same ground give fingerprints that point the same way.", 17)
    L += t(0, 678, "The match score is the cosine of the angle between them: near 1 for the right window.", 17)
    ox, oy = 740, 690
    L += f'<path d="M{ox},{oy} L{ox + 140},{oy}" stroke="{LIME}" stroke-width="4"/><path d="M{ox},{oy} L{ox + 132},{oy - 30}" stroke="#EEF2EE" stroke-width="4"/>'
    L += f'<path d="M{ox},{oy} L{ox + 70},{oy + 66}" stroke="{OLD}" stroke-width="4"/>'
    L += t(ox + 146, oy + 6, "photo", 15, LIME) + t(ox + 138, oy - 32, "right window", 15, "#EEF2EE") + t(ox + 76, oy + 76, "wrong window", 15)
    # ---- right card: how the pipeline uses it
    steps = [("Map, once", "every window at 5 sizes (256 to 4,096 m), a quarter-side apart, fingerprinted with the released BoQ and stored as 8-bit numbers"),
             ("Photo, each frame", "our adapter on the photo side only (rank 8); the map side stays released, so the stored map never needs rebuilding"),
             ("Search", "score every window within 5 km, turn the scores into z, add MegaLoc’s; the top 20 places are one vote in WRRF")]
    R = "".join(f'<div data-r="up" style="--d:{1.0 + i * .25:.2f}s;position:absolute;left:1236px;top:{372 + i * 138}px;width:560px;display:flex;gap:18px">'
                f'<b style="color:var(--lime);font-size:40px;line-height:1;width:30px;flex:none">{i + 1}</b>'
                f'<p style="margin:0;font-size:22px;line-height:1.3"><b>{h}</b><br><span class="g">{x}</span></p></div>' for i, (h, x) in enumerate(steps))
    body = (f'<h2 style="font-size:52px;line-height:1.15;max-width:1700px">What is BoQ, and how do we use it?</h2>'
            + p("Bag of Queries: a place-recognition network. It turns a whole image into one fingerprint, so that two images of the same place "
                "give nearly the same fingerprint, whatever the season or viewpoint.", 110, 208, 1700, 25, d=0.15)
            + card(110, 300, 1060, 620) + svg(140, 130, 1010, 780, L, 0.4)
            + p("What BoQ does to one image", 140, 316, 900, 22, extra="font-weight:700;color:var(--lime)", d=0.3)
            + card(1210, 300, 600, 620, 0.6)
            + p("How the pipeline uses it", 1236, 316, 540, 22, extra="font-weight:700;color:var(--lime)", d=0.7)
            + R
            + p('<b class="num" style="font-size:56px;color:var(--lime)">19 GiB</b>', 1236, 790, 540, 24, d=1.8)
            + p("BoQ + MegaLoc windows in the 56 × 52 km Satara map store", 1236, 866, 540, 20, cls="g", d=1.9)
            + f'<p class="foot" data-r="up" style="--d:2s;top:960px;font-size:20px">Ali-bey, Chaib-draa, Giguère, “BoQ: A Place is Worth a Bag of Learnable Queries”, CVPR 2024. '
              f'Sizes: our code (DINOv2-B input 322 × 322 px). Store: Satara manifest.</p>'
            + label)
    notes = ("BoQ, short for Bag of Queries, is a published place-recognition network. It turns a whole image into one fingerprint of 12,288 numbers. "
             "Inside, DINOv2 cuts the image into 23 by 23 patches; then 64 learned queries each look over all the patches, twice, and what they collect "
             "becomes the fingerprint. Two images of the same place give fingerprints pointing the same way, so the match score is just the cosine between them. "
             "We fingerprint every map window once, at five sizes from 256 metres to 4 kilometres, and store them as 8-bit numbers. Each photo is fingerprinted "
             "with our photo-side adapter, scored against every window within 5 kilometres, and the best 20 places, added to MegaLoc's scores, become one vote. "
             "IF PUSHED (do not volunteer): BoQ was published for street-level colour photos, not thermal views from above; that is why the photo side has an "
             "adapter. The map side is the released model unchanged, so the stored map never has to be rebuilt.")
    return slide(body, notes)


def megaloc_slide(label):
    PAL = ["#8CC63F", "#4F7A22", "#C9D88A", "#5E6F66"]
    L = ""
    L += f'<image href="assets/d2_warp.png" x="10" y="252" width="130" height="130" preserveAspectRatio="xMidYMid meet"/>'
    L += t(0, 406, "our photo, made", 16) + t(0, 426, "nadir and north-up", 16)
    L += arrow(160, 320, 200)
    L += trunk(208, 265, 5, "8–12 MegaLoc")
    L += arrow(452, 320, 492)
    # patches coloured by the group each one is sorted into
    import random
    rnd = random.Random(7)
    cl = [rnd.choice([0, 0, 1, 1, 2, 3, 3, 3]) for _ in range(64)]
    L += "".join(f'<rect x="{500 + (i % 8) * 14}" y="{264 + (i // 8) * 14}" width="12" height="12" fill="{PAL[cl[i]]}"/>' for i in range(64))
    L += t(500, 401, "23 × 23 patch tokens,", 16) + t(500, 421, "each sorted into groups", 16)
    L += arrow(620, 320, 660)
    for g in range(4):
        y = 262 + g * 26
        L += f'<rect x="668" y="{y}" width="{18 + 22 * cl.count(g) // 4}" height="18" fill="{PAL[g]}"/>'
    L += t(668, 378, "⋮", 18) + f'<rect x="668" y="388" width="34" height="18" fill="none" stroke="{GREY}" stroke-dasharray="4 3"/>'
    L += t(710, 400, "“fits nowhere”", 15) + t(710, 418, "bin, dropped", 15)
    L += t(668, 250, "64 groups, each one adds up its patches", 16, "#EEF2EE", w=650)
    L += arrow(836, 320, 868)
    L += "".join(f'<rect x="{874 + i * 6}" y="304" width="4" height="32" fill="{LIME if i % 3 else OLD}"/>' for i in range(21))
    L += t(874, 362, "+ the whole-image", 15) + t(874, 380, "token:", 15) + t(874, 404, "8,448 numbers", 17, "#EEF2EE", w=650)
    # how it differs from BoQ
    L += '<path d="M0,480 L1000,480" stroke="#2B3537" stroke-width="2"/>'
    L += t(0, 530, "Not the same summary as BoQ", 20, "#EEF2EE", w=700)
    rows = [("", "BoQ", "MegaLoc"),
            ("How it sums up patches", "64 learned questions ask every patch", "64 groups of patches, each added up"),
            ("Fingerprint", "12,288 numbers", "8,448 numbers"),
            ("Blocks run once for both", "1–7 of DINOv2", "1–7 of DINOv2")]
    for r, (a, b, c) in enumerate(rows):
        y = 578 + r * 42
        col = "#EEF2EE" if r == 0 else GREY
        L += t(0, y, a, 19, GREY) + t(260, y, b, 19, LIME if r == 0 else "#EEF2EE", w=700 if r == 0 else 400) + t(640, y, c, 19, LIME if r == 0 else "#EEF2EE", w=700 if r == 0 else 400)
    steps = [("Map, once", "the same windows as BoQ, in the same pass: 5 sizes, 256 to 4,096 m, fingerprinted with the released MegaLoc, stored as 8-bit numbers"),
             ("Photo, each frame", "our adapter on the photo side only (rank 8); blocks 1–7 are already computed for BoQ, so MegaLoc adds only its own blocks"),
             ("Search", "score every window within 5 km, turn the scores into z, add them to BoQ’s; the sum gives the one BoQ + MegaLoc vote")]
    R = "".join(f'<div data-r="up" style="--d:{1.0 + i * .25:.2f}s;position:absolute;left:1236px;top:{372 + i * 150}px;width:560px;display:flex;gap:18px">'
                f'<b style="color:var(--lime);font-size:40px;line-height:1;width:30px;flex:none">{i + 1}</b>'
                f'<p style="margin:0;font-size:22px;line-height:1.3"><b>{h}</b><br><span class="g">{x}</span></p></div>' for i, (h, x) in enumerate(steps))
    body = (f'<h2 style="font-size:52px;line-height:1.15;max-width:1700px">What is MegaLoc, and how is it different from BoQ?</h2>'
            + p("A second place-recognition network, trained on several place datasets at once. Like BoQ it turns a whole image into one fingerprint, "
                "but it builds that fingerprint a different way.", 110, 208, 1700, 25, d=0.15)
            + card(110, 300, 1060, 620) + svg(140, 130, 1010, 780, L, 0.4)
            + p("What MegaLoc does to one image", 140, 316, 900, 22, extra="font-weight:700;color:var(--lime)", d=0.3)
            + card(1210, 300, 600, 620, 0.6)
            + p("How the pipeline uses it", 1236, 316, 540, 22, extra="font-weight:700;color:var(--lime)", d=0.7)
            + R
            + p("Why we keep both: slide 38", 1236, 846, 540, 22, cls="g", d=1.8)
            + f'<p class="foot" data-r="up" style="--d:2s;top:960px;font-size:20px">Berton, Masone, “MegaLoc: One Retrieval to Place Them All”, 2025. '
              f'Sizes: our code (DINOv2-B input 322 × 322 px).</p>'
            + label)
    notes = ("MegaLoc is a second published place-recognition network, trained on several place datasets at once. Like BoQ it gives one fingerprint per image, "
             "8,448 numbers, but it builds it differently: each of the 23 by 23 patches is sorted, softly, into 64 groups, with a bin for patches that fit no group; "
             "each group's patches are added up, the whole-image token is added, and that becomes the fingerprint. BoQ instead asks 64 learned questions of every patch. "
             "Both run on the same DINOv2 blocks 1 to 7, which we compute once, so MegaLoc only adds its own last blocks. The map windows are the same as BoQ's and are "
             "fingerprinted in the same pass; each photo's MegaLoc scores are turned into z and added to BoQ's, and that sum is the one BoQ plus MegaLoc vote. "
             "Why we keep both is slide 38. "
             "IF PUSHED (do not volunteer): like BoQ, MegaLoc was published for ground-level colour photos, so only its photo side has our adapter; the map side is the released model.")
    return slide(body, notes)


def cfog_slide(label):
    import math
    W = "#EEF2EE"
    L = ""
    # 1. edges, not brightness: two opposite edges light the same direction
    L += t(0, 196, "1  Edges, not brightness", 19, W, w=700)
    L += f'<rect x="0" y="216" width="36" height="72" fill="#1c2421"/><rect x="36" y="216" width="36" height="72" fill="#C9D88A"/>'
    L += f'<rect x="96" y="216" width="36" height="72" fill="#C9D88A"/><rect x="132" y="216" width="36" height="72" fill="#1c2421"/>'
    L += t(0, 308, "dark → bright", 15) + t(96, 308, "bright → dark", 15)
    L += arrow(178, 252, 214)
    cx, cy = 262, 266
    for c in range(9):
        a = math.pi * c / 9
        on = c == 0
        x2, y2 = cx + 40 * math.cos(a), cy - 40 * math.sin(a)
        L += f'<path d="M{cx},{cy} L{x2:.1f},{y2:.1f}" stroke="{LIME if on else OLD}" stroke-width="{5 if on else 2.5}"/>'
    L += t(222, 308, "same direction lit", 15, LIME)
    L += t(0, 336, "The sign is dropped, so a heat flip", 16) + t(0, 356, "changes nothing.", 16)
    # 2. nine directions per pixel
    x0 = 370
    L += t(x0, 196, "2  9 directions at every pixel", 19, W, w=700)
    cx, cy = x0 + 70, 282
    strengths = [.9, .7, .35, .15, .1, .15, .3, .55, .8]
    for c in range(9):
        a = math.pi * c / 9
        r = 14 + 52 * strengths[c]
        L += f'<path d="M{cx},{cy} L{cx + r * math.cos(a):.1f},{cy - r * math.sin(a):.1f}" stroke="{LIME}" stroke-width="3" stroke-opacity="{.35 + .65 * strengths[c]:.2f}"/>'
    L += t(x0, 336, "edge strength at 0°, 20° … 160°,", 16) + t(x0, 356, "scaled to length 1 at each pixel", 16)
    # 3. slide over the map
    x1 = 690
    L += t(x1, 196, "3  Slide the photo over the map", 19, W, w=700)
    L += "".join(f'<path d="M{x1 + i * 18},214 L{x1 + i * 18},304" stroke="#2B3537"/>' for i in range(9))
    L += "".join(f'<path d="M{x1},{214 + i * 18} L{x1 + 144},{214 + i * 18}" stroke="#2B3537"/>' for i in range(6))
    L += f'<rect x="{x1 + 40}" y="232" width="50" height="40" fill="none" stroke="{LIME}" stroke-width="3"/>'
    L += arrow(x1 + 150, 258, x1 + 182)
    pk = "".join(f'<rect x="{x1 + 188 + i * 9}" y="{300 - h}" width="7" height="{h}" fill="{LIME if h > 60 else OLD}"/>'
                 for i, h in enumerate([8, 12, 10, 18, 14, 22, 30, 84, 26, 16, 12, 9]))
    L += pk
    L += t(x1, 336, "every placement in the 5 km circle,", 16) + t(x1, 356, "all at once (FFT); the peak wins", 16)
    # three checks
    L += '<path d="M0,410 L1000,410" stroke="#2B3537" stroke-width="2"/>'
    L += t(0, 456, "Three checks from the same idea", 20, W, w=700)
    rows = [("", "Scale", "Directions"),
            ("CFOG fine", "the photo’s own (2 to 32 m per pixel)", "9 broad, length 1 per pixel"),
            ("CFOG coarse", "twice as coarse", "9 broad, length 1 per pixel"),
            ("Structural", "the photo’s own", "8 narrow; strong edges count more")]
    for r, (a, b, c) in enumerate(rows):
        y = 500 + r * 42
        hd = r == 0
        L += t(0, y, a, 19, W if not hd else GREY, w=650 if not hd else 400) + t(230, y, b, 19, LIME if hd else W, w=700 if hd else 400) + t(640, y, c, 19, LIME if hd else W, w=700 if hd else 400)
    L = f'<g transform="translate(0,80) scale(1.0)">{L}</g>'
    steps = [("Map, once", "plain copies of the map at 2 to 64 m per pixel; edges are computed on the fly, around the search centre"),
             ("Photo, each frame", "made nadir and north-up at the check’s scale; no trained part anywhere, so nothing is fitted to our data"),
             ("Search", "each check gives its top 20 places and a z; they are three of the five votes in WRRF, weight 1 each")]
    R = "".join(f'<div data-r="up" style="--d:{1.0 + i * .25:.2f}s;position:absolute;left:1236px;top:{372 + i * 150}px;width:560px;display:flex;gap:18px">'
                f'<b style="color:var(--lime);font-size:40px;line-height:1;width:30px;flex:none">{i + 1}</b>'
                f'<p style="margin:0;font-size:22px;line-height:1.3"><b>{h}</b><br><span class="g">{x}</span></p></div>' for i, (h, x) in enumerate(steps))
    body = ('<h2 style="font-size:52px;line-height:1.15;max-width:1700px">What is CFOG, and how do we use it?</h2>'
            + p("CFOG: a hand-built edge descriptor, published for matching images from different sensors. It compares where edges are and which way "
                "they run, never how bright things are.", 110, 208, 1700, 25, d=0.15)
            + card(110, 300, 1060, 620) + svg(140, 130, 1010, 780, L, 0.4)
            + p("What CFOG does", 140, 316, 900, 22, extra="font-weight:700;color:var(--lime)", d=0.3)
            + card(1210, 300, 600, 620, 0.6)
            + p("How the pipeline uses it", 1236, 316, 540, 22, extra="font-weight:700;color:var(--lime)", d=0.7)
            + R
            + p("Why CFOG, and what it adds: slide 37", 1236, 846, 540, 22, cls="g", d=1.8)
            + '<p class="foot" data-r="up" style="--d:2s;top:960px;font-size:20px">Ye et al., “Fast and robust matching for multimodal remote sensing image registration”, '
              'IEEE TGRS 2019. Structural: our variant of the same idea.</p>'
            + label)
    notes = ("CFOG, channel features of oriented gradients, is a published, hand-built descriptor for matching images from different sensors. "
             "At every pixel it measures how strongly the brightness changes along nine directions, 0 to 160 degrees, and drops the sign, so an edge from dark to "
             "bright and one from bright to dark look the same. That is why a heat flip, where a road is hot by day and cold by night, changes nothing. "
             "The nine values are blurred a little and scaled to length one at each pixel. We do the same on the map around the search centre, then slide the photo "
             "over it with an FFT, so every placement within 5 kilometres is scored at once; the peak is the best place. We run three checks from this idea: "
             "CFOG at the photo's own scale, CFOG at twice that, and a structural variant with eight narrower directions that lets strong edges count more. "
             "Each gives its top 20 places and a z, and each is one vote with weight 1. There is no trained part, so nothing in it can be fitted to our data. "
             "Why we use it and what it adds is on slide 37.")
    return slide(body, notes)
