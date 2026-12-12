# Hand-built coarse slides: licences (CB20) and why these three searches (CB21). Exec'd inside build10.py.

def d_badge(text, col=LIME):
    return (f'<span style="display:inline-block;padding:3px 12px;border:2px solid {col};color:{col};font-size:21px;'
            f'font-weight:700;border-radius:4px;white-space:nowrap">{text}</span>')


def d_lic_card(x, y, w, h, title, rows):
    body = "".join(f'<div style="display:flex;justify-content:space-between;align-items:center;margin:0 0 14px">'
                   f'<span style="font-size:24px">{n}<br><span class="g" style="font-size:18px">{use}</span></span>{d_badge(l)}</div>'
                   for n, use, l in rows)
    return box(x, y, w, h, f'<h3 style="font-size:28px;margin:0 0 18px">{title}</h3>{body}', d=0)


def d_cb20_slide():
    b = ['<h2 style="font-size:52px;line-height:1.15;max-width:1700px">Are we allowed to use these models and data?</h2>']
    b.append('<p style="position:absolute;left:110px;top:222px;width:1700px;margin:0;font-size:28px">'
             'Every model and library is under <b class="lime">Apache-2.0, MIT or BSD</b>: free for commercial and competition use; '
             'we keep each licence notice.</p>')
    b.append(d_lic_card(110, 300, 540, 470, "Coarse searches", [
        ("DINOv2 ViT-B/14", "token search; trunk of BoQ + MegaLoc", "Apache-2.0"),
        ("BoQ", "whole-view search", "MIT"),
        ("MegaLoc", "whole-view search", "MIT"),
        ("CFOG (edge search)", "our own code, from Ye et al. 2019", "own code")]))
    b.append(d_lic_card(690, 300, 540, 470, "Fine matching", [
        ("MINIMA", "thermal-to-map matcher", "Apache-2.0"),
        ("LoFTR", "the matcher MINIMA builds on", "Apache-2.0"),
        ("Our adapters and fine-tuned weights", "trained by us", "ours")]))
    b.append(d_lic_card(1270, 300, 540, 470, "Libraries", [
        ("PyTorch", "", "BSD-3"),
        ("kornia, OpenCV", "", "Apache-2.0"),
        ("pyproj, zarr, pygeomag", "", "MIT"),
        ("tifffile, rasterio", "", "BSD")]))
    b.append('<p style="position:absolute;left:110px;top:810px;margin:0;font-size:28px">Data</p>')
    data = [("HyTES", "NASA Earthdata, open; we cite its DOI"), ("NAIP, USGS 3DEP", "US public domain"),
            ("Thermal-UAV", "Apache-2.0"), ("GLO-30 terrain", "free, with attribution"), ("d1, d2 and the final map", "competition use only")]
    for i, (n, l) in enumerate(data):
        b.append(f'<div style="position:absolute;left:{110 + i * 345}px;top:860px;width:325px">'
                 f'<p style="margin:0;font-size:24px"><b>{n}</b></p><p class="g" style="margin:4px 0 0;font-size:21px">{l}</p></div>')
    b.append('<p style="position:absolute;left:110px;top:1006px;width:1700px;margin:0;font-size:18px;color:var(--grey)">'
             'Model and library licences checked against each project\'s LICENSE file on GitHub, 12 Dec 2026; '
             'submitted engine, commit 9cd7c2d.</p>')
    notes = ("Every model and library the submitted engine uses is under a permissive licence: DINOv2 Apache 2.0, BoQ MIT, "
             "MegaLoc MIT, MINIMA and LoFTR Apache 2.0, PyTorch BSD, kornia and OpenCV Apache 2.0, pyproj, zarr and pygeomag "
             "MIT, tifffile and rasterio BSD. All allow commercial and competition use; Apache and MIT ask us to keep the "
             "licence and copyright notice, which we do. Edge search, CFOG, is our own implementation of a published method, "
             "so no code licence applies. HyTES is open NASA data, NAIP and 3DEP are US public domain, GLO-30 is free with "
             "attribution, Thermal-UAV is Apache 2.0, and the organisers' data is used for the competition only. "
             "IF PUSHED (do not volunteer): MINIMA's code is Apache 2.0 but its weights are on Google Drive and we have not "
             "confirmed separate terms for them. MegaLoc's released weights may have been trained partly on MSLS, which is "
             "non-commercial share-alike; check before any commercial use. Thermal-UAV's page also says academic "
             "research. The Boson night set on slide @@Why DINOv2-B inside token search, and@@ is non-commercial research only.")
    return slide("".join(b), notes)


def d_cb21_slide():
    b = ['<h2 style="font-size:52px;line-height:1.15;max-width:1700px">Why these three searches, and not other models?</h2>']
    why = [("Token search: DINOv2 ViT-B, block 9",
            "Its middle layers describe what is in a patch, not its brightness, so thermal photos match the pan map "
            "(the method of AnyLoc)."),
           ("Edge search: CFOG",
            "Uses edge direction without its sign, so a heat flip between dark and bright needs no extra search."),
           ("BoQ + MegaLoc",
            "Place-recognition networks built on the same DINOv2 trunk: a second, whole-view opinion at little extra cost.")]
    for i, (t, d) in enumerate(why):
        b.append(box(110 + i * 580, 222, 540, 230,
                     f'<h3 style="font-size:27px;margin:0 0 12px">{t}</h3>'
                     f'<p style="margin:0;font-size:22px;line-height:1.35;color:var(--lime)">{d}</p>', d=0))
    b.append('<p style="position:absolute;left:110px;top:490px;margin:0;font-size:28px">'
             'Other networks inside token search: true location first (d1)</p>')
    rows = [("DINOv2-B (ours)", 0.94, LIME), ("BoQ / MegaLoc / SALAD trunks", 0.95, DARK), ("MobileNet v3", 0.93, OLD),
            ("LoFTR / XoFTR features", 0.88, OLD), ("DINOv2-S", 0.86, OLD), ("ResNet-50", 0.68, OLD)]
    txt = {"BoQ / MegaLoc / SALAD trunks": "94–96 %", "LoFTR / XoFTR features": "86–90 %"}
    for i, (n, v, col) in enumerate(rows):
        ry = 550 + i * 66
        b.append(f'<p style="position:absolute;left:110px;top:{ry + 8}px;width:370px;margin:0;font-size:23px;text-align:right">{n}</p>'
                 f'<div style="position:absolute;left:500px;top:{ry}px;width:{v * 480:.0f}px;height:48px;background:{col}"></div>'
                 f'<p style="position:absolute;left:{512 + v * 480:.0f}px;top:{ry + 6}px;margin:0;font-size:26px;font-weight:700">'
                 f'{txt.get(n, f"{v * 100:.0f} %")}</p>')
    b.append(stat_box(1250, 490, 560, 230, "SALAD in place of MegaLoc", "−117", "points",
                      "d1; worse, so MegaLoc stays"))
    b.append(box(1250, 750, 560, 200,
                 '<h3 style="font-size:26px;margin:0 0 10px">Why keep DINOv2-B</h3>'
                 '<p style="margin:0;font-size:22px;line-height:1.35">Place-tuned trunks only tie with it; smaller and '
                 'grey-image networks score lower. One DINOv2-B trunk serves token search and BoQ + MegaLoc.</p>', d=0))
    b.append('<p style="position:absolute;left:110px;top:1006px;width:1700px;margin:0;font-size:18px;color:var(--grey)">'
             'Networks: 300 d1 photos, coarse only, frozen networks, 4 Nov test. SALAD: d1, 500 photos, 24 Nov pipeline.</p>')
    notes = ("Each search was picked for a reason. Token search reads DINOv2 ViT-B at block 9: following AnyLoc, middle layers "
             "describe what is in a patch rather than its brightness, so a thermal photo matches a pan map; early layers "
             "follow brightness and late layers lose the layout. Edge search, CFOG, uses edge direction without its sign, so "
             "a heat flip between dark and bright needs no extra search. BoQ and MegaLoc are place-recognition networks on "
             "the same DINOv2 trunk, so they add a whole-view opinion cheaply. We tested other networks inside token search "
             "on 300 d1 photos: DINOv2-B found the true location first on 94 percent; BoQ, MegaLoc and SALAD trunks tie at "
             "94 to 96; MobileNet v3 93; LoFTR and XoFTR coarse features 86 to 90; DINOv2-S 86; ResNet-50 68. Trained SALAD in "
             "place of MegaLoc cost 117 points on d1, so MegaLoc stayed. "
             "IF PUSHED (do not volunteer): the network test was an early frozen setup with a simulated pan map and exact "
             "metadata, 4 Nov; its d1 column was labelled 'dev' then. The SALAD loss was in one of three metadata settings "
             "(heights from terrain), neutral in the other two. Never measured: NetVLAD, CosPlace, EigenPlaces, MixVPR, "
             "SigLIP, RADIO, ViT-L or G in token search. DINOv3 was set aside for its licence.")
    return slide("".join(b), notes)


def d_pair(x, y, w, title, a, b, unit, cap, sub, top=None):
    """Two bars: shipped (lime) vs tried (grey)."""
    top = top or max(a[1], b[1]) * 1.15
    out = [box(x, y, w, 560, f'<h3 style="font-size:26px;margin:0 0 6px">{title}</h3>'
               f'<p class="g" style="margin:0;font-size:20px">{sub}</p>', d=0)]
    base, hmax = y + 450, 300
    for i, ((lab, v, col)) in enumerate([(a[0], a[1], a[2]), (b[0], b[1], b[2])]):
        bx = x + 60 + i * (w - 120) / 2
        bw = (w - 120) / 2 - 40
        bh = v / top * hmax
        out.append(f'<div style="position:absolute;left:{bx:.0f}px;top:{base - bh:.0f}px;width:{bw:.0f}px;height:{bh:.0f}px;background:{col}"></div>'
                   f'<p style="position:absolute;left:{bx - 10:.0f}px;top:{base - bh - 44:.0f}px;width:{bw + 20:.0f}px;margin:0;'
                   f'font-size:32px;font-weight:700;text-align:center">{v:g}{unit}</p>'
                   f'<p style="position:absolute;left:{bx - 20:.0f}px;top:{base + 10}px;width:{bw + 40:.0f}px;margin:0;font-size:21px;'
                   f'text-align:center;line-height:1.2">{lab}</p>')
    out.append(f'<p style="position:absolute;left:{x + 24}px;top:{y + 572}px;width:{w - 30}px;margin:0;font-size:22px;'
               f'line-height:1.3;color:var(--lime)">{cap}</p>')
    return "".join(out)


def d_cb4b_slide():
    b = ['<h2 style="font-size:52px;line-height:1.15;max-width:1700px">Why 3 headings × 3 sizes × 2 heat versions, and not another grid?</h2>']
    b.append(d_pair(110, 250, 540, "Sizes: ±7 % or ±15 %?", ("±7 % (shipped)", 78.2, LIME), ("±15 %", 75.5, OLD), " %",
                    "Wider gaps between sizes miss the true size: fewer right, twice the confident wrong (3.2 → 7.1 %).",
                    "token search's first place right · HyTES", top=100))
    b.append(d_pair(690, 250, 540, "Headings: ±10° or 0° only?", ("±10° (shipped)", 80, LIME), ("0° only", 70, OLD), "",
                    "With a 10° compass error, one heading loses the place; the ±10° grid keeps it.",
                    "points under a 10° heading error · d1 pilot", top=100))
    b.append(d_pair(1270, 250, 540, "Heat: also try it inverted?", ("d1", 21.0, LIME), ("d2", 33.8, DARK), " %",
                    "Warm ground can be dark on the map: the inverted version wins on a fifth to a third of photos.",
                    "photos where the inverted version won · submitted code", top=100))
    b.append('<p style="position:absolute;left:110px;top:960px;width:1700px;margin:0;font-size:24px">'
             'Five sizes instead of three would mean 30 versions per photo instead of 18, for more time per photo.</p>')
    b.append('<p style="position:absolute;left:110px;top:1006px;width:1700px;margin:0;font-size:18px;color:var(--grey)">'
             'Sizes: HyTES, correct height, earlier pipeline (2 Dec audit). Headings: d1 pilot, earlier pipeline. '
             'Heat: d1, d2, 500 photos each, submitted code.</p>')
    notes = ("The 18 versions are three headings, three sizes and the heat as seen or inverted, and each part earned its place "
             "against an alternative. Sizes: going from plus or minus 7 to plus or minus 15 percent lowered token search's "
             "right first place on HyTES from 78.2 to 75.5 percent and raised confident wrong first places from 3.2 to 7.1 "
             "percent, because the gaps between sizes get too wide. Headings: with a 10 degree heading error, searching only "
             "the logged heading fell from 80 to 70 points on a d1 pilot, while the plus or minus 10 grid kept 80. Heat: the "
             "inverted version wins on 21 percent of d1 and 34 percent of d2 photos on the submitted code. Five sizes would "
             "mean 30 versions instead of 18. "
             "IF PUSHED (do not volunteer): the size and heading tests ran on earlier pipelines, not the submitted code; the "
             "heading test was a small pilot. With no heading error, heading 0 only was slightly better at first place on a "
             "117-photo check (93 against 86 within 128 m), mostly on two low sets; the grid is there for robustness. Heading "
             "errors beyond 10 degrees are outside the grid.")
    return slide("".join(b), notes)


# CB4b removed 12 Dec: repeated main slide @@It tries 18 versions of the photo@@; its tried-and-worse results are on CB13, inverted-heat shares on CB4


EXTRA["CB20"] = d_cb20_slide()
EXTRA["CB21"] = d_cb21_slide()
