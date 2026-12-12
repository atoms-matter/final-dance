"""Backup slides, draft 10 (12 Dec): ablations, tuning and what we tried, by pipeline stage.

Every number here is copied from a source; the source and the build it ran on are named in each slide's bottom line and in
../NUMBERS.md ("Backups, 12 Dec"). Sources:
  BENCH  final-dance main CLEAN_MAIN_BENCHMARK.md (submitted engine 9cd7c2d, PARAM A100, 26 sets, 5,364 photos)
  ABL    atoms-matter/ablations (one switch at a time on 9cd7c2d): exp_pca_dims, exp_desc_off, exp_w_vs_no_w, exp_bank_no256,
         exp_desc_pca_bank, exp_looks, ref_orin_nx_d1
  RH     docs/RESULTS_HISTORY.md §3b (score per step, PARAM)
  FME    docs/FINE_MATCHER_EXPERIMENTS.md (13-16 Nov, earlier builds, same thermal-tuned weights)
  LFT    docs/LOFTR_FINETUNING.md (every fine-tuning round), DA2, PER_CROP_NORMALIZATION, POSE_LAYER, RESCUE_ABLATION
  PACKS  Ideaforgedox COARSE-ALL (CB2, CB4, CB7, CB13), FINE-ALL (B1, B3, B4), ABSTENTION-ALL (B3b, B15, B18),
         EDGE-PACK (B4), DATA-PREP-ALL (Part B)
Nothing here was re-run for the deck. "Earlier build" marks a test on an older pipeline.
"""
import html as _h

LIME, GREY, DARK, RED = "#8CC63F", "#5E6F66", "#3A4547", "#E5735A"


def _e(s): return s  # strings below are written as HTML already


def src(text, build="final"):
    t = {"final": '<span class="bk-tag on">submitted build</span>', "older": '<span class="bk-tag">earlier build</span>',
         "mixed": '<span class="bk-tag">several builds</span>', "none": ""}[build]
    return f'<p class="bk-src" data-r="fade" style="--d:1.6s">{t}{text}</p>'


def cap(text, y, d=1.4):
    return f'<p class="bk-cap" data-r="up" style="top:{y}px;--d:{d}s">{text}</p>'


def hbars(rows, x, y, w, lo, hi, lw=430, rh=62, fmt=None, axis=None, d0=.4, vw=230):
    """Horizontal bars from zero. rows: dict(l, v, ci=(a, b), c=colour, s=small label, t=value text, gap=header)."""
    fmt = fmt or (lambda v: f"{v:+,}".replace("+0", "0") if isinstance(v, int) else f"{v:+.3f}")
    x0, x1 = lw + 24, w - vw
    P = lambda v: x0 + (min(max(v, lo), hi) - lo) / (hi - lo) * (x1 - x0)
    z = P(0) if lo < 0 < hi else P(lo)
    out, top, k = [], 0, 0
    for r in rows:
        if r.get("gap"):
            out.append(f'<p class="gh" data-r="fade" style="top:{top + 18}px;--d:{d0 + .1 * k:.2f}s">{r["gap"]}</p>'); top += 52; continue
        d = d0 + .14 * k; k += 1
        v, c = r["v"], r.get("c", LIME)
        sub = f'<small>{r["s"]}</small>' if r.get("s") else ""
        out.append(f'<p class="lb" data-r="up" style="top:{top + 6}px;width:{lw}px;--d:{d:.2f}s">{r["l"]}{sub}</p>')
        if v is not None:
            a, b = sorted((z, P(v)))
            neg = " neg" if P(v) < z else ""
            out.append(f'<div class="br{neg}" data-r="grow" style="left:{a:.0f}px;width:{max(b - a, 3):.0f}px;top:{top + 10}px;background:{c};--d:{d + .15:.2f}s"></div>')
            if r.get("ci"):
                ca, cb = P(r["ci"][0]), P(r["ci"][1])
                out.append(f'<div class="wk" data-r="fade" style="left:{ca:.0f}px;width:{max(cb - ca, 2):.0f}px;top:{top + 24}px;--d:{d + .7:.2f}s"></div>')
        t = r.get("t", fmt(v) if v is not None else "not run")
        out.append(f'<p class="vl" data-r="fade" style="left:{x1 + 26}px;top:{top + 4}px;color:{c if v is not None else GREY};--d:{d + .5:.2f}s">{t}</p>')
        top += rh
    zl = f'<div class="zl" data-r="fade" style="left:{z - 1:.0f}px;top:-6px;height:{top}px;--d:{d0}s"></div>'
    ax = ""
    if axis:
        ax = f'<p class="ax" style="left:{x0}px;top:{top + 8}px">{axis[0]}</p><p class="ax" style="left:{x1}px;top:{top + 8}px;transform:translateX(-100%)">{axis[1]}</p>'
    return f'<div class="bk" style="left:{x}px;top:{y}px;width:{w}px;height:{top}px">{zl}{"".join(out)}{ax}</div>'


def table(cols, rows, x, y, widths, fs=23, d0=.5, on=()):
    g = " ".join(f"{w}px" if isinstance(w, int) else w for w in widths)
    hd = f'<div class="hd" style="grid-template-columns:{g}">' + "".join(f"<span>{c}</span>" for c in cols) + "</div>"
    body = ""
    for i, r in enumerate(rows):
        cls = "rw on" if i in on else "rw"
        cells = "".join(f'<span class="{"n" if j and any(ch.isdigit() for ch in str(c)[:12]) else ""}">{c}</span>' for j, c in enumerate(r))
        body += f'<div class="{cls}" data-r="up" style="grid-template-columns:{g};--d:{d0 + .12 * i:.2f}s">{cells}</div>'
    w = sum(v for v in widths if isinstance(v, int)) + 26 * (len(widths) - 1)
    return f'<div class="bk-tb" style="left:{x}px;top:{y}px;width:{w}px;font-size:{fs}px">{hd}{body}</div>'


def card(x, y, w, h, kick, title, big, lines, verdict, on=False, d=.5, bigg=False):
    ps = "".join(f"<p>{l}</p>" for l in lines)
    return (f'<div class="bk-card{" on" if on else ""}" data-r="flip" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;--d:{d}s">'
            f'<p class="k">{kick}</p><h3>{title}</h3><p class="big{" g" if bigg else ""}">{big}</p>{ps}<p class="vd">{verdict}</p></div>')


def tile(x, y, w, big, text, d=.6):
    return f'<div class="bk-tile" data-r="up" style="left:{x}px;top:{y}px;width:{w}px;--d:{d}s"><p class="big">{big}</p><p>{text}</p></div>'


def lines(series, xs, x, y, w, h, ylo, yhi, yt, xl=None, d0=.4, fmt="{:.3f}", lab_dy=None):
    """series: (name, colour, values or None). xs: labels under each point; xl: second label line."""
    n = len(xs)
    X = lambda i: 60 + i * (w - 120) / (n - 1)
    Y = lambda v: h - (v - ylo) / (yhi - ylo) * h
    s = f'<svg class="bk-svg" style="left:{x}px;top:{y}px" width="{w}" height="{h + 110}" viewBox="0 0 {w} {h + 110}">'
    for t in yt:
        s += f'<line x1="0" x2="{w}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#1B2426" stroke-width="2"/><text x="-14" y="{Y(t) + 6:.1f}" fill="#5E6F66" font-size="18" text-anchor="end">{fmt.format(t)}</text>'
    for j, (nm, col, vals) in enumerate(series):
        pts = [(X(i), Y(v)) for i, v in enumerate(vals) if v is not None]
        L = sum(((pts[i + 1][0] - pts[i][0]) ** 2 + (pts[i + 1][1] - pts[i][1]) ** 2) ** .5 for i in range(len(pts) - 1)) + 10
        s += f'<polyline data-r="draw" style="--len:{L:.0f};--d:{d0 + .3 * j:.1f}s" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="none" stroke="{col}" stroke-width="4"/>'
        for i, v in enumerate(vals):
            if v is None: continue
            dy = (lab_dy[j] if lab_dy else (-18 if j == 0 else 34))
            s += f'<circle data-r="pop" style="--d:{d0 + .3 * j + .18 * i:.2f}s" cx="{X(i):.1f}" cy="{Y(v):.1f}" r="8" fill="{col}"/>'
            s += f'<text data-r="fade" style="--d:{d0 + .3 * j + .18 * i + .2:.2f}s" x="{X(i):.1f}" y="{Y(v) + dy:.1f}" fill="{col}" font-size="22" font-weight="700" text-anchor="middle">{fmt.format(v)}</text>'
    for i, t in enumerate(xs):
        s += f'<text x="{X(i):.1f}" y="{h + 40}" fill="#E8EEEB" font-size="20" text-anchor="middle">{t}</text>'
        if xl:
            for k, part in enumerate(xl[i].split("|")):
                s += f'<text x="{X(i):.1f}" y="{h + 66 + 22 * k}" fill="#8C9A98" font-size="17" text-anchor="middle">{part}</text>'
    for j, (nm, col, _) in enumerate(series):
        s += f'<rect x="{w - 250}" y="{-58 + 0 * j}" width="0" height="0"/><circle cx="{w - 230 + 130 * j}" cy="-40" r="8" fill="{col}"/><text x="{w - 214 + 130 * j}" y="-33" fill="{col}" font-size="20">{nm}</text>'
    return s + "</svg>"


def build(slide, BK):
    S = []
    def add(kick, title, body, notes, **d):
        S.append(slide(f"<h2>{title}</h2>" + body, notes, BK, kick=kick, **d))

    # ================================================================ OVERVIEW
    add("How we got here", "How the score grew, <em>step by step</em>",
        lines([("dev1", LIME, [.863, .926, .918, .929, .939, .948, .961]), ("dev2", "#C9D2CE", [None, .781, .836, .846, .880, .891, .904])],
              ["midterm", "17 Nov", "19 Nov", "21 Nov", "23 Nov", "27 Nov", "5 Dec"], 230, 330, 1560, 430, .75, 1.0, [.75, .80, .85, .90, .95, 1.0],
              xl=["submitted|in November", "every mutual|match, new bars", "DEM height,|refined tilt", "terrain only where|relief ≥ 20 m",
                  "3D tilt where|terrain fits", "Low-altitude|adapter", "sharper map <150 m,|High-alt backbone-FT"], fmt="{:.2f}")
        + cap("Each point is the whole pipeline on the same 500 photos per set. Choices were made on our own held-out sets; dev2 was also evidence for the last step.", 905)
        + src("PARAM A100 runs of each step (docs RESULTS_HISTORY §3b; final point = benchmark of the submitted build)", "mixed"),
        "How we got from the midterm to the final build, one step at a time, on the organisers' two sets. The big jumps: keeping every mutual LoFTR match with new bars on 17 November; the DEM and the refined tilt on 19 November, which mostly helped dev2 because it flies high; using 3D terrain in the tilt only where it explains the photo better than a flat plane; the low-altitude adapter; and in December the sharper map below 150 metres and the high-altitude matcher. dev1 and dev2 were only reported, never used to tune, except that dev2 was part of the evidence for the high-altitude matcher.")

    # ================================================================ PREPROCESSING
    add("Preprocessing", "Compressing the map: <em>token size, bank size</em>",
        hbars([{"gap": "Token size (numbers per token), points vs 128"},
               {"l": "128 numbers", "s": "shipped", "v": 0, "t": "0", "c": LIME},
               {"l": "64 numbers", "v": -172, "ci": (-279, -79), "c": RED, "t": "−172 <small>+1 wrong</small>"},
               {"l": "32 numbers", "v": -523, "ci": (-674, -380), "c": RED, "t": "−523"}],
              110, 330, 900, -700, 50, lw=250, axis=("−700 points", "+50"), vw=220)
        + table(["Whole-view bank", "Size, 100 × 100 km", "Right window in top 5"],
                [["full (shipped)", "67.5 GB", "—"], ["compressed to 3,072", "23 GB", "within 2 points"], ["compressed to 2,048", "15 GB", "MegaLoc −2.8 points"], ["1,024 or less", "—", "clear loss"]],
                1080, 345, [260, 210, 260], on=(0,))
        + cap("<b>128 numbers is both the most accurate and the fastest:</b> smaller tokens put the right place first less often, so more photos need slow fallbacks. The bank could shrink to a third with no score change; not shipped.", 760)
        + src("ablations exp_pca_dims and exp_desc_pca_bank, dev1 + dev2, 1,000 photos, 95 % range shown"),
        "Two size choices in the stored map. Token search stores 128 numbers per DINOv2 token after PCA. Halving to 64 loses 172 points on the 1,000 dev photos and adds a wrong answer; 32 loses 523. It is not even faster, because more photos fall through to fallback searches. The whole-view bank of BoQ and MegaLoc vectors could be compressed from 67.5 to 23 gigabytes with the top-5 within two points and the final score unchanged. We did not ship that.")

    add("Preprocessing", "Brightness: <em>one stretch per map, not per crop</em>",
        table(["Variant", "Where the stretch is applied", "Result", "Verdict"],
              [["One stretch for the whole map", "once, at preprocessing", "baseline", "shipped"],
               ["Per crop, early test", "after 8-bit, Thermal-UAV", "+0.002 / +0.005 (one photo each)", "too small to read"],
               ["Per crop, in training", "training map windows, 2 seeds", "within noise", "no gain"],
               ["Per crop, at inference only", "after 8-bit, shipped weights", "−0.0085, range includes 0", "no gain"],
               ["Per crop from the raw 16-bit map", "inference only, before 8-bit", "+0.018 at 1–2 km, 4 of 32 look-alike photos answered wrong", "failed safety"],
               ["Raw crop in training and inference", "—", "not run", "untested"]],
              110, 330, [420, 420, 560, 210], on=(0,))
        + cap("The only gain came with new wrong answers, so the map keeps one stretch, set once from its 1st–99.5th percentile.", 820)
        + src("docs PER_CROP_NORMALIZATION (4 Dec); PARAM jobs loftr_xfer_1204, loftr_scale_gate_1204", "older"),
        "Would stretching each map crop to its own brightness range help the matcher? Four ways tested. None gave a clean gain. Stretching from the raw 16-bit map did help at 1 to 2 kilometres, but it answered 4 of 32 truth-removed photos wrongly, so it failed our safety rule. One variant, the raw crop in training too, was never run. We say no demonstrated gain, not proven useless.")

    # ================================================================ COARSE
    add("Coarse retrieval", "What each coarse part adds: <em>on − off</em>",
        hbars([{"l": "Diagonal looks", "s": "dev1 + dev2 + HyTES val", "v": 156, "ci": (61, 256)},
               {"l": "Adapter W", "s": "dev1", "v": 30, "ci": (-14, 78), "c": GREY},
               {"l": "Adapter W", "s": "dev2 · removes 1 wrong", "v": 18, "ci": (-37, 79), "c": GREY},
               {"l": "Whole-view search", "s": "dev1", "v": 20, "ci": (0, 50), "c": GREY},
               {"l": "Whole-view search", "s": "dev2", "v": -3, "ci": (-9, 0), "c": GREY},
               {"l": "256 m bank windows", "s": "dev1 + dev2", "v": 10, "ci": (-30, 60), "c": GREY},
               {"l": "Edge search", "s": "dev2, earlier build", "v": 34, "ci": (-2, 78), "c": DARK}],
              110, 320, 1700, -60, 280, lw=420, axis=("−60 points", "+280"))
        + cap("Points gained by keeping the part. Lime: the whole 95 % range is above zero. The looks pay most; the other parts are small on these sets and none adds a wrong answer.", 800)
        + src("ablations exp_looks, exp_w_vs_no_w, exp_desc_off, exp_bank_no256 (one switch each); edge search: older 500-photo run, 3 Dec"),
        "Each coarse part switched off on its own, on the submitted build. The diagonal looks are clearly worth it: 156 points. The photo adapter W adds 30 and 18 points, within noise, and removes one wrong answer. Whole-view search adds 20 on dev1 and costs 3 on dev2. The 256 metre bank windows add 10, within noise. Edge search was switched off only on an earlier build: it cost 34 points on dev2 and made the slowest photos slower. We keep the small parts because they are independent evidence for a new map and sensor, and they cost little time.")

    add("Coarse retrieval", "Token search vs <em>place-recognition networks</em>",
        hbars([{"gap": "Right place in the first 5"},
               {"l": "Token search", "s": "dev1", "v": .960, "t": "0.960"}, {"l": "Token search", "s": "dev2", "v": .896, "t": "0.896"},
               {"l": "BoQ + MegaLoc", "s": "dev1", "v": .606, "c": GREY, "t": "0.606"}, {"l": "BoQ + MegaLoc", "s": "dev2", "v": .554, "c": GREY, "t": "0.554"},
               {"l": "BoQ alone", "s": "dev1", "v": .542, "c": DARK, "t": "0.542"}, {"l": "BoQ alone", "s": "dev2", "v": .510, "c": DARK, "t": "0.510"},
               {"l": "MegaLoc alone", "s": "dev1", "v": .430, "c": DARK, "t": "0.430"}, {"l": "MegaLoc alone", "s": "dev2", "v": .354, "c": DARK, "t": "0.354"}],
              110, 300, 1700, 0, 1, lw=380, rh=56, axis=("0", "1"))
        + cap("A whole-view vector squeezes the photo into one number list; patch tokens keep where each thing sits. That is why token search leads and the networks only vote.", 880)
        + src("PACKS COARSE CB2: submitted code, A100, centre within 5 km, hit = half the footprint"),
        "Why our main search is DINOv2 patch tokens and not a trained place-recognition network. Over a 5 kilometre circle, BoQ and MegaLoc put the right map window in their top five for 35 to 61 percent of photos; token search for 90 to 96 percent. A whole-view vector loses the layout of a small low-altitude photo. So the networks are a second opinion in the vote, with photo-side adapters we trained.")

    add("Coarse retrieval", "Where the right place sits in <em>the list</em>",
        hbars([{"l": "Place 1", "s": "dev1 · dev2", "v": 457, "t": "483 · 457"},
               {"l": "Places 2–5", "s": "dev1 · dev2", "v": 30, "c": GREY, "t": "8 · 30"},
               {"l": "Places 6–9", "s": "the four looks", "v": 0, "c": GREY, "t": "0 · 0"},
               {"l": "Places 10–30", "s": "only if 1–9 fail", "v": 4, "c": GREY, "t": "2 · 4"},
               {"l": "Not in the list", "v": 9, "c": DARK, "t": "7 · 9"}],
              110, 330, 1200, 0, 500, lw=330, rh=74, axis=("0 photos", "500"))
        + tile(1390, 340, 420, "26", "points from places 10–30, all on dev2: 3 photos at 1.7–2 km", .9)
        + tile(1390, 560, 420, "0", "cost to sure photos: places 10–30 run only when 1–9 give nothing", 1.1)
        + cap("Bars: dev2. After place 20 nothing new appears, and each extra place costs fine-matching time.", 800)
        + src("PACKS COARSE CB7: submitted code, A100 benchmark, 500 photos per set"),
        "Where the true place first appears in the 30 handed to fine matching. Almost always first. Places 10 to 30 are tried only when nothing in the top nine passes, so they cost nothing on sure photos; they found 6 photos and earned 26 points on dev2. Seven dev1 and nine dev2 photos never had the right place in the list; all of them ended as no match, not wrong.")

    add("Coarse retrieval", "The 18 photo versions: <em>what they fix and break</em>",
        table(["Photos", "Chosen version right, as-logged wrong", "Chosen version wrong, as-logged right"],
              [["dev1, one zoom level (134)", "1", "2"], ["dev1, two zoom levels (366)", "11", "3"],
               ["dev2 below 1 km (309)", "0", "3"], ["dev2 1 km and up (191)", "7", "28"]],
              110, 340, [500, 520, 520])
        + tile(110, 700, 760, "36 of 36", "photos whose #1 the version choice broke came back through the fused list; 0 wrong answers", 1.0)
        + tile(960, 700, 850, "25°", "heading error on an earlier build: retrieval collapses (0.839 → 0.049). The ±10° grid is our limit.", 1.2)
        + src("PACKS COARSE CB4: submitted code, rank 1 only; 25° test: earlier build, 919 HyTES photos", "mixed"),
        "Token search tries 18 versions of the photo: three headings, three sizes, normal and inverted heat. Low down, the chosen version fixes more first places than it breaks, 12 against 5. At 1 kilometre and up it breaks four times as many as it fixes, but none of those photos was sure, so all went to the vote, and the unchanged photo's list brought the right place back every time. A heading error of 25 degrees, outside the grid, collapses retrieval; that is a real limit.")

    add("Coarse retrieval", "Coarse retrieval: <em>tried and dropped</em>",
        table(["Tried", "Result", "Why dropped"],
              [["BoQ alone as the search", "within 8σ: 0.086 vs 0.928 for token search", "far too coarse"],
               ["New descriptor heads", "own top-5 0.835; dev1 −0.010 to −0.026", "no gain on real flights"],
               ["Sizes ±15 % instead of ±7 %", "right #1 0.782 → 0.755", "gaps between sizes"],
               ["No inverted heat (12 versions)", "7.35 vs 7.50 points per photo", "lost points"],
               ["Heading 0° only", "80 → 70 points under a 10° error", "not robust"],
               ["Looks at 5 % of the footprint", "farther from the truth on 66 vs 18 photos", "lost reach"],
               ["Edge search at the chosen version", "top-5 −0.016 on 126 HyTES photos", "no clear gain"],
               ["Score fusion instead of rank fusion", "not tested", "—"]],
              110, 320, [520, 720, 420])
        + src("PACKS COARSE CB13; rows from earlier builds except the token-size test", "mixed"),
        "What else we tried in coarse retrieval. Each row has a number, and the one we never tested says so: score fusion instead of rank fusion.")

    # ================================================================ FINE
    add("Fine matching", "LoFTR's refinement step: <em>with vs without</em>",
        table(["Pair test, thermal-tuned weights", "Correct", "Within 1σ"],
              [["confidence ≥ 0.2, then refinement (usual)", "0.877", "0.820"], ["confidence ≥ 0.05", "0.922", "0.858"],
               ["every mutual match, no refinement, RANSAC 8 px", "0.948", "0.930"]],
              110, 320, [560, 120, 130], on=(2,))
        + table(["Whole pipeline (wrong)", "dev1", "HyTES", "Thermal-UAV", "P4"],
                [["usual, old bars", "0.877 (0)", "0.606 (3)", "0.917 (3)", "0.764 (1)"],
                 ["no refinement, same strictness", "0.913 (2)", "0.674 (6)", "0.938 (15)", "0.744 (6)"],
                 ["no refinement, bars ×1.30", "0.924 (0)", "0.683 (3)", "0.950 (4)", "0.751 (4)"]],
                110, 600, [420, 160, 160, 190, 160], on=(2,))
        + tile(1380, 330, 430, "55 %", "of correct matches have confidence below 0.2: on repeating ground the right cell wins narrowly", .9)
        + tile(1380, 560, 430, "3.24 → 2.79 s", "fine stage per photo when the unused layers are skipped; 0 decisions change", 1.1)
        + cap("Two changes together: no confidence cut and no refinement. Many more matches let RANSAC decide; the bars were raised once for the extra look-alikes. P4 is the one set where it still costs.", 860)
        + src("FME §1, §7; PACKS FINE B4; dev1 search 5 km off; not rerun on the final build", "older"),
        "We do not run LoFTR's fine, sub-pixel refinement step. LoFTR normally keeps only pairs above a confidence of 0.2 and then refines them. On thermal against a map, 55 percent of the correct matches fall below that cut. Keeping every mutual match and letting RANSAC decide raised correct placements from 0.877 to 0.948 on the pair test. In the pipeline it first let in more look-alikes, Thermal-UAV went to 15 wrong, so the bars were raised by 1.3 and wrong answers came back to the old level, except on P4. One placement fitted to hundreds of matches averages out the 8 pixel grid, so position does not suffer. Skipping the unused layers also saves time and changes no decision. These tests are on an earlier build with the same weights.")

    add("Fine matching", "Fine matching: <em>settings kept and dropped</em>",
        table(["Setting", "Result", "Verdict"],
              [["Canvas grows to fit the whole photo", "+0.014; wrong answers 28 → 16", "kept"],
               ["Retry at 1.5× the ground pixel", "switched off: −0.012 / −0.003", "kept"],
               ["Early stop at 322 inliers off", "+0.0002 ± 0.0043", "kept (saves time)"],
               ["Pool RANSAC over all windows", "never better on its own bar", "dropped"],
               ["Sum agreement across windows", "−0.002 to −0.010", "dropped"],
               ["Whole crop in one LoFTR call", "−0.009", "dropped"],
               ["CLAHE contrast as input", "+0.0025 ± 0.0044", "dropped (neutral)"],
               ["PnP camera position as the answer", "median 5.4–5.7σ vs 0.35σ", "dropped"],
               ["Relational veto", "+0.0003 ± 0.0011 after canvas fit", "dropped"]],
              110, 320, [560, 600, 330], on=(0, 1, 2))
        + src("FME §9: full dev set, 4,010 photos (our own sets, not dev1 / dev2), replay or logged runs", "older"),
        "Settings around the matcher, tested on our own 4,010 development photos. Kept: the canvas that grows to fit the whole photo, which also cut wrong answers from 28 to 16; the retry at a coarser ground pixel; the early stop, which costs nothing and saves time. Dropped: pooling RANSAC across windows, agreement sums, one big LoFTR call, CLAHE, using PnP's camera position, and a relational veto that canvas fit made redundant.")

    add("Fine matching", "Three ways to fine-tune LoFTR, <em>two shipped</em>",
        card(110, 320, 540, 600, "TRANSFORMER ONLY", "More training of the coarse transformer", "0.86 → 0.93",
             ["correct pairs on held-out HyTES", "Whole pipeline: never beat the Thermal-SAT base", "Thermal-UAV wrong answers 4 → 23"], "dropped", d=.5, bigg=True)
        + card(690, 320, 540, 600, "BACKBONE L2–L3 + TRANSFORMER", "High-altitude backbone-FT", "0.785 → 0.844",
               ["dev2 at 1 km and up", "HyTES 1 km and up: 0.719 → 0.742", "0 wrong; the only kind that lifted high flights"], "shipped ≥ 1 km", on=True, d=.8)
        + card(1270, 320, 540, 600, "SMALL ADAPTER, FROZEN BASE", "Low-altitude adapter", "+0.013",
               ["our own held-out photos below 1 km", "0.66 M trained numbers", "at 1 km and up it hurts: −0.024"], "shipped < 1 km", on=True, d=1.1)
        + src("docs LOFTR_FINETUNING B5–B7; FINE B1; PARAM rounds 13 Nov – 5 Dec", "mixed"),
        "Every fine-tuning round falls into three kinds. Training the coarse transformer more makes pairs match better but the whole pipeline no better, and it adds confident wrong answers, because training raises look-alike inliers too. Training the upper backbone with the transformer is the only kind that lifted high-altitude flights; that is the High-altitude backbone-FT. A small adapter on a frozen base helps below 1 kilometre and hurts above; that is the Low-altitude adapter. So each is used only on its own side.")

    add("Fine matching", "Two matchers: <em>each side of 1 km</em>",
        hbars([{"gap": "Low-altitude adapter vs Thermal-SAT base"},
               {"l": "Below 1 km", "s": "own held-out, 1,551 photos", "v": .0132, "ci": (.0022, .0242), "t": "+0.013"},
               {"l": "Below 1 km", "s": "Thermal-UAV test, 2,257", "v": .0049, "ci": (-.0012, .0108), "c": GREY, "t": "+0.005"},
               {"l": "1 km and up", "s": "15 held-out sets, 377", "v": -.0236, "ci": (-.0441, -.0073), "c": RED, "t": "−0.024"},
               {"gap": "High-altitude backbone-FT vs Thermal-SAT base, 1 km and up"},
               {"l": "dev2", "s": "191 photos · 38 better, 11 worse", "v": .0587, "t": "+0.059"},
               {"l": "HyTES, 10 held-out sites", "s": "718 photos", "v": .0232, "t": "+0.023"},
               {"gap": "Moving the switch up to 2.8 km"},
               {"l": "dev2", "s": "look-alikes 10 vs 8", "v": -.009, "ci": (-.0202, .0016), "c": GREY, "t": "−45 points"}],
              110, 300, 1700, -.05, .07, lw=440, rh=58, axis=("−0.05 score", "+0.07"))
        + src("PACKS FINE B1; CLEAN_MAIN_BENCHMARK §4; 0 wrong answers in every high-altitude row on normal search", "mixed"),
        "Why two matchers and why 1 kilometre. Below 1 kilometre the adapter helps on our own held-out photos; on the Thermal-UAV test it is positive but not significant. At 1 kilometre and up the adapter hurts. There the High-altitude backbone-FT gains on dev2 and on 10 held-out HyTES sites, with no wrong answer. Moving the switch up to 2.8 kilometres lost 45 points on dev2 and added look-alikes. Caveat: with the search centre moved 5.5 to 7.5 kilometres off, the high-altitude matcher added 4 wrong answers and removed 1 on 660 photos.")

    add("Fine matching", "Fine-tuning rounds that <em>did not ship</em>",
        table(["Round", "What happened", "Why not shipped"],
              [["More transformer training, 13–14 Nov", "better pairs; Thermal-UAV wrong answers 4 → 23", "not more general"],
               ["Transformer + backbone, souped, 15–16 Nov", "gains only on flights in its training areas", "in-sample"],
               ["Replace the ResNet: DINOv2, EfficientLoFTR, ALIKED + LightGlue, RoMa, XoFTR", "none beat the Thermal-SAT base on pairs", "worse"],
               ["Six adapter variants, 27–30 Nov", "none passed both height checks", "the data mix sets the limit"],
               ["Teammate retrains, 1–2 Dec", "dev2 1 km+ +0.038, but 88 of 500 false accepts with the true place removed", "failed look-alike test"],
               ["Adapter warm start, 4 Dec", "real thermal −0.003; 1–3 new wrong", "worse"]],
              110, 320, [600, 640, 380])
        + cap("The lesson every round repeated: training raises right and look-alike matches together, so each checkpoint must pass a look-alike test.", 870)
        + src("docs LOFTR_FINETUNING B6, DOMAIN_ADAPTATION_DA2; PARAM hif_fine_v1, loftr_xfer_1204", "mixed"),
        "The rounds we ran and did not ship. Most matched pairs better but gave more confident wrong answers in the pipeline. The clearest case: a teammate's retrain gained on dev2's high photos but accepted 88 wrong places out of 500 when the true place was removed. Since then every checkpoint goes through that look-alike test before it can ship.")

    add("Fine matching", "A second matcher after LoFTR: <em>tried, not shipped</em>",
        table(["Second matcher", "Extra placed", "Cost", "Why not"],
              [["MIND descriptor", "846 → 998 of 1,260 HyTES", "4 wrong", "wrong answers"],
               ["SuperPoint + LightGlue", "846 → 921", "bar fitted on half: +6–7 wrong on the other", "wrong answers; licence"],
               ["eRoMa (dense, DINOv2)", "oracle dev1 0.654 → 0.705", "own DINOv2; never timed on the Jetson", "time, memory"],
               ["RoMa as a rescuer", "+1.4 % of pairs", "+640 ms, more look-alikes", "time"],
               ["Agreement accept, SuperPoint + LightGlue", "dev1 +0.0144 (colour map)", "more wrong on the pan map", "wrong answers"]],
              110, 330, [440, 420, 520, 300])
        + cap("eRoMa was the only one that matched forest (72 of 101 frames, LoFTR 0), but it does not fit the board.", 820)
        + src("PACKS FINE B3; RESULTS_HISTORY §3; HyTES test flights 300–3,000 m, older matcher and bars", "older"),
        "When LoFTR finds nothing, could a second matcher rescue the photo? Every one we tried either added wrong answers or needed time and memory the Jetson does not have. eRoMa is worth mentioning: it was the only one that matched forest.")

    # ================================================================ ABSTENTION
    add("Abstention", "Each answer rule, <em>switched off</em>",
        hbars([{"l": "z rescue, both passes", "v": 51, "ci": (10, 100)},
               {"l": "Flat-ground guard", "v": 50, "ci": (-10, 130), "c": GREY},
               {"l": "Coarse's own answer", "v": 21, "ci": (-67, 102), "c": GREY},
               {"l": "1.5× bar below 1 km", "v": 15, "ci": (-88, 116), "c": GREY},
               {"l": "Near-miss second look", "v": 11, "ci": (-45, 58), "c": GREY},
               {"l": "Coarse veto", "s": "never fires", "v": 0, "c": GREY, "t": "0"},
               {"l": "Places 10–30", "v": -15, "ci": (-114, 81), "c": GREY}],
              110, 320, 1180, -130, 140, lw=380, axis=("−130 points", "+140"), vw=150)
        + tile(1380, 330, 430, "+1,717", "points from the ambiguity veto: look-alikes 13 with it, 98 without", .9)
        + tile(1380, 580, 430, "3,733", "photos replayed: dev1, dev2, HyTES, Thermal-UAV, with truth-hidden copies", 1.1)
        + cap("Points the rule adds (on − off); a look-alike accepted on a truth-hidden copy counts −20. Only the veto and the z rescue clearly earn their place; the rest are small either way.", 790)
        + src("PACKS ABSTENTION B3b: replay of the submitted build's A100 logs, one rule changed, 3,733 of 3,736 decisions reproduced"),
        "Every answer rule switched off one at a time, by replaying the logs of the submitted build. The ambiguity veto is by far the most important: without it the truth-hidden copies would accept 98 look-alikes instead of 13. The z rescue is the only other rule whose range is clearly above zero. The others trade a few right answers for a few look-alikes; we keep them because each guards a case we saw.")

    add("Abstention", "The inlier bar, <em>from 100 to 250</em>",
        lines([("net points", LIME, [-124, -57, 4, 0, 2, -96, -205])], ["100", "120", "140", "145", "150", "200", "250"], 230, 360, 1000, 380, -220, 40,
              [-200, -150, -100, -50, 0], xl=["19 look-alikes", "", "", "13 · shipped", "", "7", "4"], fmt="{:+.0f}")
        + tile(1380, 350, 430, "140–150", "a flat top: ±5 changes almost nothing, ±20 costs about 50 points", .9)
        + tile(1380, 590, 430, "200 at every height", "would score +64 to +79 here; picking it on these sets would be tuning on the test", 1.1)
        + cap("Net points against the shipped rules, with the 1.5× bar below 1 km kept. Lower bars let in look-alikes; higher bars lose right answers.", 880)
        + src("PACKS ABSTENTION B18: replay of the submitted build's A100 logs, bar changed only"),
        "How sensitive the result is to the 145 inlier bar. Between 140 and 150 nothing changes. Twenty below or above costs about 50 points: lower bars let look-alikes in, 19 at a bar of 100, and higher bars lose right answers. One bar of about 200 at every height scores better on these photos, but choosing it here would be fitting on the evaluation sets, so we did not.")

    add("Abstention", "Abstention: <em>tried and dropped</em>",
        table(["Idea", "Result", "Why dropped"],
              [["Learned answer-or-abstain model", "within about 1 % of today's points", "answered look-alikes on the other sensor"],
               ["Refitted answer rule", "floor landed at 144–165, next to today's 145; look-alikes 23 → 33", "not better"],
               ["Earlier abstention add-on", "dev2 −0.0074; 7.5 s vs 4.8 s a photo", "slower, no gain"],
               ["Post-match rescue, 7 variants", "0 extra answers on 790 high photos; 1–2 false rescues", "unsafe"],
               ["Bar relative to the photo's other places", "7 look-alikes vs 29 on 3,941 truth-hidden photos", "promising, not in time"],
               ["Centre fallback stage", "dev1 +0.002, dev2 identical", "no effect"]],
              110, 320, [560, 700, 420])
        + src("PACKS ABSTENTION B15; docs RESCUE_ABLATION (8 arms, PARAM)", "mixed"),
        "What we tried in the answer rules and dropped. The learned abstention model matched our points but, trained on one sensor, it accepted look-alikes on the other, which our fixed rules refuse. Post-match rescue never added an answer on high photos and made false rescues on Thermal-UAV. A bar relative to the photo's own other places looked promising but came too late to test properly.")

    # ================================================================ CORRECTION
    add("Answer correction", "Answer correction: <em>each part on vs off</em>",
        hbars([{"l": "DEM height above ground", "s": "HyTES, 15 sites, 1,011", "v": .084, "ci": (.055, .118), "t": "+0.084"},
               {"l": "Tilt blend", "s": "P4, 300", "v": .071, "ci": (.037, .104), "t": "+0.071"},
               {"l": "Tilt blend", "s": "HyTES, 15 sites, 1,018", "v": .007, "ci": (-.027, .037), "c": GREY, "t": "+0.007"},
               {"l": "Tilt blend", "s": "Thermal-UAV, 560", "v": 0, "c": GREY, "t": "0 · straight down"},
               {"l": "Step back vs PnP position", "s": "2–3 km", "v": .194, "ci": (.151, .310), "t": "+0.194"}],
              110, 330, 1180, -.05, .33, lw=390, rh=74, axis=("−0.05 score", "+0.33"), vw=200)
        + tile(1380, 340, 430, "−2,520 → 4,046", "dev2 points: photo centre vs stepping back to the drone", .9)
        + tile(1380, 590, 430, "12 of 15", "HyTES sites gain from the blend; Cederberg and St Helena lose", 1.1)
        + cap("Score change from keeping the part, 95 % range. One run, one part switched off per arm, same harness.", 820)
        + src("CLEAN_MAIN_BENCHMARK §5 (job 818516); step back: dev2 logs; PnP position: PACKS FINE B14"),
        "The parts that turn a match into a position, each switched off. The DEM, height above the ground instead of above take-off, adds 0.084 on HyTES. Blending the match's own tilt with the metadata tilt adds 0.071 on P4, a little on HyTES, and nothing on Thermal-UAV, whose camera points straight down. Stepping back from where the camera looked to the drone is the biggest single correction: on dev2, answering at the photo centre would score minus 2,520 points. Using PnP's camera position instead of the step back loses badly at 2 to 3 kilometres.")

    add("Answer correction", "Tilt from the match: <em>three versions, one kept</em>",
        card(110, 330, 540, 560, "21 NOV", "Terrain only where relief ≥ 20 m", "0.929 · 0.846", ["dev1 · dev2", "on flat dev2 the terrain was switched off almost everywhere"], "replaced", d=.5, bigg=True)
        + card(690, 330, 540, 560, "23 NOV", "3D terrain everywhere, per-photo weight", "0.940 · 0.883", ["dev1 · dev2", "failed a stress test where the DEM disagrees with the ground: −0.063"], "rejected", d=.8, bigg=True)
        + card(1270, 330, 540, 560, "23 NOV", "3D terrain only where it explains the photo better than a plane", "0.939 · 0.880", ["dev1 · dev2", "every stress test passes: relief, 3 km, 5° and 10° heading error, night"], "shipped", on=True, d=1.1)
        + src("docs POSE_LAYER §2–3; PARAM A100, 500 photos per set; tilt error above 350 m 0.64° → 0.54°", "older"),
        "Three versions of the tilt we measure from the match. The first switched the terrain off wherever relief was under 20 metres, which on dev2 is everywhere, yet a few metres of relief already matter at 1 kilometre. Using 3D terrain everywhere scored highest but broke when the DEM disagrees with the real ground. The shipped version uses the terrain only where it explains the photo better than a flat plane: almost the same score, and it passes every stress test.")

    # ================================================================ EDGE
    add("Edge · Jetson Orin NX", "Speed-ups on the board: <em>kept and dropped</em>",
        hbars([{"l": "Transform the map once", "s": "+2.6 GB", "v": 6.9, "t": "−6.9 s"},
               {"l": "Lean CFOG", "v": 2.7, "t": "−2.7 s"},
               {"l": "GPU verification", "v": 1.4, "t": "−1.4 s"},
               {"l": "RANSAC on a CPU thread", "v": 1.2, "t": "−1.2 s"},
               {"l": "Start fine matching early", "s": "+0.1 GB", "v": .39, "t": "−0.39 s"}],
              110, 330, 860, 0, 7.5, lw=330, rh=70, axis=("0 s saved", "7.5 s"), vw=150)
        + table(["Dropped", "Measured on the board"],
                [["TensorRT DINOv2", "wrong features (cosine 0.878)"], ["TensorRT matcher", "exact, no faster (13.96 vs 13.88 s)"],
                 ["FP32 TensorRT DINOv2", "same points, slower (22.2 vs 21.7 s)"], ["CUDA graphs", "out of memory with the map transform"],
                 ["64-number tokens", "−172 points, slower"]], 1060, 330, [300, 450])
        + cap("Each saving measured alone, so they do not add. TensorRT also needs fixed input sizes, and our canvas changes with height.", 800)
        + src("report 6.2–6.7, Fig. 26; EDGE-PACK B4; board jobs J0012, J0016; ablations exp_pca_dims", "mixed"),
        "What paid off on the Jetson and what did not. Transforming the map once for all photo versions was the biggest saving, almost 7 seconds a photo, for 2.6 gigabytes. TensorRT did not help: DINOv2 gave wrong features in half precision and was slower in full precision, and the matcher was exact but no faster. Our slow steps are memory reads, which our own kernels target.")

    # ================================================================ BUGS
    add("How we got here", "Bugs we found, and <em>what they had cost</em>",
        table(["Bug", "What it cost", "After the fix"],
              [["Drone photos fed upside down", "right place first on 15.2 % of photos", "93.8 %"],
               ["All 64 HyTES test maps were one template", "every earlier number on them invalid", "maps rebuilt"],
               ["HyTES truth off its map by 2–110 m", "HyTES under-scored", "corrected per flight"],
               ["Second pass accepted at the unscaled bar", "bar tests only half applied", "1.5× bar chosen after the fix"],
               ["DEM never reached the fine stage", "height above take-off used by mistake", "fixed in the fine stage"],
               ["Board's OpenCV keeps about 7 % fewer inliers", "fewer accepts on the Jetson only", "inliers recounted on the final fit"],
               ["Look-alike counter counted near answers", "1,469 \"false accepts\"", "297 real ones"]],
              110, 320, [600, 560, 480])
        + cap("Each was caught by a check that did not trust a surprising number.", 900)
        + src("DATA-PREP-ALL Part B; FME §14; LOFTR_FINETUNING B6; DEV2_AUDIT; report 6.3", "mixed"),
        "Bugs that changed numbers, and how we found them. Photos fed upside down put the right place first on only 15 percent of photos. Every HyTES-style test map was one template. The second pass ignored the scaled bar, so earlier bar tests were half applied. The DEM never reached the fine stage in one version. The Jetson's OpenCV counts fewer inliers than the server's. Each was found because a surprising result was treated as a bug until shown otherwise.")
    return S
