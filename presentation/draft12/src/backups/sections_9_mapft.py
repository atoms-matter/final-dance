# 12 Dec: backups for main slide 12 (final fine-tuning on the given map). Appended to the Fine matching section.
# Sources: atoms-matter/actual_dance_tuner branch map-finetune: map_finetune/README.md (7-8 Dec study, "findings" 2, 3, 6, 9,
# round 5b, coverage, cross-map), FINAL_FINETUNE_2026-12-12.md (12 Dec scores), handoffs/2026-12-12_HMIX_SELECTED.md
# (corrected coarse-only probe); final fine-tune report handoff 12 Dec (package check, low-route arms);
# atoms-matter/pan2lwir README + data/satara_poses.py (TherA views, poses), satara_eval table (R0 / PAR on Satara).

FT = "assets/ft12/"


def _tile(f, x, y, w=160, h=128, cap=""):
    o = f'<img src="{FT}{f}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;object-fit:cover;border:1px solid var(--line)">'
    if cap:
        o += e_txt(x, y + h + 4, w, cap, 17, "var(--grey)", "text-align:center")
    return o


def ft1():
    b = [x_h("Does fine-tuning on the map make the matcher accept wrong places?")]
    b.append(x_sub("750 thermal–map pairs from an older map, fixed before training, run at serving settings: which pairs reach the 145-pair bar to answer?"))
    b.append(x_head(110, 290, 820, "Correct pairs that reach the bar, of 250"))
    b.append(x_bars(110, 340, 380, 300, [("submitted high matcher", 225, "225", OLD), ("final high matcher (half TherA, half PAR)", 222, "222", LIME),
                                        ("PAR-only LoRA, not shipped", 220, "220", OLD)], 250, rh=56, gap=18, size=23))
    b.append(x_head(1010, 290, 800, "Wrong places that reach the bar"))
    b.append(stat_box(1010, 340, 390, 220, "Near shifts, of 250", "0", "each matcher", "the right area, moved off the true place"))
    b.append(stat_box(1420, 340, 390, 220, "Random places, of 250", "0", "each matcher", "a crop from elsewhere on the map"))
    b.append(x_boxes([("Real photos, final package", "0 far", "on d1 and d2", "1,000 photos; a far answer is one far from the true place"),
                      ("Late answers", "0", "on d1 and d2", "the new weights have the same sizes, so the time per photo does not move"),
                      ("Why test pairs, not only scores?", "rare", "wrong places", "a few wrong answers hide in a total score; the probe counts them directly")], y=700, h=240))
    return x_foot_notes(b, "Probe: 12 Dec, coarse matches + RANSAC 8 px + 145 bar, as served; 250 correct, 250 near-shift and 250 random pairs. Far answers: final package, 12 Dec.",
        "The worry with fine-tuning is that the matcher learns to find agreeing pairs everywhere, including at wrong places. So we kept 750 pairs from an older map, fixed before training, and ran each matcher on them exactly as the pipeline serves. "
        "None of the three accepts a single wrong place: zero of 250 near shifts and zero of 250 random crops. Correct pairs stay where they were, 222 of 250 against 225 for the submitted matcher. On the real photos, the final package gives no far answer and no late answer on d1 and d2. "
        "IF PUSHED (do not volunteer): an earlier version of this probe ran LoFTR's fine stage, which serving does not, so the numbers in the first handoff (88 of 89, 136 of 161) are replaced by these. "
        "In the corrected probe the final high matcher keeps 87 of 89 correct pairs at 1 to 1.5 kilometres against 89 of 89, which breaks the pre-set rule for that band; the team chose it anyway. "
        "The probe skips the candidate ladder and the geometry and ambiguity checks, so it is stricter than the pipeline. On one HyTES set, Aliso Canyon with its thermal remapped to PAN (a harder test than its real thermal), the low route gives one new far answer.")


def ft2():
    b = [x_h("Why retrain the low adapter itself, and not add a LoRA beside it?")]
    b.append(x_sub("Adapter: the small block in front of the low matcher that turns thermal into map-like features. LoRA: a small add-on trained on top of frozen weights."))
    b.append(x_head(110, 280, 820, "Change in d1 points: 500 photos, all below 1 km"))
    items = lambda v: [("adapter retrained (shipped)", v[0], f"{v[0]:+d}", LIME), ("half retrained, half submitted", v[1], f"{v[1]:+d}", OLD),
                       ("adapter, low heights only", v[2], f"{v[2]:+d}", OLD), ("LoRA beside, PAR", v[3], f"{v[3]:+d}", OLD),
                       ("LoRA beside, PAR + TherA", v[4], f"{v[4]:+d}", OLD)]
    b.append(x_cols(110, 340, 820, 300, items([34, 30, -6, -34, -38]), -50, 50, size=19))
    b.append(x_head(1010, 280, 800, "Change in d2 points: 500 photos, only the low matcher changed"))
    b.append(x_cols(1010, 340, 800, 300, items([7, -1, 19, -4, -9]), -50, 50, size=19))
    b.append(x_boxes([("LoRA beside the adapter, 6 sizes", "−20 to +14", "on d1", "ranks 8 to 64, two learning rates, trained on the given map's views: noise"),
                      ("Also unfreeze LoFTR", "+3", "on d2", "against +27 and +19 for the adapter alone, 3 seeds averaged each"),
                      ("What the file changes", "0.66 M", "numbers", "the adapter's 6 tensors, same shapes: the pipeline loads it unchanged")], y=760, h=205))
    return x_foot_notes(b, "Charts: 12 Dec, Satara map views, final engine, against the submitted package. Boxes: map fine-tune study, 7 Dec, each map's own views.",
        "Below one kilometre the matcher already has a small trained adapter. We tried two ways to fit it to the map: retrain the adapter itself, or freeze it and add a LoRA beside it. "
        "On d1 the retrained adapter gains 34 points; every LoRA beside it loses 34 to 38. In the earlier study, six LoRA sizes beside the frozen adapter all landed between minus 20 and plus 14, which is noise. Unfreezing LoFTR as well did no better. "
        "A half-and-half blend with the submitted adapter was close, plus 30, and training on low heights only lost 6. The retrained adapter keeps the same six tensors, so nothing in the pipeline changes. "
        "IF PUSHED (do not volunteer): on d2 the retrained adapter alone gains only 7, 90 percent range minus 16 to plus 31, and the low-heights-only version scored more there, plus 19. "
        "The d1 gain's 90 percent range is minus 4 to plus 72. We compared these options on d1 and d2 and kept the best, so the gain is optimistic.")


def ft3():
    b = [x_h("Why synthetic thermal looks, and not plain map crops?")]
    b.append(x_sub("The photo shows heat, the map shows light. Plain map crops teach brightness; a random look every time forces the matcher onto shapes."))
    b.append(x_head(110, 280, 900, "Low adapter trained on the given map's views: change in d1 points, 90 % range"))
    b.append(x_whisk(110, 360, 330, 360, [("plain map crops (R0)", -38, -84, 2, "−38", OLD), ("one random tone curve (R1)", -2, -46, 40, "−2", OLD),
                                         ("PAR (R3)", 34, 2, 66, "+34", LIME)], -100, 100, rh=80, size=22, tw=120))
    b.append(x_head(1010, 280, 800, "Same check on the Satara map: a separate run"))
    b.append(e_table(1010, 330, [330, 200, 200], ["trained on", "d1 change", "d2 change"],
                     [["plain map crops (R0)", "−66", "+15"], ["PAR looks", "<b style='color:var(--lime)'>+34</b>", "+11"]], size=22))
    b.append(_tile("pan_r3.png", 1010, 545, cap="map view"))
    b.append(_tile("r3_0.png", 1180, 545, cap="PAR"))
    b.append(_tile("r3_1.png", 1350, 545, cap="PAR"))
    b.append(_tile("thera_r3.png", 1520, 545, cap="TherA"))
    b.append(x_boxes([("Stronger tha PAR (R4)", "+38 / +15", "d1 / d2", "inside PAR's spread over seeds: no better, so PAR stays"),
                      ("Plain crops on d2", "+27", "against +31 for PAR", "skipping PAR costs more on some maps than others; it is never better"),
                      ("TherA, for the high matcher", "half", "of its views", "a learned satellite-to-thermal look: trees cool, fields and roofs warm")], y=745, h=215))
    return x_foot_notes(b, "Left and boxes: map fine-tune study, 7 Dec, each map's own views, PAR as a 3-seed average. Table: 12 Dec, Satara map views. Tiles: Satara.",
        "The matcher has to pair a thermal photo with a light image. If we train it on plain crops of the map, both sides look the same and it learns brightness, which fails on thermal: minus 38 on d1. "
        "The PAN Appearance Randomiser (PAR, earlier called R3) gives every training view a new random look: random polarity, random tone curves mixed by smooth masks, blurred patches and uneven brightness, then camera blur, vignetting, stripes and noise. Brightness becomes useless, so the matcher learns shapes. "
        "On the Satara map the same holds: plain crops lose 66 points on d1, PAR gains 34. Going stronger tha PAR did not help. For the high matcher, half the views come from TherA, a public satellite-to-thermal generator we fine-tuned, which gives a learned thermal look. "
        "IF PUSHED (do not volunteer): on the high route a PAR-only LoRA scored more on d2, plus 47 against plus 33, but kept 220 of 250 correct probe pairs against 222; the team chose the TherA mix. "
        "The minus 38 range touches zero, plus 2 at the top.")


def ft4():
    b = [x_h("How long do we train, and how many seeds?")]
    b.append(x_sub("Steps are fixed before the map arrives: the real map has no photos to pick a checkpoint with. A seed is one training run from its own random start."))
    b.append(x_head(110, 280, 820, "Low adapter: change in points by training length"))
    b.append(x_bars(110, 330, 300, 380, [("500 steps · d1", 28, "+28", OLD), ("500 steps · d2", 11, "+11", OLD), ("1,500 (shipped) · d1", 33, "+33", LIME),
                                        ("1,500 (shipped) · d2", 21, "+21", LIME), ("4,500 · d1", 0, "0", OLD), ("4,500 · d2", 19, "+19", OLD)], 40, rh=40, gap=12, size=22))
    b.append(x_head(1010, 280, 800, "Low adapter, 1,500 steps: change in d1 points"))
    b.append(x_bars(1010, 330, 290, 380, [("seed 0", 50, "+50", OLD), ("seed 1", 34, "+34", OLD), ("seed 2", 14, "+14", OLD),
                                         ("average of the 3 (shipped)", 34, "+34", LIME), ("average of seeds 3–5", 48, "+48", LIME)], 60, rh=46, gap=14, size=22))
    b.append(x_boxes([("High matcher, one seed each", "12 of 12", "gained on d2", "+6 to +60, mean +38; same recipe as shipped, on the d2 map's views"),
                      ("Average high seeds?", "+11 to +48", "3-seed averages", "no steadier than one seed, so one seed ships"),
                      ("Why average the low seeds", "+14 to +50", "one seed", "two separate 3-seed averages: +34 and +48")], y=745, h=215))
    return x_foot_notes(b, "All: map fine-tune study, 7–8 Dec, each map's own views, against the submitted package. 1,500-step rows: mean of 3 seeds.",
        "How long: 1,500 steps for the low adapter. 500 is too short; at 4,500 the d1 gain falls to zero, because it starts to fit the synthetic views instead of thermal. The high matcher gets 500 steps. "
        "How many seeds: one low-adapter seed can land anywhere from plus 14 to plus 50 on d1, so we average the weights of three seeds. Two separate three-seed averages gave plus 34 and plus 48; the first sits on its seeds' mean of plus 33. "
        "The high matcher is steadier: with the same recipe, all 12 seeds gained on d2, so one seed ships; averaging high seeds was no steadier. "
        "IF PUSHED (do not volunteer): the final high matcher on the Satara map is a single seed, and one seed on d2 varies by about 20 points. These step and seed results come from training on each test map's own satellite image, not on the Satara map.")


def ft5():
    b = [x_h("Does the gain hold on real thermal flights, and far from the test photos?")]
    b.append(x_sub("HyTES: real airborne thermal flights in the USA, each over its own satellite map. None of them was used to train."))
    b.append(x_head(110, 280, 820, "Final package: change in points per real thermal flight, all heights"))
    b.append(x_cols(110, 350, 820, 260, [("Mohave<br>&nbsp;", -7, "−7", OLD), ("Santa<br>Barbara", 4, "+4", LIME), ("Canyon-<br>lands", 8, "+8", LIME), ("Canyonlands<br>2014", -8, "−8", OLD),
                                        ("San<br>Jacinto", -1, "−1", OLD), ("Meteor<br>Crater", 33, "+33", LIME), ("Aliso<br>Canyon", -1, "−1", OLD)], -40, 40, size=19))
    b.append(x_head(1010, 280, 800, "Low adapter: where the training views come from"))
    b.append(x_whisk(1010, 360, 300, 330, [("the whole map", 50, 12, 90, "+50", LIME), ("≥ 5 km from every photo", 32, 6, 60, "+32", LIME),
                                          ("only within 2 km", 28, -10, 64, "+28", OLD)], -20, 100, rh=80, size=22, tw=120, zero="d1, no change"))
    b.append(x_boxes([("Trained on another map", "+32", "on d2", "high matcher trained on the other region's map; +38 on d2's own map"),
                      ("Far from the photos, d2", "+15", "views ≥ 2 km off", "the same as views only near the photos, +15"),
                      ("New far answers", "0", "on these 7 flights", "real thermal: Aliso Canyon keeps the one far answer the submitted package had")], y=745, h=215))
    return x_foot_notes(b, "Flights: 12 Dec, final package against the submitted one, all frames, both routes. Right and boxes: map fine-tune study, 7–8 Dec, one seed, 90 % range.",
        "Two checks that the gain is not tied to d1 and d2. First, real thermal flights from HyTES that played no part in training: per flight the change is minus 8 to plus 33, so nothing breaks, and Meteor Crater gains 33. "
        "Second, coverage: if we train only on views at least 5 kilometres from every test photo, d1 still gains 32 points. A high matcher trained on one region's map still gains 32 on the other region. So the fine-tune learns the map's look and the step from map to thermal, not the test spots, which matters on a 100 kilometre map. "
        "IF PUSHED (do not volunteer): on Aliso Canyon with the thermal remapped to PAN, the low route loses 70 points, 90 percent range minus 128 to minus 16, with one new far answer. "
        "HyTES flights were also used once, early on 11 December, to compare recipes, so they are not fully clean. The Satara map is not the contest map; the expected gain on a new map, 30 to 50 points on low frames, is an estimate.")


def ft6():
    b = [x_h("How are the training views made?")]
    b.append(x_sub("Every view is cut from the given map through a simulated drone camera, 320 × 256 pixels, so its true place is known exactly."))
    b.append(e_table(110, 260, [250, 725, 725], ["", "TherA views (half of the high matcher's data)", "PAR views (both matchers)"],
        [["Place", "uniform over the 7 Cartosat-3 scenes used", "uniform over the map's valid area"],
         ["Height", "from real flight logs, × 0.9 to 1.1", "100–3000 m, log-uniform in 3 bands"],
         ["Tilt, lens", "pitch, roll and lens from the same logs; heading random", "pitch σ 2.5°, roll σ 3°, at most 15°; focal length 154–205 px; heading random"],
         ["Ground", "camera rays cast onto 30 m terrain; kept if ≥ 97 % of pixels are valid", "flat ground, so the true placement is exact; kept if ≥ 97 % valid"],
         ["Metadata", "as logged", "logged heading off by up to ±5°, height by ±10 %, as on a real drone"],
         ["Look", "TherA, then the sensor model's vignetting and noise", "random polarity, tone, blurred patches, uneven brightness; then blur, stripes, noise"],
         ["Pairs", "fresh views", "made at every training step, half true, half wrong places up to 5 km away"]], size=21))
    for i, (f, c) in enumerate([("pan_r1.png", "map view"), ("thera_r1.png", "TherA"), ("pan_r3.png", "map view"), ("thera_r3.png", "TherA")]):
        b.append(_tile(f, 110 + i * 175, 820, cap=c))
    for i, (f, c) in enumerate([("pan_r3.png", "map view"), ("r3_0.png", "PAR"), ("r3_1.png", "PAR"), ("r3_2.png", "PAR")]):
        b.append(_tile(f, 1110 + i * 175, 820, cap=c))
    return x_foot_notes(b, "Code: pan2lwir data/satara_poses.py (TherA views), synpan_mixed.py (PAR views). Tiles: Satara map, 12 Dec.",
        "Both kinds of view start the same way: draw a drone pose over the given map, cut what its camera would see, and keep the exact true place as the label. "
        "TherA views take height, tilt and lens from real flight logs, so they match how drones actually fly; the camera is ray-cast onto the 30 metre terrain. TherA then turns the map view into a thermal-looking frame and the sensor model adds the camera's vignetting and noise. "
        "PAR views draw every number from ranges instead, over flat ground, so the true placement is exact. We also give the metadata the errors a real drone logs, so the matcher sees crops that are slightly off, as in the pipeline. Half the pairs are wrong places, near shifts and up to 5 kilometres away. "
        "IF PUSHED (do not volunteer): PAR views ignore terrain relief and building lean.")


def ft7():
    b = [x_h("Does the fine-tune fit before the test, and does it slow the Jetson?")]
    b.append(x_sub("The given map arrives before the test, and training on it inside preprocessing is allowed. Nothing changes at serving time."))
    b.append(x_head(110, 280, 820, "Training time, minutes on one A100"))
    b.append(x_bars(110, 330, 330, 380, [("high matcher", 9, "9", LIME), ("low adapter, one seed", 40, "40", LIME),
                                        ("3 low seeds on 3 GPUs", 40, "40", OLD), ("everything on one GPU", 130, "about 130", OLD)], 140, rh=52, gap=16, size=23))
    b.append(x_head(1010, 280, 800, "On the Jetson"))
    b.append(stat_box(1010, 330, 390, 250, "Work per photo", "same", "", "the LoRA is merged into LoFTR's weights; the adapter keeps its sizes"))
    b.append(stat_box(1420, 330, 390, 250, "Files that change", "2", "checkpoints", "high and low matcher; engine, thresholds and routing untouched"))
    b.append(x_boxes([("Grows with map size?", "No", "fixed steps", "views ≥ 5 km from the photos still gain, so the same steps fit a 100 km map"),
                      ("Server start-up", "13 s", "final package", "500 photos in about 6 min, 4 servers on one A100"),
                      ("Real photos needed?", "None", "", "every training view is cut from the given map")], y=680, h=215))
    return x_foot_notes(b, "Times: 12 Dec runs on PARAM, A100 80 GB. Start-up and 500-photo time: final package check, 12 Dec.",
        "The cost is small next to building the map store: about 9 minutes for the high matcher and 40 minutes per low seed, with the three seeds side by side on three GPUs, or about two hours on one. "
        "It does not grow with the map: steps are fixed, and views far from the test photos still help. On the Jetson nothing changes: the high LoRA is merged into LoFTR's weights and the low adapter keeps its sizes, so each match window does the same work. Only two checkpoint files change. "
        "IF PUSHED (do not volunteer): we did not re-time the Jetson with the new files; the claim rests on the layers and sizes being identical. "
        "The training scripts still have to run inside the organisers' preprocessing step; check their porting status before saying it is automatic. Preprocessing time is the third tie-breaker.")


FINE_MATCH += [f() for f in (ft1, ft2, ft3, ft4, ft5, ft6, ft7)]


# ------------------------------------------------------------------ BoQ vs MegaLoc agreement (12 Dec), Coarse retrieval
# Numbers: checks/boq_megaloc_corr.py on atoms-matter/ablations exp_desc_pca_bank/results/per_frame_{d1,dev2}.csv, arm "full".
def _stack(x, y, w, h, parts, total):
    o, cx = [], x
    for v, col, lab in parts:
        ww = v / total * w
        o.append(x_rect(cx, y, ww - 2, h, col))
        o.append(e_txt(cx, y + h / 2 - 15, ww, f"<b>{v}</b>", 22, "#0b0f0f" if col == LIME else "var(--text)", "text-align:center"))
        cx += ww
    return "".join(o)


def cq_boq_mega():
    b = [x_h("Why use BoQ and MegaLoc together, and not just one?")]
    b.append(x_sub("Two whole-view networks on one shared trunk. If they found the same places, one would be enough. Do they?"))
    b.append(x_head(110, 280, 800, "How alike their scores are, per photo (1 = identical, 0 = unrelated)"))
    b.append(x_bars(110, 330, 420, 330, [("confidence, BoQ vs MegaLoc · d1", 0.74, "0.74", LIME), ("confidence, BoQ vs MegaLoc · d2", 0.58, "0.58", LIME),
                                        ("right place's rank, BoQ vs MegaLoc · d1", 0.41, "0.41", OLD), ("right place's rank, BoQ vs MegaLoc · d2", 0.28, "0.28", OLD),
                                        ("right place's rank, either vs token search", 0.15, "0.10–0.15", GREY)], 1.0, rh=44, gap=14, size=21))
    b.append(x_head(1010, 280, 800, "Right place in the top 5, photos of 500"))
    for i, (s, v) in enumerate([("d1", (165, 106, 50, 179)), ("d2", (123, 132, 54, 191))]):
        y = 340 + i * 110
        b.append(e_txt(1010, y + 12, 60, f"<b>{s}</b>", 24))
        b.append(_stack(1070, y, 740, 60, [(v[0], LIME, ""), (v[1], OLD, ""), (v[2], "#7f9a59", ""), (v[3], GREY, "")], 500))
    b.append(e_txt(1070, 570, 740, "<span style='color:var(--lime)'>■</span> both &nbsp; <span style='color:#5E6F66'>■</span> BoQ only &nbsp; "
                   "<span style='color:#7f9a59'>■</span> MegaLoc only &nbsp; <span style='color:#3A4644'>■</span> neither", 21, "var(--grey)"))
    b.append(x_boxes([("Either one", "64 % / 62 %", "d1 / d2", "right place in the top 5; BoQ alone 54 % / 51 %"),
                      ("MegaLoc adds", "50 / 54", "photos, d1 / d2", "where BoQ misses the right place and MegaLoc has it"),
                      ("Token search", "≈ 0.1", "rank agreement", "nearly independent of both, so the vote gets three different opinions")], y=700, h=240))
    return x_foot_notes(b, "Submitted bank and code, A100, 500 photos per set (ablation exp_desc_pca_bank, arm full). Confidence: Pearson r of each search's z. Rank: Spearman ρ, missing = 21. Script: checks/boq_megaloc_corr.py.",
        "BoQ and MegaLoc are both whole-view place-recognition networks on the same DINOv2 trunk, so a fair question is why we keep both. "
        "Their confidence is clearly related: the correlation is 0.74 on d1 and 0.58 on d2, so they tend to be sure on the same photos. "
        "But where the right place lands agrees much less, 0.41 and 0.28. In the top 5, MegaLoc has the right place on 50 d1 photos and 54 d2 photos where BoQ does not. Either one finds it on 64 and 62 percent, against 54 and 51 for BoQ alone. "
        "Token search's ranks are nearly unrelated to both, about 0.1, which is why the vote combines all three. "
        "IF PUSHED (do not volunteer): the list that actually votes adds the two z-scores, and puts the right place in its top 5 on 61 and 55 percent, below the 64 and 62 of taking either, because adding can bury one network's hit. "
        "The confidence correlation with token search flips sign between d1 and d2, minus 0.3 and plus 0.5, so we do not read anything into it. Ranks beyond 20 are not logged. MegaLoc alone is the weakest single search.")


_i = next(i for i, (_, t) in enumerate(COARSE) if "Why BoQ + MegaLoc and CFOG" in t)
COARSE.insert(_i + 1, ("CQBM", cq_boq_mega()))
