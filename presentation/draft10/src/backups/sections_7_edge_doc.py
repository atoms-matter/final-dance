# Edge questions from the team's question doc (12 Dec). Evidence: atoms-matter/ablations exp_v2_loftr_off, exp_fp32, ref_repeat_runs
# (PARAM 821101), docs/speed_v2 and tests/check_*_v2.py of the engine.
def md_fused():
    b = [x_h("Does the fused transformer change the answers?")]
    b.append(x_sub("It rounds differently, so positions move by about a metre. The score stays the same within noise. Only this switch was changed:"))
    b.append(x_head(110, 295, 800, "Points out of 5,000"))
    b.append(x_bars(110, 350, 260, 400, [("d1, fused", 4816, "4,816", LIME), ("d1, LoFTR's own", 4804, "4,804", OLD), ("d2, fused", 4534, "4,534", LIME), ("d2, LoFTR's own", 4497, "4,497", OLD)], 5000, rh=48, gap=14, size=24))
    b.append(x_head(1010, 295, 800, "Points with it minus without it"))
    b.append(x_whisk(1010, 385, 170, 330, [("d1", 12, -26, 50, "+12 (−26 to +50)", OLD), ("d2", 37, -9, 84, "+37 (−9 to +84)", OLD), ("both", 49, -10, 108, "<b>+49 (−10 to +108)</b>", LIME)], -40, 120, rh=62, size=24))
    b.append(x_boxes([("Wrong answers", "0", "with it and without it", "971 of 1,000 photos answered both times"),
                      ("How far positions move", "0.9 m", "d1 · 1.5 m d2", "median; 1σ is at least 8 m"),
                      ("Photos whose points change", "50", "of 1,000", "31 score higher with it, 19 lower"),
                      ("Why we fuse", "139 → 122 ms", "", "per map window on the Jetson")], y=700, h=235))
    return x_foot_notes(b, "Submitted code, A100, 12 December, 120 s limit so time cannot change answers. Brackets: 95 % range. Fused: several small GPU steps of LoFTR's transformer merged into one.",
        "LoFTR's transformer layers run many small GPU steps. We merged them into a few larger ones, which saves memory traffic on the Jetson. In 16-bit arithmetic a different order rounds differently, so some matches differ and the final position moves by about a metre. We switched only this off and ran all 1,000 photos: 49 points of 10,000 in its favour, and the range includes zero, so no measurable change. No wrong answers either way. "
        "IF PUSHED (do not volunteer): on some single windows only 78.7 percent of the matches were the same as with the original layers. In a Jetson test of the 30 slowest photos, with three other changes switched on at the same time, 2 photos lost their answer; on 1,000 photos such changes go both ways. The largest single move was 84 metres on a high d2 photo. This test ran on the A100, not on the Jetson. The faster window does not make every photo faster: a photo with no match still runs until the clock, it just checks more places.")


def md_kernels():
    ok = G_("ok")
    b = [x_h("Are your GPU kernels correct, and what if one does not compile?")]
    b.append(x_sub("A kernel is a small program we wrote for the GPU. Each one is tested against the plain PyTorch version of the same step:"))
    b.append(e_table(110, 270, [560, 560, 560], ["kernel", "what was compared", "largest difference"],
        [["Token search: second scoring", "scores on random data, with ties", "0.00000075"],
         ["Edge search", "score map and list of places", "0.00001, same list"],
         ["Edge check of a match (z)", "z on 46 placements", "0.000015"],
         ["LoFTR: best-cell search", "set of matches", "same set"],
         ["LoFTR: transformer layers", "layer output in 32 bit", "0.000001"]], size=22))
    b.append(x_head(110, 590, 1700, "If a kernel does not compile at start-up"))
    xs = [110, 555, 1000, 1445]
    for i, (t, q, on) in enumerate([("compile at start-up", "before the first photo", False), ("error is caught", "and written to the log", False), ("PyTorch version runs", "for that step only", True), ("same answer rules", "same bars, same clock", False)]):
        b.append(x_rect(xs[i], 637, 365, 100, "transparent", f"border:2px solid {'var(--lime)' if on else OLD};box-sizing:border-box;"))
        b.append(e_txt(xs[i], 653, 365, f"<b>{t}</b>", 25, extra="text-align:center"))
        b.append(e_txt(xs[i], 691, 365, q, 21, "var(--grey)", "text-align:center"))
        if i < 3:
            b.append(e_txt(xs[i] + 365, 665, 80, "→", 32, "var(--grey)", "text-align:center"))
    b.append(x_boxes([("On the Jetson", "7 of 7", "kernel files compiled", "start-up log, 5 December"), ("Whole pipeline", "0 wrong", "in 1,000 photos", "d1 + d2 with all kernels on, A100")], y=775, h=185))
    return x_foot_notes(b, "Kernel tests run the same kernel source on a CPU. Transformer layers in 16 bit: see slide @@Does the fused transformer@@.",
        "We wrote GPU kernels for the slow steps. Each has a test that runs the same source next to the plain PyTorch version of the step and compares the outputs. The differences are at rounding level. The kernels are compiled when the engine starts, before the first photo. If one fails, the error is caught and logged, and that step uses the PyTorch version, so answers stay valid but the step is slower. On the Jetson all seven kernel files compiled. "
        "IF PUSHED (do not volunteer): the slower PyTorch path uses more of the 28.5 seconds, so a hard photo could run out of time and end as no match. We have not timed a full run with the kernels off on the final code. The per-kernel comparisons were run on a CPU copy, not on the GPU; the end-to-end runs are the check on the GPU. The Jetson log is from the board runs of the commit before the final one, with the same kernels: it lists five modules as ok, and the other two (best-cell search, and the first edge-search kernels) write a warning only if they fail; none was written.")


def md_repeat():
    b = [x_h("Can the same photo get a different answer on a second run?")]
    b.append(x_sub("Not on the same machine with the same input. We ran the submitted code twice on the A100, all 1,000 photos, with the 28.5 s limit:"))
    b.append(e_table(110, 290, [330, 235, 235], ["d1 + d2", "run 1", "run 2"],
        [["points, d1", "4,816", "4,816"], ["points, d2", "4,534", "4,534"], ["answered", "971", "971"], ["wrong", "0", "0"], ["slowest photo", "16.4 s", "16.3 s"]], size=26))
    b.append(x_head(1010, 290, 800, "Many things run at the same time. Why is it still the same?"))
    b.append(e_table(1010, 335, [310, 490], ["what", "why it cannot change the result"],
        [["RANSAC", "seeded from the matches themselves"], ["RANSAC on a CPU thread", "changes when it runs, not its result"],
         ["Early start of fine matching", "the vote still decides the places"], ["Stop at 322 pairs", "a fixed rule on the same count"]], size=22))
    b.append(x_boxes([("Photos with a different answer", "0", "of 1,000", "match or no match, and position"),
                      ("Largest change in position", "0.0 m", "", "where both runs answered"),
                      ("With a 120 s limit instead", "0", "answers differ", "on the A100 the clock never cut a photo short")], y=735, h=215))
    return x_foot_notes(b, "Submitted code, A100, 12 December. The two runs ran side by side, one per GPU, with the same search centres.",
        "We ran the submitted engine twice on the same 1,000 photos. Every answer is the same, match or no match, and every position. Threads change when work happens, not its result, and RANSAC's random seed is taken from the matches themselves, so the same matches give the same fit. "
        "IF PUSHED (do not volunteer): this was on the A100, where the slowest photo took 16.4 seconds, so the clock never acted. On the Jetson, 13 of 500 d1 photos ran past 26 seconds. Such a photo could get one place more or less checked on another run, and we have not run the final code twice on the Jetson. If asked why two A100 scores are in our files, 4,818 and 4,804: those came from two different test set-ups, not from repeating one run.")


_k = [i for i, t in enumerate(EDGE_BK) if "Do the speed-ups change the answers?" in t][0]
EDGE_BK[_k + 1:_k + 1] = [md_fused(), md_kernels(), md_repeat()]
