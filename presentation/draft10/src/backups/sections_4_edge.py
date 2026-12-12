# Backups for the board (edge). Evidence: EDGE-ALL.md, analysis/edge_board_analysis_output.txt.

def ed1():
    b = [x_h("From 0.884 to 0.967: was that speed, or a different algorithm?")]
    b.append(e_txt(110, 208, 1700, "Both. The same 500 d1 photos on the same board, grouped by how the first run ended. Bars: points gained in the final run.", 26))
    rows = [("fallback search, past 30 s<br>23 photos", 156, "+156", LIME), ("fallback search, in time<br>12 photos", 100, "+100", OLD), ("coarse's guess judged unsafe: no match<br>11 photos", 60, "+60", OLD),
            ("coarse only, fine matching ran out of time<br>85 photos", 44, "+44", LIME), ("stopped by the flat-photo guard<br>3 photos", 30, "+30", OLD), ("already matched by fine<br>365 photos", 24, "+24", OLD)]
    for i, (l, v, t, col) in enumerate(rows):
        y = 290 + i * 74
        l1, l2 = l.split("<br>")
        b.append(e_txt(110, y + 2, 490, f'{l1}<br><span style="color:var(--grey);font-size:20px">{l2}</span>', 23, extra="text-align:right;line-height:1.2"))
        b.append(x_rect(620, y, v / 156 * 360, 54, col) + e_txt(620 + v / 156 * 360 + 12, y + 11, 90, f"<b>{t}</b>", 25))
    b.append(x_rect(620, 740, 20, 20, LIME) + e_txt(650, 734, 300, "lost to the clock", 22) + x_rect(850, 740, 20, 20, OLD) + e_txt(880, 734, 200, "other", 22))
    b.append(e_table(1130, 280, [310, 185, 185], ["same 500 photos", "first run", "final run"],
        [["median time", "24.8 s", "<b style='color:var(--lime)'>15.1 s</b>"], ["photos over 26 s", "114", "<b style='color:var(--lime)'>13</b>"], ["photos over 30 s", "24", "<b style='color:var(--lime)'>0</b>"],
         ["wrong answers", "0", "<b style='color:var(--lime)'>0</b>"], ["points", "4,420", "<b style='color:var(--lime)'>4,834</b>"]], size=25))
    b.append(x_boxes([("Gain from photos the clock had cut", "200 of 414", "points", "108 photos: past 30 s, or fine matching ran out of time"),
                      ("Photos that now score lower", "0", "of 500", "every photo kept or raised its points"),
                      ("Gain from replacing the old fallback", "256", "points on 35 photos", "the time saved now goes to places 10–30 instead; 23 of these are also clock cases")], y=785, h=195))
    b.append(e_foot("Jetson Orin NX, 15 W. First run 2 December, final run 5 December. The old fallback search was removed and the answer rules were extended in between."))
    return slide("".join(b), "We paired the first and the final board run photo by photo. 414 points were gained. 200 of them came from photos the clock had cut: 23 that went past 30 seconds in an old fallback search and 85 where fine matching ran out of time. Another 100 came from 12 photos that finished that fallback in time but without a good answer. "
        "We removed that search, and the time we saved now goes to more candidate places. The rest comes from better answer rules. No photo scores lower than before, and neither run has a wrong answer. "
        "IF PUSHED (do not volunteer): the builds also differ in rules: the fallback search was removed and the rescue steps were added, so this is not a pure speed test, and we have no points per single change on all 500 photos. The photo adapter W was also added in between; on the A100 it is worth 30 points on d1, with a range of minus 14 to plus 78. On d1 the board runs were given a search centre equal to the true position, which is easier than test day; on the A100 with the centre moved up to 5 kilometres the score is 0.964.")


def ed2():
    b = [x_h("Do the speed-ups change the answers?")]
    b.append(e_txt(110, 208, 1700, "Five are exact. Four round differently. Together, the 16-bit steps make no measurable difference to the score.", 26))
    ok, ch = "<b style='color:var(--lime)'>exact</b>", "<b style='color:#E7C873'>rounds differently</b>"
    b.append(e_table(110, 275, [620, 290, 240], ["what we rewrote", "time before → after", "result"],
        [["Map transformed once, shared by 18 photo versions", "11.0 → 4.1 s a photo", ok], ["Edge search (CFOG) with fewer passes", "6.6 → 3.9 s a photo", ch],
         ["RANSAC on a CPU thread", "−1.2 s a photo", ok], ["Token search's second scoring in one kernel", "52 → 12 ms", ok], ["BatchNorm folded into the convolution, 16 bit", "102 → 91 ms", ch],
         ["Best-cell search without a copy", "37 → 27.5 ms", ok], ["Photo side of LoFTR computed once", "139 → 130 ms", ok],
         ["Token correlation in 16 bit", "20 % faster", ch], ["LoFTR layers fused, 16 bit", "139 → 122 ms", ch]], size=23))
    b.append(stat_box(1310, 275, 500, 205, "Our 16-bit steps against 32 bit", "+10", "points of 10,000", "95 %: −56 to +75, so no measurable change"))
    b.append(stat_box(1310, 500, 500, 205, "Wrong answers", "0", "in 16 bit and in 32 bit", "1,000 photos of d1 + d2; 971 answered both times"))
    b.append(stat_box(1310, 725, 500, 225, "Everything in 32 bit", "2.6 to 3 ×", "slower", "time per photo on the A100"))
    b.append(e_foot("Times on the Jetson Orin NX. Each kernel timed alone against the same baseline, so savings do not add up. Boxes: submitted code, A100, 12 December."))
    return slide("".join(b), "Five rewrites give the same result: they reuse work or change the order. Four round differently: the edge search, where the list of places was the same in our tests, and three steps in 16-bit numbers, the folded BatchNorm, the token correlation and the fused LoFTR layers. "
        "To see whether that matters, we ran all 1,000 photos again with the arithmetic in 32 bit. 16 bit scored 10 points of 10,000 more, inside the noise, with no wrong answers either way, and 32 bit took about three times as long. "
        "IF PUSHED (do not volunteer): about half of the positions move, by a median of 1 metre on d1 and 1.7 on d2, and 45 photos change points, in both directions. The stored map data stayed in its compressed form in both runs: 16-bit tokens and 8-bit fingerprints. The test ran on the A100. There is no Jetson run of the final code with all kernels off.")


def ed3():
    b = [x_h("Why not simply use TensorRT?")]
    b.append(e_txt(110, 208, 1700, "We did try it, on the board. TensorRT compiles a network for one GPU. None of the builds we tried was both correct and faster.", 26))
    b.append(e_table(110, 280, [520, 620, 560], ["tried on the Jetson", "result", "why we did not ship it"],
        [["DINOv2 in TensorRT, first build", "features no longer match PyTorch: similarity down to <b style='color:#E98A86'>0.878</b>", "wrong features mean wrong places"],
         ["DINOv2 in TensorRT, norm layers in 32 bit", "features still wrong: similarity <b style='color:#E98A86'>0.878</b>", "wrong features mean wrong places"],
         ["LoFTR in TensorRT", "<b style='color:#E98A86'>10 points fewer</b> (296 vs 306); 13.96 s a photo against 13.88 s", "worse and no faster"],
         ["CUDA graphs", "<b style='color:#E98A86'>out of memory</b> next to the shared map transform", "the shared transform saves far more"]], size=25))
    b.append(e_txt(110, 665, 900, "Where a photo's time goes on the Jetson, median", 26))
    segs = [("token search", 4.1, LIME), ("edge search", 3.9, LIME), ("BoQ + MegaLoc", 1.3, OLD), ("fine matching", 4.4, OLD)]
    x = 110
    for n, v, c in segs:
        w = v / 13.7 * 1700
        b.append(x_rect(x, 710, w - 4, 56, c) + e_txt(x + 14, 721, w - 20, f"<b style='color:{'#10160b' if c == LIME else '#fff'}'>{v} s</b>", 25))
        b.append(e_txt(x, 772, w, n, 20, "var(--grey)"))
        x += w
    b.append(x_boxes([("Where the green steps spend their time", "sliding", "the photo over the map", "our own code, not network layers: the part we rewrote by hand"),
                      ("What we did instead", "11.0 → 4.1 s", "token search", "read the map's transform once and share it across all 18 versions of the photo")], y=815, h=165))
    b.append(e_foot("LoFTR in TensorRT: the 60 slowest d1 photos. Stage times: earlier commit, first 250 d1 photos; medians of stages, so they do not add up to the photo's median."))
    return slide("".join(b), "TensorRT is the standard answer, so we tested it on the board. The first DINOv2 build gave different features, similarity to PyTorch down to 0.878, and wrong features mean wrong places. With its 25 norm layers forced to 32 bit the features were still wrong, at the same 0.878. LoFTR in TensorRT lost 10 points, 296 against 306, and was no faster. And most of the time is not in network layers: token search and edge search slide the photo over the map, and that is our own code. "
        "Our own rewrite reads the map's transform once and cut token search from 11 to 4.1 seconds. "
        "IF PUSHED (do not volunteer): a TensorRT engine is also built for fixed input sizes and fixed weights, while our photo canvas changes size and we have two matchers. TensorRT can refit new weights, so do not lean on the weights argument. The three timings come from different builds, so compare only inside a row.")


def ed4():
    b = [x_h("Does the time hold for every photo, not just the median?")]
    b.append(e_txt(110, 208, 1700, "All 500 d1 photos on the Jetson, by height. Dot: median. Bar: up to the 95th percentile. Tick: slowest photo.", 26))
    X, W = 520, 900
    px = lambda v: X + v / 30 * W
    for t in (0, 5, 10, 15, 20, 25, 30):
        b.append(x_rect(px(t), 290, 1, 285, "#2a3432") + e_txt(px(t) - 40, 582, 80, f"{t} s", 21, "var(--grey)", "text-align:center"))
    b.append(x_rect(px(28.5) - 2, 290, 4, 285, "#E7C873") + e_txt(px(28.5) - 290, 258, 400, "we stop at 28.5 s", 21, "#E7C873", "text-align:right"))
    for i, (n, k, m, p, mx, a) in enumerate([("100–150 m", 287, 15.0, 24.6, 28.6, "272 answered, 15 no match"), ("150–300 m", 123, 15.4, 19.1, 21.6, "all answered"), ("300 m and above", 90, 15.0, 16.0, 20.8, "all answered")]):
        y = 315 + i * 90
        b.append(e_txt(110, y + 4, 380, f'<b>{n}</b> &nbsp;<span style="color:var(--grey)">{k} photos</span>', 25, extra="text-align:right"))
        b.append(x_rect(px(m), y + 10, px(p) - px(m), 26, LIME) + x_rect(px(p), y + 21, px(mx) - px(p), 3, "#9aa5a0") + x_rect(px(mx) - 1, y + 8, 3, 30, "#fff"))
        b.append(x_rect(px(m) - 12, y + 11, 24, 24, "#fff", "border-radius:50%") + e_txt(1460, y + 6, 360, a, 24))
    b.append(e_txt(110, 640, 1700, "Only the lowest flights have a tail: they see little ground, so when nothing matches the engine keeps trying more places until the clock.", 25, "var(--lime)"))
    b.append(x_boxes([("All 500 photos", "20.6 s", "95th percentile", "median 15.1, slowest 28.6"),
                      ("Are the 15 no-matches time-outs?", "13 of 15", "not matched on the A100 either", "time never runs out there: the photos are hard, not late"),
                      ("High flights on the Jetson: d2, up to 2 km", "11.1 GB", "peak memory", "all 500 photos, 27 s limit, earlier commit; the matcher above 1 km does the same work per window")], y=730, h=235))
    b.append(e_foot("Final d1 run: Jetson Orin NX 16 GB, 15 W, clocks not locked, organisers' harness."))
    return slide("".join(b), "The median hides nothing large. 95 percent of photos finish within 20.6 seconds. Above 150 metres every photo is answered and the slowest takes 21.6. The tail is at 100 to 150 metres: those photos see only a small patch of ground, and when nothing matches the engine keeps trying further places until the clock stops it. 13 of the 15 without an answer have no match on the A100 either, where time never runs out. "
        "IF PUSHED (do not volunteer): the final code was never run on the board above 1 kilometre. d2 ran on the board on an earlier commit, in five runs of 100 photos with a 27 second limit, peak 10.7 to 11.1 gigabytes. The final commit only swaps the matcher's weights above 1 kilometre, so time and memory per window should not change. We do not have the d2 board scores at hand. "
        "The d1 board run was given the true position as its search centre. Power stayed under 13 watts and the GPU under 56 degrees, on an earlier 250 photo run.")


def ed5():
    b = [x_h("What if a photo hangs, or the engine crashes mid-test?")]
    b.append(e_txt(110, 208, 1700, "Matching runs in its own process. A small supervisor holds the clock and the best answer so far, and is the only part that replies.", 26))
    n = a_node
    b.append(n(110, 320, 230, 100, "photo arrives") + a_arrow(345, 370, 60) + n(415, 300, 330, 140, "<div><b>Supervisor</b><br><span style='font-size:20px'>clock + best answer so far</span></div>", col="#22311c", border="#8CC63F", size=25))
    b.append(a_arrow(750, 345, 250) + e_txt(770, 305, 230, "photo", 21, "var(--grey)", "text-align:center"))
    b.append(x_rect(764, 396, 238, 3, "var(--grey)") + f'<div style="position:absolute;left:750px;top:389px;width:0;height:0;border-right:14px solid var(--grey);border-top:8px solid transparent;border-bottom:8px solid transparent"></div>')
    b.append(e_txt(770, 408, 230, "each accepted answer, at once", 20, "var(--grey)", "text-align:center"))
    b.append(n(1010, 300, 330, 140, "<div><b>Worker process</b><br><span style='font-size:20px'>coarse + fine matching, GPU</span></div>", size=25))
    b.append(x_rect(578, 440, 3, 50, "var(--grey)") + f'<div style="position:absolute;left:571px;top:488px;width:0;height:0;border-top:14px solid var(--grey);border-left:8px solid transparent;border-right:8px solid transparent"></div>')
    b.append(n(415, 506, 330, 76, "one reply per photo"))
    b.append(box(1400, 300, 410, 282, '<h3 style="font-size:26px;margin:0 0 12px">Nothing is carried over</h3><p style="font-size:24px;line-height:1.4;margin:0">No result from one photo is used for the next. A bad photo cannot spoil the ones after it.</p>', d=0))
    b.append(e_table(110, 605, [560, 800, 340], ["if this happens", "the supervisor", "cost"],
        [["Matching is still running at 28.5 s", "sends the best answer it already holds, or “no match”; waits at most 1.5 s for a GPU step", "usually none"],
         ["The worker crashes or runs out of memory", "restarts it; the next photo runs normally", "0 points for that photo, not −20"],
         ["The worker hangs", "kills and restarts it 10 s after its final deadline", "0 points, not −20"]], size=24))
    b.append(e_txt(110, 915, 1700, "<b style='color:var(--lime);font-size:40px'>0</b> &nbsp;late replies in 500 photos on the Jetson and 5,364 on the A100", 28))
    b.append(e_foot("Jetson: final d1 run. A100: the full benchmark of the submitted code, 26 cases. Late: after the 30 s limit. Start-up on the Jetson: 30.7 s of the 10 minutes allowed."))
    return slide("".join(b), "The matching engine and the part that talks to the organisers' harness are separate processes. The worker sends each accepted answer to the supervisor the moment it has one. At 28.5 seconds the supervisor replies with the best answer it holds, or no match. If the worker crashes or runs out of memory, that one photo scores zero and the worker is restarted. If it hangs, it is killed and restarted. Nothing is remembered between photos. "
        "Across 500 photos on the board and 5,364 on the A100 no reply was late. "
        "IF PUSHED (do not volunteer): no crash or hang happened in those runs, so the restart path is checked in code and not by a real failure on the board. If a worker is still busy when the next photo arrives, the supervisor waits for it, and that next photo can lose time or get no answer. An answer that was already sent can only be withdrawn if time remains.")


EDGE_BK += [ed1(), ed2(), ed3(), ed4(), ed5()]
