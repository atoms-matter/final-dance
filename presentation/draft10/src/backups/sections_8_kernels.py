# Edge backups on the GPU kernels themselves (12 Dec, cuda-speedups chat f8d4bec9): how they are built and run, two kernels in detail,
# the shared map transform, and where a matching window's time goes. Exec'd after sections_7 (helpers x_*, e_*, a_node, a_arrow, box,
# stat_box, slide, LIME, OLD in scope). Evidence: engine 9cd7c2d cuda_ops/*.cu + nvrtc.py + nadirx/loftr_v2.py + coarse/rankers/tokcorr_v2.py;
# Jetson bench J0100 (runs/2026-12-05_fine-kernel-opportunities); CPU tests tests/check_fine_kernels_v2.py; A100 ablations PARAM 821101.

K_BG, K_LINE, K_ON, K_ONB = "#1b2421", "#3a4644", "#22311c", "#8CC63F"


def k_node(x, y, w, h, title, sub="", on=False, size=24, sub_size=19):
    inner = f"<div><b>{title}</b>" + (f"<br><span style='font-size:{sub_size}px;color:var(--grey)'>{sub}</span>" if sub else "") + "</div>"
    return a_node(x, y, w, h, inner, col=K_ON if on else K_BG, border=K_ONB if on else K_LINE, size=size)


def k_down(x, y, h):
    return (x_rect(x - 1, y, 3, h, "var(--grey)") + f'<div style="position:absolute;left:{x - 8}px;top:{y + h - 2}px;width:0;height:0;'
            f'border-top:14px solid var(--grey);border-left:8px solid transparent;border-right:8px solid transparent"></div>')


def k_tag(x, y, t, col=LIME, size=19):
    return e_txt(x, y, 400, f'<span style="border:1.5px solid {col};color:{col};padding:2px 10px;border-radius:14px">{t}</span>', size)


# ---------------------------------------------------------------- K1: structure
def k_structure():
    b = [x_h("How are the GPU kernels built and run?")]
    b.append(x_sub("Seven source files, 45 kernels. They are compiled on the machine itself when the engine starts, so one code base runs on the Jetson and the A100."))
    ys, h = 305, 100
    steps = [(110, "Kernel source", ".cu file, C++, one per step", False), (520, "NVRTC compiles it", "for this GPU: sm_87 on the Jetson", False),
             (930, "Loaded once", "into PyTorch's CUDA context", False), (1340, "Launched from Python", "PyTorch's stream and tensors", True)]
    for i, (x, t, s, on) in enumerate(steps):
        b.append(k_node(x, ys, 360, h, t, s, on))
        if i < 3:
            b.append(a_arrow(x + 362, ys + h / 2, 46))
    b.append(e_txt(110, ys - 40, 800, "On the GPU, at start-up, before the first photo", 21, "var(--grey)"))
    # test path
    yt = 450
    b.append(k_down(290, ys + h, yt - ys - h - 4))
    b.append(k_node(110, yt, 360, 84, "Same source + cpu_shim.h", "one CPU thread per GPU thread", size=22))
    b.append(a_arrow(472, yt + 42, 46))
    b.append(k_node(520, yt, 770, 84, "C++ test build, compared with the PyTorch version of the step", "kernel tests: slide @@Are your GPU kernels correct@@", size=22))
    b.append(e_txt(1340, yt + 6, 480, "<b style='color:var(--lime)'>If compiling fails:</b> that step runs its PyTorch version; the log says so", 22))
    rows = [["geoloc_kernels.cu", "10", "edge search", "edge features (CFOG), NCC; best-cell search v1 (fallback)"],
            ["v2_cfoglean.cu", "3", "edge search", "CFOG with fewer passes over the map"],
            ["v2_cfogncc.cu", "6", "edge search", "masked NCC, in tiles over the map"],
            ["v2_tokcorr.cu", "2", "token search", "second scoring of the top places, one kernel"],
            ["v2_verifyz.cu", "1", "answer check", "z check of a match on the GPU"],
            ["v2_loftr.cu", "13", "fine matching", "fused LoFTR layers (slide @@Fused LoFTR layer@@)"],
            ["v2_cmatch.cu", "10", "fine matching", "best-cell search without a copy (slide @@Best-cell search@@)"]]
    b.append(e_table(110, 566, [330, 130, 380, 860], ["file", "kernels", "stage", "what it does"], rows, size=20))
    return x_foot_notes(b, "Engine 9cd7c2d, cuda_ops/. NVRTC: NVIDIA's run-time compiler, shipped inside PyTorch's CUDA packages. If that fails it builds PTX for an older GPU family.",
        "Our GPU code is plain CUDA C++ in seven files. We do not ship compiled binaries: when the engine starts, NVIDIA's run-time compiler, which comes with PyTorch, compiles each file for the GPU in the machine. The kernels are then called from Python on PyTorch's own tensors and stream, so no data is copied and the order of work is kept. The same source also compiles for a normal CPU with a small header, which is how each kernel is tested against the PyTorch version of the same step. "
        "IF PUSHED (do not volunteer): compiling is part of start-up, which took 30.7 seconds on the Jetson of the 10 minutes allowed; we have not timed the compile step alone. The CPU build runs one thread per GPU thread, so it checks the arithmetic, not GPU timing or memory races; the end-to-end runs on the A100 and the Jetson are the GPU check.")


# ---------------------------------------------------------------- K2: best-cell search
def k_cmatch():
    b = [x_h("Best-cell search: how does the kernel avoid the copy?")]
    b.append(x_sub("LoFTR scores every photo cell against every map cell and keeps pairs that are each other's best. At 640 × 480 the table is 4,800 × 4,800 (46 MB)."))
    # the table as a heat grid
    import random as _r
    rg = _r.Random(3)
    n, cs, X0, Y0 = 10, 26, 210, 320
    cells = []
    for i in range(n):
        for j in range(n):
            v = rg.random() ** 3 * 0.55 + (0.45 if (i, j) == (3, 6) else 0)
            col = f"rgba(140,198,63,{0.12 + v * 0.85:.2f})"
            cells.append(f'<rect x="{j * cs}" y="{i * cs}" width="{cs - 2}" height="{cs - 2}" fill="{col}"/>')
    cells.append(f'<rect x="0" y="{3 * cs - 2}" width="{n * cs - 2}" height="{cs + 2}" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="6 4"/>')
    cells.append(f'<rect x="{6 * cs - 2}" y="0" width="{cs + 2}" height="{n * cs - 2}" fill="none" stroke="#E7C873" stroke-width="2" stroke-dasharray="6 4"/>')
    cells.append(f'<rect x="{6 * cs - 2}" y="{3 * cs - 2}" width="{cs + 2}" height="{cs + 2}" fill="none" stroke="#fff" stroke-width="4"/>')
    b.append(f'<svg style="position:absolute;left:{X0}px;top:{Y0}px" width="{n * cs}" height="{n * cs}">{"".join(cells)}</svg>')
    b.append(e_txt(X0, Y0 - 44, n * cs, "map cells j →", 21, "var(--grey)", "text-align:center"))
    b.append(e_txt(X0 - 110, Y0 + n * cs / 2 - 30, 100, "photo cells i ↓", 21, "var(--grey)", "text-align:right"))
    b.append(e_txt(X0 - 100, Y0 + n * cs + 12, n * cs + 200, "<b>row i</b> and <b style='color:#E7C873'>column j</b> pick the same cell: a match", 20, extra="text-align:center"))
    # the identity
    b.append(box(620, 290, 560, 300, '<h3 style="font-size:25px;margin:0 0 14px">The trick</h3>'
                 '<p style="font-size:23px;line-height:1.45;margin:0">match score = row share × column share<br>'
                 '<b style="font-size:27px;color:var(--lime)">= exp(2s − r<sub>i</sub> − c<sub>j</sub>)</b></p>'
                 '<p style="font-size:22px;line-height:1.4;margin:14px 0 0;color:var(--grey)">r<sub>i</sub>, c<sub>j</sub>: one total per row and per column. '
                 'The best cell of row i is the largest 2s − c<sub>j</sub>: no exp, no division, no second table.</p>', d=0))
    # old vs new
    b.append(box(1220, 290, 590, 300, '<h3 style="font-size:25px;margin:0 0 14px">Before and after</h3>'
                 '<p style="font-size:22px;line-height:1.45;margin:0"><span style="color:var(--grey)">Before (our v1 kernels):</span> write the table divided by the temperature, '
                 'then a <b>transposed copy</b> for the column pass.</p>'
                 '<p style="font-size:22px;line-height:1.45;margin:12px 0 0"><span style="color:var(--lime)">After:</span> read the table in place, '
                 'with the temperature inside the kernels. Nothing as large as the table is written.</p>', d=0))
    # six kernels
    ks = [("1", "row totals", "one block per row"), ("2", "column totals", "in 16 strips of rows"), ("3", "merge strips", "one total per column"),
          ("4", "best in each row", "largest 2s − c<sub>j</sub>"), ("5", "best in each column", "largest 2s − r<sub>i</sub>"), ("6", "keep a pair", "mutual · above the bar · off border")]
    y6, w6 = 680, 262
    b.append(e_txt(110, y6 - 36, 1200, "Six small kernels, in order", 22, "var(--grey)"))
    for i, (num, t, s) in enumerate(ks):
        x = 110 + i * 290
        b.append(k_node(x, y6, w6, 100, f"<span style='color:var(--lime)'>{num}</span> · {t}", s, on=(i == 5), size=22, sub_size=18))
        if i < 5:
            b.append(a_arrow(x + w6 + 2, y6 + 50, 24))
    b.append(x_boxes([("Jetson, one 832 × 640 window", "164 → 74 ms", "", "640 × 480: 37 → 27.5 ms"),
                      ("Same matches?", "60 of 60", "tests identical", "and 100 % of matches on the Jetson bench"),
                      ("Score effect", "none", "exact", "it finds the same pairs, only faster")], y=805, h=170))
    return x_foot_notes(b, "Kernels: cuda_ops/v2_cmatch.cu. Jetson bench J0100 (5 Dec, 15 W). Tests: CPU build against a PyTorch copy of LoFTR's coarse matching, 16 and 32 bit; ties resolved the same way.",
        "This is LoFTR's last coarse step. Every cell of the photo is scored against every cell of the map, the scores are turned into shares along each row and each column, and a pair is kept when it is the best of its row and of its column. LoFTR's own code builds those shares as full tables, and our first kernels still wrote the scaled table and a transposed copy of it. We use one identity: the product of the two shares is the exponential of two times the score minus a row total and a column total. So the best cell of a row is simply the largest score minus its column total, and we never have to exponentiate or copy the table. Six small kernels read the table in place. "
        "IF PUSHED (do not volunteer): the confidence of the kept pair is still computed exactly, only for the winner; it differs from PyTorch by under one part in a million. The 46 megabytes are for 640 by 480 windows; at 832 by 640 the table is about 138 megabytes, which is why the gain is largest there.")


# ---------------------------------------------------------------- K3: fused layer
def k_fused():
    b = [x_h("Fused LoFTR layer: which steps are merged?")]
    b.append(x_sub("One of LoFTR's eight encoder layers, self-attention. Each box is one or more GPU launches; green boxes are our kernels."))
    left = [("q, k, v projections", "three matrix products"), ("feature map", "elu + 1 on q and k"), ("key–value summary", "Kᵀ V and key sums"),
            ("apply to queries", "Q × summary ÷ normaliser"), ("merge projection", ""), ("LayerNorm 1", ""), ("concat with input", ""),
            ("MLP", "two matrix products"), ("LayerNorm 2", ""), ("add input", "")]
    right = [(0, 0, "q | k | v in one product", "weights concatenated once", False), (1, 2, "la_kv kernel", "feature map + summary + key sums", True),
             (3, 3, "la_q kernel", "queries × summary ÷ normaliser", True), (4, 4, "merge projection", "cuBLAS, unchanged", False),
             (5, 6, "ln_cat kernel", "LayerNorm 1 + concat, one pass", True), (7, 7, "MLP", "cuBLAS, unchanged", False),
             (8, 9, "ln_add kernel", "LayerNorm 2 + add input", True)]
    Y, RH, G = 300, 52, 6
    b.append(e_txt(110, Y - 46, 640, "LoFTR's own layer", 24, "var(--grey)") + e_txt(1060, Y - 46, 700, "<b>Our fused layer</b>", 24, "var(--lime)"))
    for i, (t, s) in enumerate(left):
        y = Y + i * (RH + G)
        b.append(a_node(110, y, 640, RH, f"<b>{t}</b>" + (f" <span style='color:var(--grey);font-size:18px'>· {s}</span>" if s else ""), size=21))
    for a, z, t, s, on in right:
        y0, y1 = Y + a * (RH + G), Y + z * (RH + G) + RH
        b.append(a_arrow(770, (y0 + y1) / 2, 270))
        b.append(k_node(1060, y0, 560, y1 - y0, t, s, on, size=22, sub_size=18))
    b.append(box(1650, 300, 170, 574, '<p style="font-size:21px;line-height:1.4;margin:0;color:var(--grey)">Fewer GPU launches, and fewer full-size tensors written to memory and read back.<br><br>'
                 'The two large matrix products stay on NVIDIA\'s library.</p>', d=0))
    b.append(e_txt(110, 905, 1700, "<b style='color:var(--lime)'>139 → 122 ms</b> transformer per 640 × 480 window · <b style='color:var(--lime)'>239 → 210 ms</b> at 832 × 640 · "
                   "16-bit sums in another order round differently: score effect on slide @@Does the fused transformer@@", 23))
    return x_foot_notes(b, "nadirx/loftr_v2.py, cuda_ops/v2_loftr.cu (13 kernels: 16- and 32-bit versions, and a small-input version of the attention). Cross-attention layers project q alone and k | v together. Jetson bench J0100.",
        "This is one encoder layer of LoFTR's transformer, which runs eight times per window. On the left, the original: the projections, the linear attention and the two layer norms each launch separate GPU steps and write full tensors between them. On the right, ours: the three projections are one matrix product, the linear attention is two kernels, and each layer norm is fused with the step around it. The two matrix products that do most of the arithmetic stay on NVIDIA's library. Writing fewer intermediate tensors and launching fewer steps is what saves the time. "
        "IF PUSHED (do not volunteer): the fused kernels add up 16-bit numbers in a different order, so results differ at rounding level; on some single windows only 78.7 percent of the matches were the same. On 1,000 photos the score difference is plus 49 for fused, range minus 10 to plus 108. If any shape or type is unusual, the layer silently uses LoFTR's own code.")


# ---------------------------------------------------------------- K4: shared map transform
def k_fft():
    b = [x_h("Map transformed once: how is it shared?")]
    b.append(x_sub("Token search slides each photo version over the map's DINOv2 tokens: a correlation, cheapest as a product of Fourier transforms."))
    b.append(e_txt(110, 270, 1700, "<b style='font-size:30px'>C = F<sup>−1</sup>( F(map) · F(photo)<sup>*</sup> )</b> &nbsp; <span style='color:var(--grey)'>F: Fourier transform; the map's part does not depend on the photo</span>", 26))
    # before row
    yb = 360
    b.append(e_txt(110, yb, 200, "Before", 24, "var(--grey)"))
    for k in range(3):
        x = 300 + k * 230
        b.append(k_node(x, yb - 6, 200, 70, f"F(map) #{k + 1}", "", size=21))
    b.append(e_txt(990, yb + 6, 820, "… 18 times a photo: one transform of the map for every version of the photo", 23, "var(--grey)"))
    # after flow
    ya = 480
    b.append(e_txt(110, ya, 200, "<b style='color:var(--lime)'>Now</b>", 24))
    b.append(k_node(300, ya - 10, 290, 110, "Map tokens", "cut into 256-cell tiles that overlap", size=22))
    b.append(a_arrow(592, ya + 45, 40))
    b.append(k_node(640, ya - 10, 290, 110, "F(map) once", "kept in GPU memory, 16 bit", True, size=22))
    b.append(a_arrow(932, ya + 45, 40))
    b.append(k_node(980, ya - 10, 380, 110, "× F(photo) for 8 versions at a time", "one batched matrix product, 32-bit sums", True, size=22))
    b.append(a_arrow(1362, ya + 45, 40))
    b.append(k_node(1410, ya - 10, 400, 110, "F<sup>−1</sup> → score map", "peaks = candidate places", size=22))
    b.append(e_txt(300, ya + 112, 1100, "18 photo versions → 3 batches of up to 8, all on one F(map)", 21, "var(--grey)"))
    # complex product as a real matrix
    b.append(box(110, 650, 820, 140, '<p style="font-size:22px;line-height:1.45;margin:0">A complex product written as a real one: '
                 '<b>[ re −im ; im re ]</b> × [ map re ; map im ], so the GPU\'s matrix units do it in one call, with 32-bit sums.</p>', d=0))
    b.append(box(960, 650, 850, 140, '<p style="font-size:22px;line-height:1.45;margin:0">Tiles of 256 cells with an overlap the size of the photo: '
                 'each tile\'s result is cut to its valid part, so the tiles join without seams.</p>', d=0))
    b.append(x_boxes([("Token search, one photo, Jetson", "11.0 → 4.1 s", "", "the largest single gain"), ("Memory", "+2.6 GB", "", "the kept transform; peak 11.5 of 16 GB"),
                      ("Score effect", "none measured", "", "all 16-bit steps vs 32 bit: +10 of 10,000 points")], y=812, h=170))
    return x_foot_notes(b, "coarse/rankers/tokcorr_v2.py (MapFFTv2), Jetson numbers from slide @@On the Jetson Orin NX@@. 16 vs 32 bit: A100, all 1,000 d1 + d2 photos, 12 December.",
        "Token search compares the photo's DINOv2 tokens with the map's tokens at every position, for 18 versions of the photo. That sliding comparison is a correlation, which is fastest through Fourier transforms. The map's transform does not depend on the photo, so we compute it once per photo instead of once per version, keep it in GPU memory, and multiply it with eight photo versions at a time in one matrix product. This took token search from 11.0 to 4.1 seconds a photo on the Jetson, for 2.6 gigabytes of memory. "
        "IF PUSHED (do not volunteer): the kept transform is stored in bfloat16, a 16-bit format, with 32-bit sums. Our fp32 test switched this and all other 16-bit steps to 32 bit together; we did not test this one alone.")


# ---------------------------------------------------------------- K5: window time
def k_window():
    b = [x_h("Where does one matching window spend its time on the Jetson?")]
    b.append(x_sub("Fine matching runs LoFTR on up to 30 places, window by window. Time for one window, before and after the four kernel changes:"))
    X, W, vmax = 330, 900, 600
    parts = [("backbone", "#5E6F66"), ("transformer", "#7FA35A"), ("best-cell search", "#C9D98F")]
    rows = [("640 × 480, before", [102.1, 139.4, 37.3], 281.5, None), ("640 × 480, now", None, 233.0, "−17 %"),
            ("832 × 640, before", [176, 239, 164], 580.6, None), ("832 × 640, now", None, 435.9, "−25 %")]
    for i, (lab, segs, tot, gain) in enumerate(rows):
        y = 290 + i * 74 + (24 if i >= 2 else 0)
        b.append(e_txt(110, y + 10, X - 130, f"<b>{lab}</b>", 22, extra="text-align:right"))
        if segs:
            cx = X
            for (name, col), v in zip(parts, segs):
                w = v / vmax * W
                b.append(x_rect(cx, y, w - 2, 52, col) + e_txt(cx, y + 12, w, f"{v:.0f}", 20, "#101614" if col != "#5E6F66" else "#fff", "text-align:center;font-weight:600"))
                cx += w
        else:
            b.append(x_rect(X, y, tot / vmax * W, 52, LIME))
        b.append(e_txt(X + tot / vmax * W + 14, y + 10, 330, f"<b>{tot:.0f} ms</b>" + (f" &nbsp;<span style='color:var(--lime)'>{gain}</span>" if gain else ""), 23))
    for k, (name, col) in enumerate(parts):
        b.append(x_rect(X + k * 300, 618, 22, 22, col) + e_txt(X + k * 300 + 32, 614, 260, name, 21))
    b.append(e_table(110, 665, [560, 270, 300, 300, 270], ["change (each alone)", "part", "640 × 480", "832 × 640", "answers"],
        [["Best-cell search without a copy", "best-cell", "37 → 27.5", "164 → 74", "exact"],
         ["Photo side of the transformer once", "transformer", "139 → 130", "239 → 223", "exact"],
         ["Fused transformer layers", "transformer", "139 → 122", "239 → 210", "round differently"],
         ["BatchNorm folded into convolutions", "backbone", "102 → 91", "176 → 165", "round differently"]], size=21))
    b.append(e_txt(1480, 300, 340, "<b style='color:var(--lime)'>Per place: 1.22 → 1.03 s</b><br><span style='color:var(--grey);font-size:21px'>Per photo not faster: a photo with no match still runs to the clock, and checks more places (11.0 → 12.6).</span>", 24))
    return x_foot_notes(b, "Jetson Orin NX, 15 W, bench J0100 (5 Dec), medians. 'Now': all four on, measured as one total. Per place and places checked: the 30 hardest d1 photos.",
        "A matching window has three parts: the backbone that turns both images into features, the transformer that lets them look at each other, and the best-cell search. Before, at the normal 640 by 480 window the transformer was half the time; at the larger 832 by 640 window the best-cell search grew fastest, because its table grows with the square of the window. Each change is listed with its effect alone; all four together save 17 percent at 640 and 25 percent at 832. "
        "IF PUSHED (do not volunteer): on the 30 hardest photos the time per place fell 15 percent, but the photo time did not fall, because photos with no match run until the clock in both cases; they simply try more places. In that small test 2 answers were lost to rounding changes; on 1,000 photos the rounding changes net out (slide @@Does the fused transformer@@).")


_k = [i for i, t in enumerate(EDGE_BK) if "Are your GPU kernels correct, and what if one does not compile?" in t][0]
EDGE_BK[_k + 1:_k + 1] = [k_structure(), k_cmatch(), k_fused(), k_fft(), k_window()]
