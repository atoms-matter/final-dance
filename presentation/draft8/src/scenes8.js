  // ===================================================================== draft 8 scenes
  const colHead = (c, n, a, b, x, y, t, d) => { const f = O(t, d, .45); tx(c, n, x, y, { z: 30, m: 1, col: C.k, a: f }); tx(c, a, x, y + 52, { z: 50, w: 800, a: f, dy: (1 - f) * 20 }); if (b) tx(c, b, x, y + 100, { z: 28, col: C.g, a: f }); };
  const wrapTx = (c, s, x, y, w, o = {}) => { c.font = `${o.w || 400} ${o.z || 28}px Archivo`; const out = []; s.split(" ").forEach(wd => { const l = out.length ? out[out.length - 1] + " " + wd : wd; if (out.length && c.measureText(l).width > w) out.push(wd); else out[out.length ? out.length - 1 : 0] = l; }); out.forEach((l, i) => tx(c, l, x, y + i * (o.lh || (o.z || 28) * 1.28), o)); return out.length; };
  const trainBox = (c, x, y, w, h, head, lines, f) => { box(c, x, y, w, h, { f, fill: "rgba(140,198,63,.07)", st: "#3F5226" }); if (f <= .05) return; tx(c, head, x + 22, y + 34, { z: 22, m: 1, col: C.k, a: f }); let yy = y + 78; lines.forEach(([s, col]) => { yy += wrapTx(c, s, x + 22, yy, w - 44, { z: 27, col: col || C.t, a: f }) * 35 + 10; }); };

  // ----- coarse retrieval, three rankers side by side (no heading)
  S.rank3 = (c, t) => {
    const X = [110, 700, 1290], W = 520;
    // column 1: token search
    colHead(c, "01", "Token search", "DINOv2 patches", X[0], 150, t, .1);
    const tp = [X[0], 330]; pic(c, im.th, tp[0], tp[1], 150, 150, E(t, .3));
    for (let i = 0; i < 16; i++) { const on = i === ((t * 4) | 0) % 16; if (on && t > .6) { c.strokeStyle = C.k; c.lineWidth = 3; c.strokeRect(tp[0] + (i % 4) * 37.5, tp[1] + (i / 4 | 0) * 37.5, 37.5, 37.5); } }
    arrow(c, [tp[0] + 160, tp[1] + 75], [tp[0] + 200, tp[1] + 75], E(t, .6, .3), C.k, 3);
    for (let i = 0; i < 12; i++) { const f = B(t, .7 + i * .04, .35), x = X[0] + 214 + i * 25, y = tp[1] + 30; if (f <= 0) continue; c.globalAlpha = cl(f); if (i < 8) { c.fillStyle = "#39454A"; c.fillRect(x, y, 19, 90); } else if (i === 8) { c.fillStyle = C.k; c.fillRect(x, y, 19, 90); } else { c.strokeStyle = "#39454A"; c.setLineDash([4, 4]); c.lineWidth = 2; c.strokeRect(x, y, 19, 90); c.setLineDash([]); } c.globalAlpha = 1; }
    tx(c, "layer 9", X[0] + 214 + 8 * 25 + 10, tp[1] + 142, { z: 22, m: 1, col: C.k, al: "center", a: E(t, 1.2) });
    const wf = B(t, 1.3, .5); box(c, X[0] + 206, tp[1] + 6, 214, 22, { f: wf, fill: "rgba(140,198,63,.25)", st: C.k, lw: 2 }); tx(c, "+ W adapter", X[0] + 313, tp[1] + 18, { z: 18, m: 1, al: "center", col: C.k, a: wf });
    up(c, "Patches slide over the stored map;", X[0], 545, t, 1.6, { z: 28 }); up(c, "the best overlaps become places.", X[0], 581, t, 1.7, { z: 28, col: C.g });
    trainBox(c, X[0], 630, W, 250, "FINE-TUNED · ADAPTER W", [["A small LoRA adapter on the photo side only, merged into the weights at load: free at run time."], ["Trained on HyTES + Thermal-UAV to lift the true place and push look-alikes down.", C.g]], B(t, 2, .5));
    // column 2: BoQ + MegaLoc
    colHead(c, "02", "BoQ + MegaLoc", "one vector per view", X[1], 150, t, .45);
    const vp = [X[1], 330]; pic(c, im.th, vp[0], vp[1], 110, 110, E(t, .7));
    arrow(c, [vp[0] + 118, vp[1] + 55], [vp[0] + 150, vp[1] + 55], E(t, .9, .3), C.k, 3);
    const tf = B(t, 1, .4); box(c, vp[0] + 156, vp[1] + 10, 120, 90, { f: tf, st: C.l }); tx(c, "DINOv2", vp[0] + 216, vp[1] + 42, { z: 22, w: 700, al: "center", a: tf }); tx(c, "shared", vp[0] + 216, vp[1] + 70, { z: 19, col: C.g, al: "center", a: tf });
    [["BoQ", -28], ["MegaLoc", 52]].forEach(([n, dy], i) => { const f = E(t, 1.2 + i * .15, .4); ln(c, [[vp[0] + 280, vp[1] + 55], [vp[0] + 312, vp[1] + 55 + dy * .9]], f, C.l, 2); tx(c, n, vp[0] + 318, vp[1] + 55 + dy * .9, { z: 22, w: 700, a: f }); });
    const v0 = Array.from({ length: 14 }, (_, i) => .25 + .75 * Math.abs(Math.sin(i * 2.3 + 1)));
    v0.forEach((b, i) => { const f = cl((t - 1.5) * 3 - i * .1); c.fillStyle = C.k; c.fillRect(vp[0] + 420 + i * 7, vp[1] + 100 - 80 * b * f, 5, 80 * b * f); });
    for (let i = 0; i < 8; i++) { const x = X[1] + (i % 4) * 130, y = 470 + (i / 4 | 0) * 70, f = B(t, 1.7 + i * .05, .4), best = i === 5, lit = t > 2.6 && best; if (f <= 0) continue; c.globalAlpha = cl(f) * (t > 2.6 && !best ? .4 : 1); c.drawImage(im.near, 300 + i * 150, 300 + (i % 3) * 200, 300, 160, x, y, 112, 52); if (lit) { c.strokeStyle = C.k; c.lineWidth = 4; c.strokeRect(x - 2, y - 2, 116, 56); } c.globalAlpha = 1; }
    up(c, "Nearest map windows rank first.", X[1], 620, t, 2.7, { z: 26, col: C.g });
    trainBox(c, X[1], 650, W, 230, "FINE-TUNED · PHOTO SIDE", [["Map bank kept as released; only the photo side learns, with small LoRA adapters."], ["Contrastive: a photo pulled to its own map window, pushed from the rest.", C.g]], B(t, 2.4, .5));
    // column 3: CFOG, three options
    colHead(c, "03", "CFOG edges", "three lists", X[2], 150, t, .8);
    const ep = [X[2], 330]; pic(c, im.cfp, ep[0], ep[1], 110, 110, E(t, 1));
    c.save(); c.translate(ep[0] + 175, ep[1] + 55); for (let i = 0; i < 9; i++) { const a = -i * Math.PI / 9, on = i === ((t * 5) | 0) % 9; ln(c, [[-44 * Math.cos(a), -44 * Math.sin(a)], [44 * Math.cos(a), 44 * Math.sin(a)]], E(t, 1.1 + i * .03, .3), on ? C.k : "rgba(140,198,63,.4)", on ? 5 : 3); } c.restore();
    tx(c, "9 edge directions,", ep[0] + 250, ep[1] + 38, { z: 26, a: E(t, 1.3) }); tx(c, "sign ignored", ep[0] + 250, ep[1] + 72, { z: 26, col: C.g, a: E(t, 1.3) });
    [["CFOG fine", "at the photo’s own scale", 0], ["CFOG coarse", "twice as coarse, for slack", 1], ["Structural", "also keeps edge strength", 2]].forEach(([a, b, i]) => { const y = 470 + i * 58, f = B(t, 1.5 + i * .2, .4); box(c, X[2], y, W, 50, { f, st: C.l }); al(c, f, () => { c.save(); c.translate(X[2] + 30, y + 25); [0, 1, 2].forEach(k => { const w = i === 2 ? 2 + k * 2 : 3; ln(c, [[-14 + k * 10, 12], [-4 + k * 10, -12]], 1, C.k, w); }); c.restore(); tx(c, a, X[2] + 70, y + 26, { z: 26, w: 700 }); tx(c, b, X[2] + 250, y + 26, { z: 22, col: C.g }); }); });
    trainBox(c, X[2], 650, W, 230, "NO TRAINING", [["A hand-built descriptor: edge direction, not brightness, so heat that flips dark and bright still matches."], ["Correlated over the whole 5 km disc.", C.g]], B(t, 2.8, .5));
    // footer: query correction
    const qf = E(t, 3.2, .6); al(c, qf, () => { c.fillStyle = "rgba(15,19,20,.9)"; c.fillRect(110, 910, 1700, 70); c.fillStyle = C.k; c.fillRect(110, 910, 5, 70); });
    if (qf > 0) { c.save(); c.translate(160, 945); c.rotate(-.6 * (1 - E(t, 3.4, 1))); c.globalAlpha = qf; c.drawImage(im.th, -24, -24, 48, 48); c.restore(); ln(c, [[1780, 962], [1780, 928]], qf, C.k, 4); ln(c, [[1771, 938], [1780, 926], [1789, 938]], qf, C.k, 4); }
    tx(c, "Before any search:", 205, 945, { z: 28, w: 750, col: C.k, a: qf }); tx(c, "the photo is made to look straight down (tilt from its metadata removed), turned to true north (compass + magnetic declination) and scaled to the map.", 450, 945, { z: 25, a: qf });
  };

  // ----- candidate selection: vote + z, then the diagonal looks
  S.cand = (c, t) => {
    // left top: weighted reciprocal-rank vote
    tx(c, "Weighted rank vote", 110, 320, { z: 38, w: 800, a: O(t, .2) });
    const fb = B(t, .4, .5); box(c, 110, 352, 440, 76, { f: fb, st: C.k, fill: "rgba(140,198,63,.08)" }); tx(c, "V(p) = Σ w / (60 + r)", 330, 392, { z: 34, w: 700, al: "center", a: fb });
    const L = [["Tokens", 2, 1], ["BoQ + MegaLoc", 2, 3], ["CFOG fine", 1, 2], ["CFOG coarse", 1, 1], ["Structural", 1, 5]];
    let acc = 0; L.forEach(([n, w, r], i) => { const y = 462 + i * 44, f = O(t, .6 + i * .12, .4); tx(c, n, 110, y, { z: 24, a: f }); for (let k = 0; k < w; k++) { c.fillStyle = C.k; c.globalAlpha = f; c.fillRect(310 + k * 26, y - 10, 20, 20); c.globalAlpha = 1; } tx(c, `rank ${r}`, 380, y, { z: 22, m: 1, col: C.g, a: f }); const v = w / (60 + r), g = E(t, 1.5 + i * .18, .4); c.fillStyle = rgba(C.k, .9); c.fillRect(600 + acc * 3800 * 1, 452 + 0, v * 3800 * g, 30); if (g > 0) { c.strokeStyle = C.bg; c.lineWidth = 2; c.strokeRect(600 + acc * 3800, 452, v * 3800 * g, 30); } acc += v * g; });
    tx(c, "place p’s score", 600, 506, { z: 22, col: C.g, a: E(t, 1.6) });
    up(c, "Weight w per list · r = rank in that list", 600, 556, t, 2.2, { z: 22, col: C.g });
    up(c, "Entries closer than ρ = max(128 m, 8σ) count as one place", 600, 590, t, 2.3, { z: 22, col: C.g });
    // left bottom: z
    tx(c, "How far #1 stands out: z", 110, 712, { z: 38, w: 800, a: O(t, 2.4) });
    const hx = 110, hy = 900, hw = 560; ln(c, [[hx, hy], [hx + hw, hy]], E(t, 2.5, .5), C.g, 2);
    for (let i = 0; i < 26; i++) { const x = hx + 10 + i * 13, h = 120 * Math.exp(-Math.pow((i - 11) / 5.5, 2)) * E(t, 2.6 + i * .02, .4); c.fillStyle = "#5E6F66"; c.fillRect(x, hy - h, 10, h); }
    const sp = E(t, 3.2, .6); c.fillStyle = C.k; c.fillRect(hx + 500, hy - 150 * sp, 12, 150 * sp); if (t > 3.6 && t < 40) ring(c, hx + 506, hy - 150, 10 + pulse(t) * 26, rgba(C.k, 1 - pulse(t)), 3);
    tx(c, "200 best places", hx + 160, hy + 26, { z: 22, col: C.g, al: "center", a: E(t, 2.8) }); tx(c, "#1", hx + 506, hy + 26, { z: 22, w: 700, col: C.k, al: "center", a: sp });
    const gz = B(t, 3.8, .5); box(c, 700, 760, 250, 64, { f: gz, st: C.k }); tx(c, "z = (s − μ) / σ", 825, 793, { z: 26, w: 700, al: "center", a: gz });
    up(c, "z ≥ 6.1: trust #1", 700, 860, t, 4.1, { z: 26, w: 700, col: C.k }); up(c, "else: the vote’s list", 700, 896, t, 4.3, { z: 26, col: C.g });
    // divider
    ln(c, [[1000, 310], [1000, 960]], E(t, .3, .8), C.l, 2);
    // right: diagonal looks
    tx(c, "Diagonal looks", 1060, 320, { z: 38, w: 800, a: O(t, 1) });
    up(c, "If #1 is a little off, the photo sits at its crop’s edge.", 1060, 362, t, 1.2, { z: 24, col: C.g });
    const mx = 1060, my = 395, ms = 400; cover(c, im.near, mx, my, ms, ms, E(t, 1.2) * .55, 500, 500, 1048, 1048);
    const cx0 = mx + ms / 2, cy0 = my + ms / 2, cs = 150, d = 75; const tr = [cx0 + 62, cy0 - 58];
    c.strokeStyle = C.t; c.lineWidth = 4; const f1 = E(t, 1.5, .4); c.globalAlpha = f1; c.strokeRect(cx0 - cs / 2, cy0 - cs / 2, cs, cs); c.globalAlpha = 1; tx(c, "#1", cx0 - cs / 2 + 8, cy0 - cs / 2 + 18, { z: 22, w: 700, a: f1 });
    const tf2 = B(t, 1.9); dot(c, ...tr, 9 * tf2, C.t); ring(c, ...tr, 9 * tf2, C.bg, 2); tx(c, "truth", tr[0] + 14, tr[1] - 16, { z: 22, w: 700, a: tf2 });
    [[1, -1], [-1, -1], [1, 1], [-1, 1]].forEach(([sx, sy], i) => { const f = B(t, 2.4 + i * .2, .45), x = cx0 + sx * d, y = cy0 + sy * d, hit = i === 0; if (f <= 0) return; c.save(); c.globalAlpha = cl(f); c.strokeStyle = hit && t > 3.4 ? C.k : "rgba(140,198,63,.7)"; c.lineWidth = hit && t > 3.4 ? 5 : 3; c.setLineDash(hit && t > 3.4 ? [] : [10, 8]); c.strokeRect(x - cs / 2, y - cs / 2, cs, cs); c.restore(); arrow(c, [cx0 + sx * 10, cy0 + sy * 10], [cx0 + sx * (d - 12), cy0 + sy * (d - 12)], E(t, 2.3 + i * .2, .35), C.k, 2); });
    if (t > 3.4) tick(c, cx0 + d + cs / 2 - 22, cy0 - d - cs / 2 + 22, E(t, 3.4, .4));
    tx(c, "four crops, 160 m along the diagonals", mx, my + ms + 30, { z: 22, col: C.g, a: E(t, 2.6) });
    // small graph: points gained by adding the looks (older pipeline tests)
    const gx = 1500, gy = 790, gW = 300, gH = 330; tx(c, "Points gained", gx, 410, { z: 26, w: 700, a: E(t, 3.6) }); tx(c, "with the looks", gx, 442, { z: 22, col: C.g, a: E(t, 3.6) });
    ln(c, [[gx, gy - gH + 60], [gx, gy], [gx + gW, gy]], E(t, 3.7, .5), C.g, 2);
    [["dev2", 48], ["dev2, noisy pose", 78], ["dev2, truth moved", 30], ["d1", 63]].forEach(([n, v], i) => { const h = v / 80 * (gH - 80) * E(t, 3.9 + i * .15, .5), x = gx + 14 + i * 72; c.fillStyle = i === 1 ? C.k : "#7FA34E"; c.fillRect(x, gy - h, 52, h); c.save(); c.translate(x + 30, gy + 14); c.rotate(-Math.PI / 4); tx(c, n, 0, 0, { z: 18, col: C.g, al: "right", a: E(t, 4) }); c.restore(); });
    up(c, "No new wrong answers", 1060, 905, t, 4.6, { z: 30, w: 750, col: C.k }); up(c, "Earlier pipeline, paired tests", 1060, 942, t, 4.7, { z: 22, col: C.g });
  };

  // ----- LoFTR choice and training, one picture
  S.fine1 = (c, t) => {
    const X0 = 170, Y0 = 860, X1 = 1000, lx = v => X0 + (Math.log(v) - Math.log(14)) / (Math.log(66) - Math.log(14)) * (X1 - X0), ly = v => Y0 - (v - 2) / 7.4 * 500;
    ln(c, [[X0, 340], [X0, Y0], [X1, Y0]], E(t, .2, .6), C.g, 3); tx(c, "points per pair, out of 10", X0 + 14, 336, { z: 24, col: C.g, a: E(t, .4) }); tx(c, "slower →", X1, Y0 + 32, { z: 24, col: C.g, a: E(t, .4), al: "right" }); tx(c, "← faster", X0, Y0 + 32, { z: 24, col: C.g, a: E(t, .4) });
    [["XoFTR", 48, 2.67], ["EDM", 17, 3.15], ["ALIKED + LightGlue", 38, 3.45], ["ELoFTR", 58, 3.7]].forEach(([n, a, b], i) => { const f = B(t, .6 + i * .15); dot(c, lx(a), ly(b), 10 * f, "#5E6F66"); tx(c, n, lx(a) + (a > 50 ? -14 : 18), ly(b) + (a > 50 ? -26 : 0), { z: 22, col: C.g, a: f, al: a > 50 ? "right" : "left" }); });
    const P = [["Public MINIMA-LoFTR", 29, 4.64], ["Thermal-SAT base", 28, 6.87], ["Our two matchers", 20, 8.73]].map(([n, a, b]) => [n, lx(a), ly(b)]);
    P.forEach(([n, x, y], i) => { const d = 1.4 + i * .9, f = B(t, d); if (i) { const p0 = [P[i - 1][1], P[i - 1][2]], q = [mix(p0[0], x, .86), mix(p0[1], y, .86)]; arrow(c, [p0[0], p0[1] - 20], q, E(t, d - .45, .45), C.k, 4); } dot(c, x, y, (i === 2 ? 18 : 13) * f, i === 2 ? C.k : C.t); tx(c, n, x + 30, y, { z: i === 2 ? 34 : 28, w: 750, a: f, col: i === 2 ? C.k : C.t }); });
    // lineage
    const R = 1100, nodes = [["Public MINIMA-LoFTR", "matches heat to map out of the box", 330, 1.4, ""], ["Thermal-SAT base", "coarse transformer retrained on real drone heat (Thermal-UAV); backbone kept", 490, 2.3, "on"]];
    nodes.forEach(([a, b, y, d, on], i) => { const f = B(t, d, .5); box(c, R, y, 710, 120, { f, st: on ? C.k : C.l, lw: on ? 3 : 2, fill: on ? "rgba(140,198,63,.08)" : C.p }); al(c, f, () => { tx(c, a, R + 26, y + 38, { z: 34, w: 800, col: on ? C.k : C.t }); wrapTx(c, b, R + 26, y + 80, 660, { z: 24, col: C.g }); }); if (i) { arrow(c, [R + 60, y - 38], [R + 60, y - 4], E(t, d - .3, .3), C.k, 4); flow(c, [[R + 60, y - 38], [R + 60, y - 4]], t, 5, C.k, 1.2); } });
    const br = [["below 1 km", "Low-altitude adapter", "frozen base + a small trained block", R], ["1 km and above", "High-altitude backbone-FT", "upper backbone layers retrained too", R + 365]];
    br.forEach(([h, a, b, x], i) => { const y = 690, d = 3.2 + i * .3, f = B(t, d, .5); const p = [[R + 60, 612], [R + 60, 650], [x + 172, 650], [x + 172, y - 4]]; ln(c, p, E(t, d - .4, .5), C.k, 4); arrow(c, [x + 172, 660], [x + 172, y - 4], E(t, d - .1, .2), C.k, 4); flow(c, p, t, 5.4 + i * .4, C.k, 1.6); box(c, x, y, 345, 170, { f, st: C.k, lw: 3 }); al(c, f, () => { tx(c, h, x + 22, y + 32, { z: 22, m: 1, col: C.k }); tx(c, a, x + 22, y + 74, { z: 27, w: 800 }); wrapTx(c, b, x + 22, y + 114, 300, { z: 22, col: C.g }); }); });
    up(c, "Held-out thermal–satellite pairs, matcher tested on its own.", 110, 960, t, 4, { z: 24, col: C.g });
  };

  // ----- two matchers by height, then RANSAC on the real window
  S.fine2 = (c, t) => {
    // altitude rail
    const rx = 150, ry0 = 900, ry1 = 330, ky = h => ry0 - h / 3000 * (ry0 - ry1); ln(c, [[rx, ry0], [rx, ry1]], E(t, .2, .6), C.g, 3); [0, 1000, 2000, 3000].forEach(h => tx(c, h ? h / 1000 + " km" : "0", rx - 14, ky(h), { z: 22, m: 1, col: h === 1000 ? C.k : C.g, al: "right", a: E(t, .4) }));
    ln(c, [[rx, ky(1000)], [960, ky(1000)]], E(t, .6, .6), C.k, 2, [10, 9]);
    const alt = t < 40 ? 1500 + 1300 * Math.sin(Math.max(0, t - 3.6) * .7 - Math.PI / 2) * (t > 3.6 ? 1 : 0) + (t > 3.6 ? 0 : -1000) : 2400, hi = alt >= 1000; al(c, E(t, 1.2), () => drone(c, rx, ky(cl(alt, 120, 2900)), .5, 0, C.t, t));
    const rows = [["High-altitude backbone-FT", "1 km and above", [["Backbone", "lower layers", ""], ["Backbone", "upper layers", "t"], ["Transformer", "", "t"]], "Thermal–satellite pairs at 1–3 km. From high up the ground looks different, so the backbone relearns too.", 360, true], ["Low-altitude adapter", "below 1 km", [["Backbone", "frozen", ""], ["Adapter", "small block", "t"], ["Transformer", "frozen", ""]], "HyTES + Thermal-UAV below 1 km. Close up, a small correction on the frozen base is enough.", 660, false]];
    rows.forEach(([a, b, bl, d, y, isHi], i) => { const f = O(t, .8 + i * .8), act = t > 3.6 && t < 40 && hi === isHi; tx(c, a, 230, y, { z: 36, w: 800, a: f, col: act ? C.k : C.t }); tx(c, b, 230 + (isHi ? 470 : 360), y + 2, { z: 24, col: C.g, a: f }); bl.forEach(([n, s, st], j) => block(c, 230 + j * 245, y + 36, 225, 90, n, st === "t" ? "train" : "", B(t, 1 + i * .8 + j * .12, .45), s || (st ? "trained" : ""))); al(c, f, () => wrapTx(c, d, 230, y + 160, 720, { z: 24, col: C.g })); if (act) { c.strokeStyle = rgba(C.k, .5); c.lineWidth = 2; c.strokeRect(218, y - 30, 750, 250); } });
    // divider
    ln(c, [[1010, 310], [1010, 960]], E(t, .4, .8), C.l, 2);
    // RANSAC on the real window
    const w = wins[2], x1 = 1060, y = 340, k1 = 330 / 409, x2 = 1440, k2 = 370 / 640, rs = E(t, 2.6, .9), b0 = w.x, b1 = w.y;
    tx(c, "RANSAC: keep what agrees", 1060, 312, { z: 34, w: 800, a: O(t, .9) });
    cover(c, im.th, x1, y, 404 * k1, 330, E(t, 1) * .8); cover(c, im.crop, x2, y, 370, 480 * k2, E(t, 1.1) * .75, b0, b1, 640, 480);
    const pts = w.p.filter((p, i) => p[4] || i % 2 === 0);
    pts.forEach((p, i) => { const f = cl((t - 1.4 - (i % 60) / 60 * .8) * 4); if (f <= 0) return; const ok = p[4], a = ok ? mix(.25, .8, rs) : (1 - rs) * .35; if (a < .01) return; const A = [x1 + (p[0] + 4) * k1, y + (p[1] + 4) * k1], Bq = [x2 + (p[2] - b0 + 4) * k2, y + (p[3] - b1 + 4) * k2]; if (i % 3 === 0) ln(c, [A, Bq], f, ok && rs > .5 ? rgba(C.k, a * .6) : `rgba(238,242,238,${a * .5})`, 1.2); dot(c, ...A, 2.6, ok && rs > .5 ? C.k : C.t); dot(c, ...Bq, 2.6, ok && rs > .5 ? C.k : C.t); });
    const steps = [["1", "All mutual best pairs", "right and wrong mixed", 1.4], ["2", "Fit one placement", "the homography most pairs agree with", 2.6], ["3", "Count the agreeing pairs", "enough → accept · very many → stop early", 3.6]];
    steps.forEach(([n, a, b, d], i) => { const yy = 730 + i * 78, f = O(t, d); tx(c, n, 1060, yy, { z: 40, w: 800, col: C.k, a: f }); tx(c, a, 1110, yy - 12, { z: 28, w: 750, a: f }); tx(c, b, 1110, yy + 20, { z: 22, col: C.g, a: f }); });
  };

  // ----- answer correction: geometry, the two tilts, the blend, and what it buys
  S.corr = (c, t) => {
    // geometry (left)
    const gy = 760, D = [300, 360], G = [600, gy], P = [300, gy]; ln(c, [[110, gy], [700, gy]], E(t, .2, .6), C.g, 3); drone(c, ...D, .9, -.2 * E(t, .4, .6), C.t, t);
    ln(c, [[D[0] + 10, D[1] + 18], G], E(t, .7, .6), C.t, 3); const g = B(t, 1.1); dot(c, ...G, 11 * g, C.t); tx(c, "G", G[0], gy + 38, { z: 34, w: 800, a: g, al: "center" }); tx(c, "where the camera looked", G[0] - 40, gy - 34, { z: 20, col: C.g, a: g, al: "center" });
    ln(c, [[D[0], D[1] + 24], P], E(t, 1.5, .6), C.g, 3, [10, 10]); tx(c, "h", D[0] - 30, 560, { z: 40, w: 700, a: E(t, 1.8) }); c.save(); c.strokeStyle = C.k; c.lineWidth = 4; c.beginPath(); c.arc(D[0], D[1] + 18, 110, Math.PI / 2, Math.PI / 2 - .79 * E(t, 2, .5), true); c.stroke(); c.restore(); tx(c, "θ", D[0] + 52, D[1] + 150, { z: 38, w: 700, col: C.k, a: E(t, 2.2) });
    arrow(c, [G[0] - 16, gy], [P[0] + 16, gy], E(t, 2.6, .7), C.k, 7); const p = B(t, 3.1); dot(c, ...P, 14 * p, C.k); tx(c, "drone", P[0], gy + 38, { z: 30, w: 800, col: C.k, a: p, al: "center" });
    const fb = B(t, 3.3); box(c, 110, 840, 600, 86, { f: fb, st: C.k, lw: 3 }); tx(c, "drone = G − h · tan θ", 410, 884, { z: 38, w: 800, al: "center", a: fb });
    up(c, "h: height above ground, from the terrain map", 110, 960, t, 3.5, { z: 22, col: C.g });
    // the two tilts and the blend (top right)
    const cx = [780, 1130, 1480], cw = 330, cy = 300, ch = 330;
    const cards = [["01 · METADATA", "IMU tilt", "Pitch and roll logged with every photo. Good to about a degree.", 3.4], ["02 · FROM THE MATCH", "PnP tilt", "Matched points placed on 3D terrain; solve the camera angle that best fits them.", 4], ["03 · BLEND", "Weigh both", "The surer one counts for more; ignore PnP if it is > 3° from the IMU.", 4.8]];
    cards.forEach(([k, a, b, d], i) => { const f = B(t, d, .5); box(c, cx[i], cy, cw, ch, { f, st: i === 2 ? C.k : C.l, lw: i === 2 ? 3 : 2 }); if (f < .05) return; al(c, f, () => { tx(c, k, cx[i] + 20, cy + 30, { z: 18, m: 1, col: C.k }); tx(c, a, cx[i] + 20, cy + 70, { z: 32, w: 800 }); wrapTx(c, b, cx[i] + 20, cy + 112, cw - 40, { z: 21, col: C.g }); }); });
    // card visuals
    const vy = cy + 250;
    al(c, E(t, 3.7), () => { c.save(); c.translate(cx[0] + 165, vy); c.rotate(.14 * Math.sin(t * 1.4)); drone(c, 0, 0, .55, 0, C.t, t); c.restore(); ln(c, [[cx[0] + 165, vy + 14], [cx[0] + 165, vy + 60]], 1, C.g, 2, [5, 5]); });
    al(c, E(t, 4.3), () => { const bx = cx[1] + 40, by = vy + 50; ln(c, Array.from({ length: 13 }, (_, i) => [bx + i * 21, by - 18 * Math.sin(i * .7) - 6]), 1, C.g, 2); const cam = [cx[1] + 165, vy - 46]; dot(c, ...cam, 9, C.t); for (let i = 0; i < 7; i++) { const q = [bx + 10 + i * 40, by - 18 * Math.sin((10 + i * 40) / 21 * .7) - 6], f = E(t, 4.5 + i * .1, .3); ln(c, [cam, q], f, rgba(C.k, .7), 1.5); dot(c, ...q, 4 * f, C.k); } });
    al(c, E(t, 5.1), () => { const sx = cx[2] + 30, sw = 270, wv = .5 + .35 * Math.sin(Math.max(0, t - 5.4) * 1.2); ln(c, [[sx, vy + 20], [sx + sw, vy + 20]], 1, C.l, 6); dot(c, sx + sw * wv, vy + 20, 13, C.k); tx(c, "IMU", sx, vy - 10, { z: 20, col: C.g }); tx(c, "PnP", sx + sw, vy - 10, { z: 20, col: C.g, al: "right" }); });
    const ff = E(t, 5.4, .5); tx(c, "θ = (1 − w) θ", 1480, cy + ch + 40, { z: 1, a: 0 });
    // result chart (bottom right)
    tx(c, "dev2, typical error by camera tilt", 780, 690, { z: 28, w: 750, a: O(t, 5.6) });
    const lgd = [["photo centre", "#5E6F66"], ["+ IMU step back", "#9FB0A8"], ["+ blend", C.k]]; lgd.forEach(([n, col], i) => { const f = O(t, 5.7); c.fillStyle = col; c.globalAlpha = f; c.fillRect(1250 + i * 190, 678, 18, 18); c.globalAlpha = 1; tx(c, n, 1276 + i * 190, 688, { z: 20, col: C.g, a: f }); });
    const bands = [["0–5°", [61.2, 13, 7.2]], ["5–10°", [46.2, 8.4, 6.4]], ["10–15°", [147.1, 14.6, 8.4]], ["≥ 15°", [149.7, 16.4, 12.5]]], base = 940, top = 730, lg = v => (Math.log10(v) - Math.log10(3)) / (Math.log10(200) - Math.log10(3)) * (base - top);
    ln(c, [[780, base], [1810, base]], E(t, 5.6, .4), C.g, 2);
    bands.forEach(([n, vs], i) => { const x0 = 800 + i * 255; vs.forEach((v, j) => { const h = lg(v) * E(t, 5.9 + i * .12 + j * .3, .5); c.fillStyle = ["#5E6F66", "#9FB0A8", C.k][j]; c.fillRect(x0 + j * 62, base - h, 50, h); }); tx(c, n, x0 + 90, base + 24, { z: 22, col: C.g, al: "center", a: E(t, 5.8) }); });
    const fin = O(t, 7.4); tx(c, "78 m → 8 m", 1810, 760, { z: 40, w: 800, col: C.k, al: "right", a: fin }); tx(c, "median, all dev2 answers", 1810, 798, { z: 20, col: C.g, al: "right", a: fin });
  };

  // ----- preprocessing extras: zoom levels and the disc (left of the 3D stack)
  S.prep = (c, t) => {
    const x = 110, y = 470; for (let i = 0; i < 18; i++) { const s = 6 + i * 2.4, f = B(t, 1 + i * .05, .35); c.globalAlpha = cl(f); c.strokeStyle = i === 17 || i === 0 ? C.k : "rgba(140,198,63,.55)"; c.lineWidth = 2; c.strokeRect(x + i * 24 + (48 - s) / 2 - 12, y - s / 2, s, s); c.globalAlpha = 1; }
    tx(c, "18 zoom levels", x, y + 64, { z: 30, w: 750, a: O(t, 1.6) }); tx(c, "every height meets the map at its scale", x, y + 100, { z: 22, col: C.g, a: O(t, 1.7) });
    const dy = 700, f = E(t, 2, .6); c.strokeStyle = C.l; c.lineWidth = 2; c.globalAlpha = f; c.strokeRect(x, dy - 60, 120, 120); c.globalAlpha = 1; ring(c, x + 60, dy, 34, C.k, 3, null, E(t, 2.2, .6)); if (t > 2.8 && t < 40) ring(c, x + 60, dy, 34 + pulse(t) * 14, rgba(C.k, 1 - pulse(t)), 2);
    tx(c, "Each photo reads", x + 150, dy - 16, { z: 26, w: 700, a: O(t, 2.3) }); tx(c, "only its 5 km disc", x + 150, dy + 18, { z: 26, w: 700, col: C.k, a: O(t, 2.3) });
    const g = O(t, 3); tx(c, "≈ 180 GB", x, 880, { z: 56, w: 800, col: C.k, a: g }); tx(c, "for 100 × 100 km", x + 270, 884, { z: 28, col: C.g, a: g });
  };

  // ----- data: how a synthetic photo is made (bottom strip)
  S.synth = (c, t) => {
    const y = 840, x0 = 110, x1 = 1810; tx(c, "HOW ONE HYTES PHOTO IS MADE", x0, 770, { z: 22, m: 1, col: C.k, a: O(t, 2.6) });
    pic(c, im.nasa, x0, y - 55, 70, 130, E(t, 2.8)); tx(c, "NASA strip", x0 + 85, y + 58, { z: 20, col: C.g, a: E(t, 2.9) });
    const st = [["Quality gate", "drop bad strips"], ["Radiance", "move to drone height"], ["Mosaic", "join on a map grid"], ["Ray cast", "dev camera over real terrain"], ["Sensor model", "our camera’s noise"]];
    ln(c, [[x0 + 90, y], [x1 - 190, y]], E(t, 3, 1.6), C.k, 3);
    st.forEach(([a, b], i) => { const x = x0 + 220 + i * 270, f = B(t, 3.2 + i * .3, .4); dot(c, x, y, 12 * f, C.k); tx(c, a, x, y - 34, { z: 26, w: 750, al: "center", a: f }); tx(c, b, x, y + 36, { z: 20, col: C.g, al: "center", a: f }); });
    flow(c, [[x0 + 90, y], [x1 - 190, y]], t, 5, C.k, 2.4);
    pic(c, im.syn, x1 - 170, y - 75, 170, 150, E(t, 4.8), { st: C.k }); tx(c, "exact truth", x1 - 85, y + 98, { z: 20, col: C.k, al: "center", a: E(t, 5) });
  };
