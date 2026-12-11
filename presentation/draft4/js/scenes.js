/* 2D motion scenes. Every frame is a pure function of t (seconds since the slide opened);
   anything past the build holds, so the PDF uses the same code at t = 60. */
(() => {
  const W = window.WORLD, TAU = Math.PI * 2, C = { bg: "#07090A", p: "#0F1314", l: "#2B3537", t: "#EEF2EE", g: "#8C9A98", k: "#8CC63F" };
  const cl = (x, a = 0, b = 1) => Math.min(Math.max(x, a), b), mix = (a, b, f) => a + (b - a) * f;
  const E = (t, a, d = .7) => { const x = cl((t - a) / d); return x * x * x * (x * (6 * x - 15) + 10); };
  const O = (t, a, d = .6) => 1 - Math.pow(1 - cl((t - a) / d), 4);
  const B = (t, a, d = .6) => { const x = cl((t - a) / d), k = 1.9; return x <= 0 ? 0 : 1 + (k + 1) * Math.pow(x - 1, 3) + k * Math.pow(x - 1, 2); };
  const im = {}, waits = []; const img = (k, src) => { const i = new Image(); waits.push(new Promise(r => { i.onload = i.onerror = r; })); i.src = src; im[k] = i; };
  img("th", W.thermal.uri); img("crop", W.match.crop); img("near", W.near.uri); img("zoom", W.zoom.uri); img("raw", "assets/d2_raw.png"); img("tp", W.tokPhoto); img("tm", W.tokMap); img("warp", "assets/d2_warp.png");
  for (let i = 0; i < 4; i++) img("t" + i, `assets/tuav_${i}.png`);
  window.SCENES_READY = Promise.all(waits);

  // --- drawing kit
  const rgba = (h, a) => { const n = parseInt(h.slice(1), 16); return `rgba(${n >> 16},${n >> 8 & 255},${n & 255},${a})`; };
  function al(c, a, f) { if (a <= .003) return; c.save(); c.globalAlpha *= cl(a); f(); c.restore(); }
  function tx(c, s, x, y, o = {}) { const { z = 36, w = 400, col = C.t, a = 1, al: ta = "left", m, dy = 0, st = "normal" } = o; al(c, a, () => { c.font = `${w} ${z}px ${m ? '"JetBrains Mono"' : "Archivo"}`; c.fontStretch = st; c.textAlign = ta; c.textBaseline = "middle"; c.fillStyle = col; c.fillText(s, x, y + dy); }); }
  const up = (c, s, x, y, t, a, o = {}) => { const f = O(t, a); tx(c, s, x, y, { ...o, a: f * (o.a ?? 1), dy: (1 - f) * 30 }); };
  function ln(c, pts, f, col = C.g, w = 3, dash) {
    if (f <= 0) return; let L = 0; const seg = pts.slice(1).map((p, i) => { const d = Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]); L += d; return d; }); let r = L * f;
    c.save(); c.strokeStyle = col; c.lineWidth = w; c.lineJoin = c.lineCap = "round"; if (dash) c.setLineDash(dash); c.beginPath(); c.moveTo(...pts[0]);
    for (let i = 0; i < seg.length && r > 0; i++) { const k = Math.min(1, r / seg[i]); c.lineTo(mix(pts[i][0], pts[i + 1][0], k), mix(pts[i][1], pts[i + 1][1], k)); r -= seg[i]; } c.stroke(); c.restore();
  }
  const bez = (a, b, n = 24) => Array.from({ length: n + 1 }, (_, i) => { const u = i / n, v = 1 - u, mx = (a[0] + b[0]) / 2; return [v * v * v * a[0] + 3 * v * v * u * mx + 3 * v * u * u * mx + u * u * u * b[0], v * v * v * a[1] + 3 * v * v * u * a[1] + 3 * v * u * u * b[1] + u * u * u * b[1]]; });
  function arrow(c, a, b, f, col = C.k, w = 4) { if (f <= 0) return; ln(c, [a, b], f, col, w); const e = [mix(a[0], b[0], f), mix(a[1], b[1], f)], g = Math.atan2(b[1] - a[1], b[0] - a[0]), h = 8 + w * 2.6; for (const s of [-1, 1]) ln(c, [e, [e[0] - h * Math.cos(g + s * .5), e[1] - h * Math.sin(g + s * .5)]], 1, col, w); }
  const dot = (c, x, y, r, col) => { if (r > 0) { c.fillStyle = col; c.beginPath(); c.arc(x, y, r, 0, TAU); c.fill(); } };
  const ring = (c, x, y, r, col, w = 3, dash, f = 1) => { if (r > 0 && f > 0) { c.save(); c.strokeStyle = col; c.lineWidth = w; if (dash) c.setLineDash(dash); c.beginPath(); c.arc(x, y, r, -Math.PI / 2, -Math.PI / 2 + TAU * f); c.stroke(); c.restore(); } };
  function box(c, x, y, w, h, o = {}) { const { f = 1, fill = C.p, st = C.l, lw = 2, dash } = o; if (f <= 0) return; c.save(); c.globalAlpha *= cl(f * 1.4); const s = mix(.9, 1, f); c.translate(x + w / 2, y + h / 2); c.scale(s, s); c.beginPath(); c.roundRect(-w / 2, -h / 2, w, h, 6); if (fill) { c.fillStyle = fill; c.fill(); } if (st) { c.strokeStyle = st; c.lineWidth = lw; if (dash) c.setLineDash(dash); c.stroke(); } c.restore(); }
  const pulse = (t, p = 1.8) => (t % p) / p;
  // a light that travels a path: shows which way the data moves
  function flow(c, pts, t, a, col = C.k, sp = 1.6) { if (t < a) return; const u = pulse(t - a, sp) * (pts.length - 1), i = Math.min(u | 0, pts.length - 2), f = u - i, x = mix(pts[i][0], pts[i + 1][0], f), y = mix(pts[i][1], pts[i + 1][1], f); dot(c, x, y, 14, rgba(col, .22)); dot(c, x, y, 6, col); }
  const tick = (c, x, y, f, col = C.k) => ln(c, [[x - 16, y], [x - 4, y + 13], [x + 18, y - 14]], f, col, 5), cross = (c, x, y, f, col = C.t) => { ln(c, [[x - 14, y - 14], [x + 14, y + 14]], f, col, 5); ln(c, [[x + 14, y - 14], [x - 14, y + 14]], f, col, 5); };
  function drone(c, x, y, s = 1, rot = 0, col = C.t, t = 0) { c.save(); c.translate(x, y); c.rotate(rot); c.scale(s, s); c.fillStyle = col; c.beginPath(); c.roundRect(-34, -11, 68, 22, 11); c.fill(); c.strokeStyle = col; c.lineWidth = 5; c.beginPath(); c.moveTo(-72, -14); c.lineTo(72, -14); c.stroke(); for (const k of [-1, 1]) { c.fillRect(k * 70 - 3, -26, 6, 14); const w = 34 * Math.abs(Math.cos(t * 30)) + 8; c.globalAlpha = .7; c.fillRect(k * 70 - w, -29, w * 2, 4); c.globalAlpha = 1; } c.fillStyle = C.k; c.beginPath(); c.arc(0, 15, 8, 0, TAU); c.fill(); c.restore(); }
  function cover(c, i, x, y, w, h, a = 1, sx = 0, sy = 0, sw = i.naturalWidth, sh = i.naturalHeight) { al(c, a, () => c.drawImage(i, sx, sy, sw, sh, x, y, w, h)); }
  const S = {};

  // ===== scoring: three throws at the target
  S.darts = (c, t) => {
    const X = 520, Y = 590, r = [64, 126, 198, 276];
    [3, 2, 1, 0].forEach(i => { const f = B(t, .3 + (3 - i) * .15, .7); c.globalAlpha = cl(f); dot(c, X, Y, r[i] * f, ["rgba(140,198,63,.95)", "#4D6B2B", "#25331C", "#10171A"][i]); ring(c, X, Y, r[i] * f, i ? C.l : C.k, 2); c.globalAlpha = 1; });
    ["+6", "+3", "0"].forEach((s, i) => up(c, s, X, Y - (r[i] + r[i + 1]) / 2, t, 1 + i * .12, { al: "center", z: 34, w: 700 }));
    ["1σ", "2σ", "4σ", "8σ"].forEach((s, i) => tx(c, s, X + r[i] + 10, Y + 4 + i * 2, { z: 26, col: C.t, a: E(t, 1.3) * .8, m: 1 }));
    tx(c, "+10", X, Y - 34, { al: "center", z: 34, w: 800, col: C.bg, a: E(t, 1) });
    const th = [[-18, 16, 2, "Perfect answer", "+10", 10], [20, 22, 3, "Perfect answer", "+10", 20], [345, -190, 4.3, "Wrong answer", "−20", 0]];
    let total = 0; th.forEach(([dx, dy, a, s, p, tot], i) => {
      const f = E(t, a, .45), x = mix(X + 900, X + dx, f), y = mix(Y - 700, Y + dy, f); if (t < a) return; const bad = i === 2;
      if (f < 1) ln(c, [[x + 130, y - 105], [x, y]], 1, bad ? C.t : C.k, 5);
      const h = t - a - .45; if (h > 0) { if (h < .8) ring(c, x, y, 14 + h * 110, rgba(bad ? C.t : C.k, 1 - h / .8), 4); dot(c, x, y, 15, bad ? C.t : C.bg); dot(c, x, y, 7, bad ? C.bg : C.t); if (bad && t < 40) ring(c, x, y, 15 + pulse(t) * 40, rgba(C.t, 1 - pulse(t)), 3); total = tot; }
      const yy = 420 + i * 108; up(c, s, 1150, yy, t, a + .4, { z: 44 }); up(c, p, 1800, yy, t, a + .4, { z: 76, w: 800, al: "right", col: bad ? C.t : C.k });
    });
    ln(c, [[1150, 736], [1800, 736]], E(t, 5.2, .6), C.g, 3); up(c, "Total", 1150, 806, t, 5.4, { z: 44, w: 700 }); up(c, "0", 1800, 806, t, 5.4, { z: 110, w: 800, al: "right" });
  };

  // ===== the audience's 30 seconds
  S.count = (c, t) => {
    const left = cl(30 - Math.max(0, t - 1.2), 0, 30), X = 1690, Y = 250, f = left / 30; al(c, E(t, .4), () => { dot(c, X, Y, 128, "rgba(7,9,10,.8)"); ring(c, X, Y, 108, C.l, 10); ring(c, X, Y, 108, left < 8 ? C.t : C.k, 10, null, f); tx(c, t > 55 ? "30" : String(Math.ceil(left)), X, Y + 6, { al: "center", z: 92, w: 800 }); });
  };
  // ===== DINOv2 colours, photo and map
  S.tokcol = (c, t) => {
    const s = 500, y = 320, xs = [240, 1180], flip = E(t, 1.6, 1.4), cs = [[im.th, im.tp, 0, 0, im.th.naturalWidth, im.th.naturalHeight], [im.crop, im.tm, 0, 0, 0, 0]], mc = hom(M.qw / 2, M.qh / 2);
    c.imageSmoothingEnabled = true; c.save(); cover(c, im.th, xs[0], y, s * M.qw / M.qh, s, E(t, .3) * (1 - flip)); cover(c, im.crop, xs[1], y, s, s, E(t, .5) * (1 - flip) * .9, mc[0] - 215, mc[1] - 215, 430, 430);
    c.imageSmoothingEnabled = false; cover(c, im.tp, xs[0], y, s, s, flip); cover(c, im.tm, xs[1], y, s, s, flip); c.restore();
    up(c, "Thermal photo", xs[0] + s / 2, y + s + 34, t, .6, { al: "center", z: 36, col: C.g }); up(c, "Satellite map", xs[1] + s / 2, y + s + 34, t, .8, { al: "center", z: 36, col: C.g }); tx(c, "≈", 960, y + s / 2, { al: "center", z: 150, w: 300, col: C.k, a: E(t, 3) });
  };
  // ===== overview: the whole method on one line
  S.over = (c, t) => {
    const b = [["Prepare", "straight down,", "north up"], ["Search", "which places", "could it be?"], ["Match", "is it really", "this place?"], ["Locate", "where was", "the drone?"]], w = 300, g = 62, x0 = 420, y = 420, h = 250;
    const th = B(t, .3); if (th > 0) { c.save(); c.translate(230, y + h / 2); c.scale(th, th); cover(c, im.raw, -120, -96, 240, 192); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(-120, -96, 240, 192); c.restore(); } up(c, "Thermal photo", 230, y + h / 2 + 136, t, .5, { al: "center", z: 32, col: C.g });
    b.forEach(([n, a1, a2], i) => {
      const x = x0 + i * (w + g), a = .8 + i * .8; arrow(c, [x - g + 6, y + h / 2], [x - 8, y + h / 2], E(t, a, .4)); const f = B(t, a + .25, .6); box(c, x, y, w, h, { f, st: C.k });
      tx(c, "0" + (i + 2), x + 30, y + 46, { z: 26, m: 1, col: C.k, a: f }); tx(c, n, x + 30, y + 104, { z: 50, w: 800, a: f }); tx(c, a1, x + 30, y + 168, { z: 34, col: C.g, a: f }); tx(c, a2, x + 30, y + 208, { z: 34, col: C.g, a: f });
      flow(c, [[x - g + 6, y + h / 2], [x - 8, y + h / 2]], t, 5, C.k, 1.5);
    });
    const xe = x0 + 4 * (w + g) - g, xa = xe - w / 2; arrow(c, [xa, y + h + 6], [xa, 720], E(t, 4.2, .5), C.k, 4);
    const f = B(t, 4.8); box(c, xa - 160, 728, 320, 92, { f, fill: C.k, st: null }); tx(c, "Latitude, longitude", xa, 775, { al: "center", z: 30, w: 700, col: C.bg, a: f });
    const xm = x0 + 2 * (w + g) + w / 2; ln(c, [[xm, y + h], [xm, 725]], E(t, 5.2, .4), C.g, 3, [8, 9]); const f2 = B(t, 5.5); box(c, xm - 140, 725, 280, 92, { f: f2, dash: [8, 8], fill: null, st: C.g }); tx(c, "or “no match”", xm, 772, { al: "center", z: 34, col: C.g, a: f2 });
    up(c, "Trained on 01 data.", 110, 772, t, 6, { col: C.g }); up(c, "Runs on 06 the board.", 110, 826, t, 6.2, { col: C.g });
  };

  // ===== what trained what
  S.train = (c, t) => {
    const L = [["Thermal-UAV", "real drone photos", 430], ["HyTES", "rendered photos", 730]], R = [["Search", "all learned rankers", 390], ["Thermal-SAT base", "our starting matcher", 530], ["Low-altitude matcher", "below 1 km", 670], ["High-altitude matcher", "1 km and above", 810]];
    const links = [[0, 0, 1.2], [0, 2, 2.4], [0, 3, 2.7], [0, 1, 1.2], [1, 0, 3], [1, 2, 3.2], [1, 3, 3.4]];
    links.forEach(([a, b, d]) => { const main = a === 0 && b === 1, p = bez([580, L[a][2] + (b - 1.5) * 18], [1180, R[b][2]], 40); ln(c, p, E(t, d, 1.1), main ? C.k : a ? "rgba(238,242,238,.5)" : "rgba(140,198,63,.4)", main ? 22 : 13); flow(c, p, t, d + 1.2 + b * .2, a ? C.t : C.k, 2.6); });
    L.forEach(([n, s, y], i) => { const f = B(t, .3 + i * 1.9 * (i ? 1.3 : 1)); box(c, 110, y - 80, 470, 160, { f, st: i ? C.t : C.k, fill: C.p }); tx(c, n, 150, y - 26, { z: 46, w: 800, a: f }); tx(c, s, 150, y + 30, { z: 34, col: C.g, a: f }); });
    R.forEach(([n, s, y], i) => { const f = B(t, [1.9, 2, 3.5, 3.8][i]); const k = i === 1; box(c, 1180, y - 58, 630, 116, { f, st: k ? C.k : C.l, lw: k ? 4 : 2 }); tx(c, n, 1215, y - 20, { z: 40, w: 750, a: f, col: k ? C.k : C.t }); tx(c, s, 1215, y + 26, { z: 32, col: C.g, a: f }); });
  };

  // ===== straighten
  S.straight = (c, t) => {
    const a = E(t, 2.2, 1.8) * .82, g = E(t, 3.9, .8), X = 1260, Y = 610; c.save(); c.beginPath(); c.rect(900, 280, 720, 660); c.clip();
    al(c, E(t, .3) * (1 - g), () => { c.translate(X, Y); c.rotate(a); c.drawImage(im.raw, -330, -264, 660, 528); }); c.restore();
    cover(c, im.th, X - 316, Y - 320, 632, 640, g);
    const nx = 1735, ny = 400; ring(c, nx, ny, 64, C.l, 3); tx(c, "N", nx, ny - 92, { al: "center", z: 34, w: 800, col: C.k, a: E(t, .5) }); c.save(); c.translate(nx, ny); c.rotate(-2.3 * (1 - E(t, 2.2, 1.8))); ln(c, [[0, 40], [0, -44]], E(t, .5), C.k, 6); ln(c, [[-14, -24], [0, -46], [14, -24]], E(t, .5), C.k, 6); c.restore();
    [["Undo the lens distortion", .9], ["Level the camera tilt", 1.7], ["Turn it north up", 2.6], ["Scale it like the map", 3.6]].forEach(([s, d], i) => { const y = 400 + i * 118; ring(c, 150, y, 36, rgba(C.g, E(t, d)), 3); tick(c, 148, y, E(t, d + .5, .4)); up(c, s, 215, y, t, d, { z: 46, w: 500 }); });
  };

  // ===== terrain: which height sets the scale
  S.terrain = (c, t) => {
    const gy = x => 850 - 190 * Math.exp(-Math.pow((x - 1080) / 260, 2)) - 40 * Math.exp(-Math.pow((x - 560) / 150, 2)) + 6 * Math.sin(x / 60); const n = Math.round(1200 * E(t, .3, 1.4)), pts = []; for (let x = 110; x <= 110 + n; x += 8) pts.push([x, gy(x)]);
    if (pts.length > 1) { c.fillStyle = "#12191A"; c.beginPath(); c.moveTo(110, 940); pts.forEach(p => c.lineTo(...p)); c.lineTo(pts.at(-1)[0], 940); c.fill(); ln(c, pts, 1, C.g, 4); }
    const p0 = [220, gy(220)], tp = t < 20 ? E(t, 1.6, 2) : 1, dx = mix(220, 1080, tp), dy = mix(p0[1] - 30, 400, Math.min(1, tp * 1.6)); dot(c, ...p0, 9, C.t); up(c, "take-off", 220, 895, t, 1.2, { al: "center", z: 32, col: C.t });
    ln(c, [p0, [1310, p0[1]]], E(t, 3.2, .8), C.g, 2, [10, 10]); drone(c, dx, dy, 1, 0, C.t, t);
    const f1 = E(t, 3.8, .7), f2 = E(t, 5.2, .7), gt = gy(1080); arrow(c, [1180, 420], [1180, p0[1]], f1, C.g, 4); arrow(c, [1080, 430], [1080, gt], f2, C.k, 6);
    up(c, "Height above take-off", 1380, 420, t, 4, { z: 44, w: 700, col: C.g }); up(c, "what the metadata gives", 1380, 470, t, 4.1, { z: 34, col: C.g });
    up(c, "Height above ground", 1380, 590, t, 5.4, { z: 44, w: 700, col: C.k }); up(c, "what sets the photo’s scale", 1380, 640, t, 5.5, { z: 34 });
    up(c, "Copernicus GLO-30", 1380, 770, t, 6.4, { z: 34, col: C.g }); up(c, "terrain supplies the gap", 1380, 815, t, 6.5, { z: 34, col: C.g });
  };

  // ===== global descriptors: one view, one vector
  const bars = (seed, n = 22) => Array.from({ length: n }, (_, i) => .2 + .8 * Math.abs(Math.sin(i * 12.9 + seed * 78.2) * Math.cos(i * 4.1 + seed * 3.7)));
  function code(c, v, x, y, w, h, f, col) { v.forEach((b, i) => { const k = cl(f * v.length - i); c.fillStyle = col; const bw = w / v.length; c.fillRect(x + i * bw, y + h - h * b * k, bw - 3, h * b * k); }); }
  S.desc = (c, t) => {
    const v0 = bars(5), bx = 110, by = 360; cover(c, im.raw, bx, by, 420, 336, E(t, .3)); ln(c, [[bx + 210, by + 340], [bx + 210, by + 395]], E(t, .9, .4), C.k, 4); code(c, v0, bx, by + 405, 420, 110, E(t, 1.2, 1), C.k); up(c, "one photo, one vector", bx, by + 550, t, 1.6, { col: C.g, z: 34 });
    const scan = t < 30 ? cl((t - 2.8) / 2.4) * 12 : 99, best = 6;
    for (let i = 0; i < 12; i++) { const X = 720 + (i % 4) * 275, Y = 330 + (i / 4 | 0) * 200, f = B(t, 1.6 + i * .07, .5), on = Math.floor(scan) === i, win = t > 5.4 && i === best; if (f <= 0) continue; c.save(); c.globalAlpha = cl(f) * (t > 5.4 && !win ? .35 : 1); const u = (i % 4) * 480 + 40, vv = (i / 4 | 0) * 640 + 60; c.drawImage(im.near, u, vv, 480, 300, X, Y, 250, 120); code(c, i === best ? v0 : bars(i + 11), X, Y + 126, 250, 48, 1, win || on ? C.k : "#56625F"); if (on || win) { c.strokeStyle = C.k; c.lineWidth = win ? 6 : 3; c.strokeRect(X - 4, Y - 4, 258, 184); } c.restore(); }
    up(c, "every map window has one too", 720, by + 590, t, 2.2, { col: C.g, z: 34 }); up(c, "Closest vectors rank first.", 1380, by + 590, t, 5.6, { w: 700, col: C.k, z: 34 });
  };

  // ===== vote
  S.vote = (c, t) => {
    const lists = [["Tokens", "ABCD"], ["BoQ + MegaLoc", "BAEF"], ["Edges, fine", "AGBH"], ["Edges, coarse", "CAJB"], ["Structural", "AKCL"]], col = { A: C.k, B: "#C9D2CE", C: C.g };
    lists.forEach(([, s], i) => { const j = s.indexOf("A"), p = bez([110 + i * 210 + 170, 447 + j * 118], [1380, 447], 30); ln(c, p, E(t, 2.6 + i * .2, .8), rgba(C.k, .55), 3); });
    lists.forEach(([n, s], i) => { const x = 110 + i * 210; const f = O(t, .3 + i * .15); tx(c, n, x + 85, 350, { al: "center", z: i === 1 ? 25 : 28, a: f, col: C.g }); [...s].forEach((k, j) => { const g = B(t, .5 + i * .15 + j * .1, .45), y = 400 + j * 118, hot = k === "A" && t > 2.2; box(c, x, y, 170, 94, { f: g, fill: hot ? C.k : C.p, st: hot ? C.k : C.l }); tx(c, k, x + 85, y + 49, { al: "center", z: 42, w: 800, a: g, col: hot ? C.bg : col[k] || "#54605D" }); }); });
    [["A", 1], ["B", .62], ["C", .45], ["…", .2]].forEach(([k, w], i) => { const f = B(t, 3.6 + i * .25), y = 400 + i * 118; box(c, 1380, y, 110, 94, { f, fill: i ? C.p : C.k, st: i ? C.l : C.k }); tx(c, k, 1435, y + 49, { al: "center", z: 42, w: 800, a: f, col: i ? C.t : C.bg }); c.fillStyle = i ? "#39454A" : C.k; c.fillRect(1510, y + 22, 300 * w * E(t, 3.8 + i * .25, .8), 50); });
    up(c, "Shortlist", 1380, 350, t, 3.4, { z: 34, w: 700, col: C.k });
  };

  // ===== match: real inliers
  const M = W.match, hom = (x, y) => { const h = M.H, w = h[6] * x + h[7] * y + h[8]; return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w]; }, hm = M.hull.map(p => hom(...p)), bx0 = Math.max(Math.min(...hm.map(p => p[0])) - 40, 0), by0 = Math.max(Math.min(...hm.map(p => p[1])) - 40, 0), bx1 = Math.min(Math.max(...hm.map(p => p[0])) + 40, M.cw), by1 = Math.min(Math.max(...hm.map(p => p[1])) + 20, M.ch);
  const msort = [...M.pts].sort((a, b) => a[1] - b[1]);
  function matchBase(c, t, a = 0) {
    const h = 620, sq = h / M.qh, qx = 110, qy = 300, sm = h / (by1 - by0), mx = 1810 - (bx1 - bx0) * sm; const Q = (x, y) => [qx + x * sq, qy + y * sq], P = (u, v) => [mx + (u - bx0) * sm, qy + (v - by0) * sm];
    cover(c, im.th, qx, qy, M.qw * sq, h, E(t, a)); cover(c, im.crop, mx, qy, (bx1 - bx0) * sm, h, E(t, a + .2) * .85, bx0, by0, bx1 - bx0, by1 - by0); return { Q, P, qx, qy, mx, h };
  }
  S.match = (c, t) => {
    const { Q, P, qx, qy, mx, h } = matchBase(c, t, .2);
    msort.forEach(([x, y, u, v], i) => { const a = 1.1 + i / msort.length * 2.2, f = O(t, a, .7), p = Q(x, y), q = P(u, v); if (f <= 0) return; ln(c, [p, q], f, rgba(C.k, .6), 2.5); dot(c, ...p, 6 * cl(f * 3), C.t); if (f > .98) dot(c, ...q, 6, C.k); });
    const o = hm.map(p => P(...p)); c.save(); c.beginPath(); c.rect(mx, qy, 1810 - mx, h); c.clip(); ln(c, [...o, o[0]], E(t, 4, 1.2), C.k, 5); c.restore(); const g = P(...hom(...M.c)), q = Q(...M.c), f = B(t, 5.2, .5); for (const p of [q, g]) { ln(c, [[p[0] - 28 * f, p[1]], [p[0] + 28 * f, p[1]]], 1, C.t, 5); ln(c, [[p[0], p[1] - 28 * f], [p[0], p[1] + 28 * f]], 1, C.t, 5); }
    tx(c, "Thermal photo", qx, 956, { col: C.g, a: E(t, .6) }); tx(c, "Cartosat-3 map", 1810, 956, { col: C.g, a: E(t, .8), al: "right" }); up(c, "Each line is one matched point.", 960, 956, t, 2.2, { al: "center" });
  };

  // ===== how LoFTR looks: every patch against every patch
  S.loftr = (c, t) => {
    const s = 440, n = 7, y = 310, x1 = 110, x2 = 700, cs = s / n; const qc = [M.qw * .52, M.qh * .5], R0 = 105, mc = hom(...qc), k2 = im.th.naturalWidth / M.qw; cover(c, im.th, x1, y, s, s, E(t, .2), (qc[0] - R0) * k2, (qc[1] - R0) * k2, 2 * R0 * k2, 2 * R0 * k2); cover(c, im.crop, x2, y, s, s, E(t, .4) * .9, mc[0] - R0, mc[1] - R0, 2 * R0, 2 * R0); const toMap = (i, j) => { const p = hom(qc[0] + ((i + .5) / n * 2 - 1) * R0, qc[1] + ((j + .5) / n * 2 - 1) * R0); return [cl(((p[0] - mc[0]) / R0 + 1) / 2 * n | 0, 0, n - 1), cl(((p[1] - mc[1]) / R0 + 1) / 2 * n | 0, 0, n - 1)]; };
    for (let i = 0; i <= n; i++) for (const x of [x1, x2]) { const f = E(t, .8, .8); ln(c, [[x + i * cs, y], [x + i * cs, y + s]], f, "rgba(238,242,238,.22)", 1.5); ln(c, [[x, y + i * cs], [x + s, y + i * cs]], f, "rgba(238,242,238,.22)", 1.5); }
    const run = t < 40 ? Math.max(0, t - 1.8) : 2.4, cyc = run % 3.2, qs = [[4, 3], [2, 4], [5, 2]], [qi, qj] = qs[(run / 3.2 | 0) % 3], [ri, rj] = toMap(qi, qj), q = [x1 + (qi + .5) * cs, y + (qj + .5) * cs], r = [x2 + (ri + .5) * cs, y + (rj + .5) * cs];
    if (t > 1.6) { c.strokeStyle = C.k; c.lineWidth = 5; c.strokeRect(q[0] - cs / 2, q[1] - cs / 2, cs, cs); for (let k = 0; k < n * n; k++) { const i = k % n, j = k / n | 0, f = cl(cyc * 1.1 - (i + j) * .05), keep = i === ri && j === rj; const fade = keep ? 1 : 1 - E(cyc, 1.5, .5); if (fade > .01) ln(c, [q, [x2 + (i + .5) * cs, y + (j + .5) * cs]], f, keep && cyc > 1.5 ? C.k : `rgba(140,198,63,${.17 * fade})`, keep && cyc > 1.5 ? 5 : 2); } if (cyc > 1.6) { c.strokeRect(r[0] - cs / 2, r[1] - cs / 2, cs, cs); } }
    tx(c, "Thermal photo", x1, 785, { col: C.g, z: 34, a: E(t, .6) }); tx(c, "Map, same scale", x2, 785, { col: C.g, z: 34, a: E(t, .8) });
    [["Backbone", "describes each patch"], ["Coarse transformer", "finds each patch’s best partner"], ["RANSAC", "keeps matches that agree"]].forEach(([a, b], i) => { const Y = 350 + i * 150; const f = O(t, 1 + i * .8); tx(c, String(i + 1), 1210, Y + 4, { z: 72, w: 800, col: C.k, a: f, al: "center" }); up(c, a, 1260, Y - 20, t, 1 + i * .8, { z: 44, w: 750 }); up(c, b, 1260, Y + 32, t, 1.1 + i * .8, { z: 33, col: C.g }); });
  };

  // ===== the Thermal-SAT base
  const block = (c, x, y, w, h, n, st, f, sub) => { const k = st === "train"; box(c, x, y, w, h, { f, fill: k ? "rgba(140,198,63,.16)" : C.p, st: k ? C.k : C.l, lw: k ? 4 : 2 }); tx(c, n, x + w / 2, y + h / 2 - (sub ? 18 : 0), { al: "center", z: 34, w: 700, a: f }); if (sub) tx(c, sub, x + w / 2, y + h / 2 + 28, { al: "center", z: 28, a: f, col: k ? C.k : C.g }); };
  S.base = (c, t) => {
    const f0 = O(t, .4); tx(c, "Public model", 110, 350, { z: 30, col: C.g, a: f0 }); tx(c, "MINIMA-LoFTR", 110, 402, { z: 50, w: 800, a: f0 });
    block(c, 110, 450, 460, 104, "Backbone", "", B(t, .6)); block(c, 110, 574, 460, 104, "Coarse transformer", "", B(t, .8));
    tx(c, "Real drone heat", 720, 350, { z: 30, col: C.g, a: O(t, 1.6) }); tx(c, "Thermal-UAV", 720, 402, { z: 50, w: 800, a: O(t, 1.6) });
    for (let i = 0; i < 4; i++) { const f = B(t, 1.8 + i * .15, .5); if (f > 0) { c.save(); c.translate(720 + (i % 2) * 190 + 88, 450 + (i / 2 | 0) * 122 + 53); c.scale(f, f); c.drawImage(im["t" + i], 0, 60, im["t" + i].naturalWidth, im["t" + i].naturalHeight * .6, -88, -53, 176, 106); c.restore(); } }
    tx(c, "+", 645, 566, { al: "center", z: 90, w: 300, col: C.k, a: E(t, 1.5) }); const ps = [[1120, 566], [1260, 566]]; arrow(c, ps[0], ps[1], E(t, 3, .6), C.k, 6); flow(c, ps, t, 4);
    tx(c, "Our starting matcher", 1310, 350, { z: 30, col: C.k, a: O(t, 3.4) }); tx(c, "Thermal-SAT base", 1310, 402, { z: 56, w: 850, col: C.k, a: O(t, 3.4) });
    block(c, 1310, 450, 500, 104, "Backbone", "", B(t, 3.6), "kept as it was"); block(c, 1310, 574, 500, 104, "Coarse transformer", "train", B(t, 4), "retrained on heat vs. map");
    if (t > 4.6 && t < 40) { const p = pulse(t, 2.2); c.strokeStyle = rgba(C.k, .6 * (1 - p)); c.lineWidth = 4; c.strokeRect(1310 - p * 18, 574 - p * 18, 500 + p * 36, 104 + p * 36); }
    up(c, "It knows how heat looks next to a satellite map.", 110, 800, t, 5, { z: 46, w: 600 }); up(c, "Both matchers we ship grow from it.", 110, 866, t, 5.5, { z: 46, col: C.g });
  };

  // ===== two matchers
  S.route = (c, t) => {
    const f = B(t, .4); box(c, 110, 530, 330, 160, { f, st: C.k, lw: 4 }); tx(c, "Thermal-SAT", 275, 590, { al: "center", z: 44, w: 800, a: f }); tx(c, "base", 275, 640, { al: "center", z: 44, w: 800, a: f });
    const a = bez([440, 590], [600, 440]), b = bez([440, 630], [600, 790]); ln(c, a, E(t, 1, .7), C.k, 5); ln(c, b, E(t, 1.2, .7), C.k, 5); flow(c, a, t, 5); flow(c, b, t, 5.6);
    ln(c, [[600, 612], [1810, 612]], E(t, .7, 1), C.g, 2, [12, 12]); tx(c, "1 km", 1600, 590, { z: 34, w: 700, col: C.k, a: E(t, 1.2), m: 1, al: "right" });
    const up_ = t < 30 ? .5 - .5 * Math.cos(Math.max(0, t - 5) * .7) : 1, hi = up_ > .5, hl = t > 5 && t < 30;
    up(c, "High-altitude backbone-FT", 620, 340, t, 1.7, { z: 46, w: 800, col: hl && hi ? C.k : C.t }); up(c, "1 km and above", 1290, 342, t, 1.7, { z: 34, col: C.g });
    block(c, 620, 385, 460, 120, "Backbone", "train", B(t, 2), "upper layers trained"); block(c, 1110, 385, 460, 120, "Coarse transformer", "train", B(t, 2.3), "trained"); up(c, "From high up, the scene itself looks different.", 620, 552, t, 2.7, { z: 34, col: C.g });
    up(c, "Low-altitude adapter", 620, 690, t, 3.2, { z: 46, w: 800, col: hl && !hi ? C.k : C.t }); up(c, "below 1 km", 1130, 692, t, 3.2, { z: 34, col: C.g });
    block(c, 620, 735, 290, 120, "Backbone", "", B(t, 3.5), "frozen"); block(c, 940, 735, 290, 120, "Adapter", "train", B(t, 3.9), "small, trained"); block(c, 1260, 735, 310, 120, "Transformer", "", B(t, 3.7), "frozen"); up(c, "Close up, a small correction is enough.", 620, 902, t, 4.3, { z: 34, col: C.g });
    ln(c, [[1715, 860], [1715, 350]], E(t, 4.6, .6), C.l, 2); al(c, E(t, 4.8), () => drone(c, 1715, mix(800, 430, up_), 1, 0, C.t, t));
  };

  // ===== geometry gates
  S.gates = (c, t) => {
    const D = [["Scale", "doesn’t collapse"], ["Shape", "outline stays convex"], ["Centre", "lands inside the map crop"], ["Turn", "agrees with the compass"]], good = [[-80, -62], [84, -70], [92, 60], [-72, 72]];
    const bad = [good.map(p => [p[0] * .13 + 20, p[1] * .13]), [[-80, -62], [92, 60], [84, -70], [-72, 72]], good.map(p => [p[0] + 150, p[1] - 105]), good.map(([x, y]) => [x * .34 - y * .94, x * .94 + y * .34])];
    D.forEach(([n, s], i) => { const x = 110 + i * 430, cx = x + 205, cy = 505, f = B(t, .4 + i * .25); box(c, x, 340, 410, 480, { f }); if (f < .5) return; c.save(); c.beginPath(); c.rect(x + 2, 342, 406, 330); c.clip(); ln(c, [[cx - 115, cy - 110], [cx + 115, cy - 110], [cx + 115, cy + 110], [cx - 115, cy + 110], [cx - 115, cy - 110]], 1, C.l, 2, [8, 8]);
      const cyc = t < 40 ? (t + i * .45) % 4.4 : 0, k = E(cyc, 1.5, .7) * (1 - E(cyc, 3.4, .7)), q = good.map((p, j) => [cx + mix(p[0], bad[i][j][0], k), cy + mix(p[1], bad[i][j][1], k)]); const ok = k < .5; c.fillStyle = ok ? "rgba(140,198,63,.16)" : "rgba(238,242,238,.08)"; c.beginPath(); q.forEach(p => c.lineTo(...p)); c.fill(); ln(c, [...q, q[0]], 1, ok ? C.k : C.t, 5); const mx = q.reduce((a, p) => a + p[0], 0) / 4, my = q.reduce((a, p) => a + p[1], 0) / 4; dot(c, mx, my, 7, ok ? C.k : C.t); if (i === 3) ln(c, [[mx, my], [mix(q[0][0], q[1][0], .5), mix(q[0][1], q[1][1], .5)]], 1, ok ? C.k : C.t, 4); c.restore(); ok ? tick(c, x + 360, 385, 1) : cross(c, x + 360, 385, 1);
      tx(c, n, x + 34, 712, { z: 46, w: 800 }); tx(c, s, x + 34, 768, { z: 32, col: C.g }); });
    up(c, "Pass all four, and then enough points must agree.", 110, 905, t, 2.2, { z: 42 });
  };

  // ===== ambiguity veto
  S.veto = (c, t) => {
    cover(c, im.near, 110, 310, 1000, 600, E(t, .2) * .55, 300, 200, 1600, 960); const A = [360, 480], Bp = [860, 740], bad = E(t, 4, .5);
    [[A, "A", .8], [Bp, "B", 2]].forEach(([p, k, a]) => { const f = B(t, a); ring(c, ...p, 84 * f, k === "A" ? C.k : C.t, 5); tx(c, k, ...p, { al: "center", z: 64, w: 800, a: f, col: k === "A" ? C.k : C.t }); if (t > 3.6 && t < 40 && k === "B") ring(c, ...p, 84 + pulse(t) * 50, rgba(C.t, 1 - pulse(t)), 3); });
    ln(c, [[430, 525], [790, 702]], E(t, 2.8, .7), C.t, 3, [10, 10]); up(c, "far apart", 655, 600, t, 3.1, { z: 34, w: 600 });
    tx(c, "Points that agree", 1190, 350, { z: 34, col: C.g, a: E(t, .8) }); c.fillStyle = C.k; c.fillRect(1270, 390, 500 * E(t, 1.1, .9), 84); tx(c, "A", 1190, 434, { z: 52, w: 800, col: C.k, a: E(t, 1) }); c.fillStyle = C.t; c.fillRect(1270, 510, 330 * E(t, 2.3, .9), 84); tx(c, "B", 1190, 554, { z: 52, w: 800, a: E(t, 2.2) }); ln(c, [[1520, 380], [1520, 620]], E(t, 3.2, .5), C.g, 3, [8, 8]); tx(c, "half of A", 1520, 650, { al: "center", z: 30, col: C.g, a: E(t, 3.4) });
    const f = B(t, 4.2); box(c, 1190, 720, 580, 130, { f, fill: null, st: C.t, lw: 4 }); tx(c, "No match", 1480, 786, { al: "center", z: 64, w: 800, a: f });
  };

  // ===== pose: the triangle
  S.tri = (c, t) => {
    const gy = 860, D = [420, 380], G = [900, gy], P = [420, gy]; ln(c, [[110, gy], [1080, gy]], E(t, .2, .8), C.g, 4); drone(c, ...D, 1.2, -.22 * E(t, .6, .8), C.t, t);
    ln(c, [[D[0] + 14, D[1] + 22], G], E(t, 1, .8), C.t, 4); const g = B(t, 1.7); dot(c, ...G, 14 * g, C.t); tx(c, "G", G[0] + 4, gy + 50, { z: 44, w: 800, a: g, al: "center" });
    ln(c, [[D[0], D[1] + 30], P], E(t, 2.6, .8), C.g, 4, [12, 12]); tx(c, "h", D[0] - 42, 630, { z: 60, w: 700, col: C.t, a: E(t, 3.1) }); c.save(); c.strokeStyle = C.k; c.lineWidth = 5; c.beginPath(); c.arc(D[0], D[1] + 20, 150, Math.PI / 2, Math.PI / 2 - .785 * E(t, 3.8, .6), true); c.stroke(); c.restore(); tx(c, "θ", D[0] + 70, D[1] + 205, { z: 56, w: 700, col: C.k, a: E(t, 4) });
    arrow(c, [G[0] - 20, gy], [P[0] + 18, gy], E(t, 5.2, 1), C.k, 9); const p = B(t, 6.1); dot(c, ...P, 18 * p, C.k); if (t > 6.5 && t < 40) ring(c, ...P, 18 + pulse(t) * 46, rgba(C.k, 1 - pulse(t)), 4); tx(c, "drone", P[0], gy + 52, { z: 38, w: 700, col: C.k, a: p, al: "center" }); tx(c, "h · tan θ", 660, gy + 50, { z: 42, w: 700, col: C.k, a: E(t, 5.6), al: "center" });
    [["G", "where the camera looked", 1.7, C.t], ["h", "height above the ground", 3.1, C.t], ["θ", "camera tilt, from the IMU", 4, C.k]].forEach(([k, s, a, col], i) => { const y = 400 + i * 120; tx(c, k, 1200, y, { z: 64, w: 800, col, a: O(t, a) }); up(c, s, 1275, y, t, a, { z: 34 }); });
    const f = B(t, 6.4); box(c, 1180, 740, 630, 120, { f, st: C.k, lw: 3 }); tx(c, "drone = G − h · tan θ", 1495, 803, { al: "center", z: 52, w: 750, a: f });
  };

  // ===== pose: two opinions about the tilt
  S.fuse = (c, t) => {
    const x0 = 160, x1 = 1120, y = 800, gs = (m, s, hgt, col, f, fill) => { c.save(); c.beginPath(); c.rect(x0, 320, (x1 - x0) * f, 520); c.clip(); c.beginPath(); for (let x = x0; x <= x1; x += 4) { const v = y - hgt * Math.exp(-Math.pow((x - m) / s, 2) / 2); x === x0 ? c.moveTo(x, v) : c.lineTo(x, v); } c.strokeStyle = col; c.lineWidth = 5; c.stroke(); if (fill) { c.lineTo(x1, y); c.lineTo(x0, y); c.fillStyle = fill; c.fill(); } c.restore(); };
    ln(c, [[x0, y], [x1, y]], E(t, .2, .8), C.g, 3); tx(c, "camera tilt", x1, y + 48, { z: 34, col: C.g, al: "right", a: E(t, .6) });
    const wob = t > 5 && t < 40 ? Math.sin((t - 5) * 1.1) : 0, si = 95, sp = 105 + wob * 55, w = si * si / (si * si + sp * sp), mi = 420, mp = 820, mf = mix(mi, mp, w), sf = Math.sqrt(1 / (1 / si / si + 1 / sp / sp));
    gs(mi, si, 30000 / si, C.g, E(t, .8, 1)); gs(mp, sp, 30000 / sp, C.t, E(t, 2, 1)); gs(mf, sf, 30000 / sf, C.k, E(t, 3.6, 1), "rgba(140,198,63,.18)"); if (t > 3.8) ln(c, [[mf, y], [mf, y - 30000 / sf]], E(t, 4, .5), C.k, 3, [8, 8]);
    tx(c, "IMU", mi - 110, y - 345, { z: 40, w: 700, col: C.g, a: E(t, 1.2), al: "center" }); tx(c, "Match", mp + 110, y - 345, { z: 40, w: 700, a: E(t, 2.4), al: "center" }); tx(c, "blend", mf, y - 30000 / sf - 34, { z: 40, w: 800, col: C.k, a: E(t, 4.2), al: "center" });
    [["IMU tilt", "the drone’s own sensor", 1, C.g], ["Match tilt", "solved from matches on 3D terrain", 2.2, C.t], ["Blend", "the surer one counts for more", 3.8, C.k]].forEach(([a, b, d, col], i) => { const Y = 400 + i * 150; up(c, a, 1230, Y, t, d, { z: 48, w: 800, col }); up(c, b, 1230, Y + 54, t, d + .1, { z: 29, col: C.g }); });
  };

  // ===== pose: the example frame (marker positions read off the report's Fig. 19)
  S.walk = (c, t) => {
    const s = 640, X = 110, Y = 300, k = s / 58, o = [X + s / 2, Y + s / 2], p = (e, n) => [o[0] + e * k, o[1] - n * k]; c.save(); c.beginPath(); c.rect(X, Y, s, s); c.clip(); const z = mix(1.6, 1, E(t, 0, 1.6)); c.translate(...o); c.scale(z, z); c.translate(-o[0], -o[1]); cover(c, im.zoom, X, Y, s, s, E(t, .1) * .6); c.restore();
    const G = p(-2.78, 10.85), I = p(-1.3, 1.5), F = p(-.35, 3.2); ring(c, ...o, 8.15 * k, C.t, 3, [10, 9], E(t, 1.2, .9)); const f0 = B(t, 1); ln(c, [[o[0] - 13 * f0, o[1]], [o[0] + 13 * f0, o[1]]], f0, C.t, 4); ln(c, [[o[0], o[1] - 13 * f0], [o[0], o[1] + 13 * f0]], f0, C.t, 4);
    const g = B(t, 2.4); dot(c, ...G, 15 * g, C.t); ring(c, ...G, 15 * g, C.bg, 3); arrow(c, [G[0], G[1] + 16], [I[0], I[1] - 10], E(t, 3.8, .9), "#C9D2CE", 4); dot(c, ...I, 11 * B(t, 4.6), "#C9D2CE"); ln(c, [I, F], E(t, 5.8, .5), C.k, 4); dot(c, ...F, 17 * B(t, 6.2), C.k); ring(c, ...F, 17 * B(t, 6.2), C.bg, 3); if (t > 6.6 && t < 40) ring(c, ...F, 17 + pulse(t) * 34, rgba(C.k, 1 - pulse(t)), 4);
    [["+", "True drone position", "dashed circle: full score", 1, C.t], ["●", "Ground point G", "outside the circle", 2.4, C.t], ["●", "After the IMU step", "inside the circle", 4.4, "#C9D2CE"], ["●", "Final answer, tilt blended", "still inside: full score", 6.2, C.k]].forEach(([m, a, b, d, col], i) => { const y = 350 + i * 148; tx(c, m, 880, y, { z: 52, w: 800, col, al: "center", a: O(t, d) }); up(c, a, 940, y, t, d, { z: 48, w: 750, col: i === 3 ? C.k : C.t }); up(c, b, 940, y + 52, t, d + .1, { z: 34, col: C.g }); });
  };

  // ===== board: overlap
  S.gantt = (c, t) => {
    const x0 = 330, u = 168, row = (y, n, a) => tx(c, n, 110, y + 32, { z: 38, w: 600, a }), bar = (x, y, w, col, f, s, tc) => { if (f <= 0) return; c.fillStyle = col; c.beginPath(); c.roundRect(x, y, Math.max(w * f - 4, 1), 64, 4); c.fill(); tx(c, s, x + w / 2 - 2, y + 34, { al: "center", z: 30, w: 600, col: tc, a: f > .8 ? 1 : 0 }); };
    up(c, "Before: each waits for the other", 110, 350, t, .3, { z: 40, w: 700, col: C.g }); row(400, "GPU", E(t, .4)); row(480, "CPU", E(t, .4));
    for (let i = 0; i < 4; i++) { const a = .7 + i * .7; bar(x0 + i * u * 2, 400, u, "#D6DDD9", E(t, a, .35), "match", C.bg); bar(x0 + i * u * 2 + u, 480, u, "#57635F", E(t, a + .35, .35), "RANSAC", C.t); } ln(c, [[x0 + 8 * u, 390], [x0 + 8 * u, 556]], E(t, 3.5, .4), C.g, 4);
    up(c, "Now: the GPU moves on to the next window", 110, 660, t, 3.8, { z: 40, w: 700, col: C.k }); row(710, "GPU", E(t, 3.9)); row(790, "CPU", E(t, 3.9));
    for (let i = 0; i < 5; i++) { const a = 4.2 + i * .4; if (i < 4) bar(x0 + i * u, 710, u, C.k, E(t, a, .4), "match", C.bg); if (i) bar(x0 + i * u, 790, u, "#57635F", E(t, a, .4), "RANSAC", C.t); } ln(c, [[x0 + 5 * u, 700], [x0 + 5 * u, 866]], E(t, 6.2, .4), C.k, 4); arrow(c, [x0 + 8 * u, 780], [x0 + 5 * u + 14, 780], E(t, 6.5, .7), C.k, 5); tx(c, "time saved", x0 + 6.5 * u, 742, { al: "center", z: 38, w: 700, col: C.k, a: E(t, 6.9) });
  };
  window.SCENES = S;
})();
