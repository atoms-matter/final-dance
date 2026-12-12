/* 2D motion scenes. Every frame is a pure function of t (seconds since the slide opened);
   anything past the build holds, so the PDF uses the same code at t = 60. */
(() => {
  const W = window.WORLD, TAU = Math.PI * 2, C = { bg: "#FBFCFC", p: "#F7F9F9", l: "#C1CDCF", t: "#090C09", g: "#3F4746", k: "#486B19" };
  const cl = (x, a = 0, b = 1) => Math.min(Math.max(x, a), b), mix = (a, b, f) => a + (b - a) * f;
  const E = (t, a, d = .7) => { const x = cl((t - a) / d); return x * x * x * (x * (6 * x - 15) + 10); };
  const O = (t, a, d = .6) => 1 - Math.pow(1 - cl((t - a) / d), 4);
  const B = (t, a, d = .6) => { const x = cl((t - a) / d), k = 1.9; return x <= 0 ? 0 : 1 + (k + 1) * Math.pow(x - 1, 3) + k * Math.pow(x - 1, 2); };
  const im = {}, waits = []; const img = (k, src) => { const i = new Image(); waits.push(new Promise(r => { i.onload = i.onerror = r; })); i.src = src; im[k] = i; };
  img("th", W.thermal.uri); img("crop", W.match.crop); img("near", W.near.uri); img("zoom", W.zoom.uri); img("raw", "assets/d2_raw.png"); img("tp", W.tokPhoto); img("tm", W.tokMap); img("warp", "assets/d2_warp.png");
  for (let i = 0; i < 4; i++) img("t" + i, `assets/tuav_${i}.png`);
  const X = window.EX; img("str", X.str); img("cfp", X.cf.p); img("cfm", X.cf.m); X.heat.forEach((h, i) => img("h" + i, h.u)); X.cf.pe.forEach((u, i) => img("pe" + i, u)); X.cf.me.forEach((u, i) => img("me" + i, u)); img("mid", W.mid.uri); img("nasa", "assets/nasa_strip.png"); img("syn", "assets/hytes_3.jpg"); img("hut", "assets/hy_urban_t.jpg"); img("hum", "assets/hy_urban_m.jpg"); img("nqt", "assets/naip_t.jpg"); img("nqm", "assets/naip_m.jpg");
  window.SCENES_READY = Promise.all(waits);

  // --- drawing kit
  const rgba = (h, a) => { const n = parseInt(h.slice(1), 16); return `rgba(${n >> 16},${n >> 8 & 255},${n & 255},${a})`; };
  function al(c, a, f) { if (a <= .003) return; c.save(); c.globalAlpha *= cl(a); f(); c.restore(); }
  // edit mode: canvas text can be overridden per slide (js/edits.js + browser storage); boxes are recorded for clicking
  { const q = new URLSearchParams(location.search).get("pptx") || ""; window.PPTX_NOTEXT = /notext/.test(q); window.PPTX_NOIMG = /noimg/.test(q); }
  const OV = window.EDITS_CANVAS || {}; let HIT = null, WRAP = 0; window.SCENE_HITS = h => { HIT = h; };
  const ovr = k => { const v = OV[k]; return v == null ? null : typeof v === "string" ? { t: v } : v; };
  const selOn = k => window.EDITING && window.EDIT_SEL && window.EDIT_SEL.has(k);
  const mark = (c, k, x, y, w, h, kind, meta) => { if (!HIT) return; HIT.push({ k, kind, x, y, w, h, ...meta }); if (!window.EDITING) return; c.save(); c.globalAlpha = 1; const on = selOn(k); c.setLineDash(on ? [] : [4, 3]); c.strokeStyle = on ? "#805D0A" : kind === "text" ? "rgba(128,93,10,.7)" : "rgba(16,80,134,.45)"; c.lineWidth = on ? 2.5 : 1; c.strokeRect(x - 3, y - 3, w + 6, h + 6); c.restore(); };
  const ek = s => (window.EDIT_SLIDE ?? "") + "|" + s;
  function tx(c, s, x, y, o = {}) { let { z = 36, w = 400, col = C.t, a = 1, al: ta = "left", dy = 0, st = "normal" } = o; const k = ek(s), v = WRAP ? null : ovr(k); if (v) { if (v.hide && !window.EDITING) return; if (v.t != null) s = v.t; z *= v.k || 1; x += v.dx || 0; y += v.dy || 0; if (v.col) col = v.col; if (v.hide) a *= .25; } al(c, a, () => { c.font = `${w} ${z}px Archivo`; c.fontStretch = st; c.textAlign = ta; c.textBaseline = "middle"; if (!window.PPTX_NOTEXT && /\S/.test(s)) { const bw = c.measureText(s).width, fig = z >= 40 && /\d/.test(s) && !/^\d{1,2}$/.test(s), p = z * (fig ? .22 : .16), bx = (ta === "center" ? x - bw / 2 : ta === "right" ? x - bw : x) - p, lt = /^#[0-9a-f]{6}/i.test(col) && parseInt(col.slice(1, 3), 16) * .299 + parseInt(col.slice(3, 5), 16) * .587 + parseInt(col.slice(5, 7), 16) * .114 > 150; c.fillStyle = fig ? (col === C.k ? "#2F5208" : "#1B231E") : lt ? "rgba(27,35,30,.88)" : "rgba(247,250,243,.9)"; c.beginPath(); c.roundRect(bx, y + dy - z * (fig ? .58 : .56), bw + 2 * p, z * (fig ? 1.16 : 1.12), z * .14); c.fill(); if (fig) col = "#FFFFFF"; } c.fillStyle = col; if (!window.PPTX_NOTEXT) c.fillText(s, x, y + dy); if (!WRAP && a > .3) { const tw = c.measureText(s).width, x0 = ta === "center" ? x - tw / 2 : ta === "right" ? x - tw : x; mark(c, k, x0, y + dy - z * .62, tw, z * 1.24, "text", { s, z, fw: w, mono: false, col, ta, ax: x, ay: y + dy, alpha: c.globalAlpha }); } }); }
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
  function box(c, x, y, w, h, o = {}) { let { f = 1, fill = C.p, st = C.l, lw = 2, dash } = o; if (f <= 0) return; const k = ek("box@" + Math.round(x) + "," + Math.round(y) + "," + Math.round(w) + "," + Math.round(h)), v = ovr(k); if (v) { if (v.hide && !window.EDITING) return; const s2 = v.k || 1; x += (v.dx || 0) - w * (s2 - 1) / 2; y += (v.dy || 0) - h * (s2 - 1) / 2; w *= s2; h *= s2; if (v.col) st = v.col; } c.save(); c.globalAlpha *= cl(f * 1.4) * (v?.hide ? .3 : 1); const s = mix(.9, 1, f); c.translate(x + w / 2, y + h / 2); c.scale(s, s); c.beginPath(); c.roundRect(-w / 2, -h / 2, w, h, 6); if (fill) { c.fillStyle = fill; c.fill(); } if (st) { c.strokeStyle = st; c.lineWidth = lw; if (dash) c.setLineDash(dash); c.stroke(); } c.restore(); if (f > .5) mark(c, k, x, y, w, h, "box"); }
  const pulse = (t, p = 1.8) => (t % p) / p;
  // a light that travels a path: shows which way the data moves
  function flow(c, pts, t, a, col = C.k, sp = 1.6) { if (t < a) return; const u = pulse(t - a, sp) * (pts.length - 1), i = Math.min(u | 0, pts.length - 2), f = u - i, x = mix(pts[i][0], pts[i + 1][0], f), y = mix(pts[i][1], pts[i + 1][1], f); dot(c, x, y, 14, rgba(col, .22)); dot(c, x, y, 6, col); }
  const tick = (c, x, y, f, col = C.k) => ln(c, [[x - 16, y], [x - 4, y + 13], [x + 18, y - 14]], f, col, 5), cross = (c, x, y, f, col = C.t) => { ln(c, [[x - 14, y - 14], [x + 14, y + 14]], f, col, 5); ln(c, [[x + 14, y - 14], [x - 14, y + 14]], f, col, 5); };
  function drone(c, x, y, s = 1, rot = 0, col = C.t, t = 0) { c.save(); c.translate(x, y); c.rotate(rot); c.scale(s, s); c.fillStyle = col; c.beginPath(); c.roundRect(-34, -11, 68, 22, 11); c.fill(); c.strokeStyle = col; c.lineWidth = 5; c.beginPath(); c.moveTo(-72, -14); c.lineTo(72, -14); c.stroke(); for (const k of [-1, 1]) { c.fillRect(k * 70 - 3, -26, 6, 14); const w = 34 * Math.abs(Math.cos(t * 30)) + 8; c.globalAlpha = .7; c.fillRect(k * 70 - w, -29, w * 2, 4); c.globalAlpha = 1; } c.fillStyle = C.k; c.beginPath(); c.arc(0, 15, 8, 0, TAU); c.fill(); c.restore(); }
  function cover(c, i, x, y, w, h, a = 1, sx = 0, sy = 0, sw = i.naturalWidth, sh = i.naturalHeight) { const k = ek("img@" + (i.src || "").slice(-24) + "@" + Math.round(x) + "," + Math.round(y)), v = ovr(k); if (v) { if (v.hide && !window.EDITING) return; const s2 = v.k || 1; x += (v.dx || 0) - w * (s2 - 1) / 2; y += (v.dy || 0) - h * (s2 - 1) / 2; w *= s2; h *= s2; if (v.hide) a *= .3; } if (!window.PPTX_NOIMG) al(c, a, () => c.drawImage(i, sx, sy, sw, sh, x, y, w, h)); if (a > .3) mark(c, k, x, y, w, h, "img"); }
  const S = {};

  // ===== scoring: three throws at the target
  S.darts = (c, t) => {
    const X = 520, Y = 590, r = [64, 126, 198, 276];
    [3, 2, 1, 0].forEach(i => { const f = B(t, .3 + (3 - i) * .15, .7); c.globalAlpha = cl(f); dot(c, X, Y, r[i] * f, ["rgba(72,107,25,.95)", "#4D6B2B", "#D4E2CA", "#EEF3F5"][i]); ring(c, X, Y, r[i] * f, i ? C.l : C.k, 2); c.globalAlpha = 1; });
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
    const left = cl(30 - Math.max(0, t - 1.2), 0, 30), X = 1690, Y = 250, f = left / 30; al(c, E(t, .4), () => { dot(c, X, Y, 128, "rgba(251,252,252,.8)"); ring(c, X, Y, 108, C.l, 10); ring(c, X, Y, 108, left < 8 ? C.t : C.k, 10, null, f); tx(c, t > 55 ? "30" : String(Math.ceil(left)), X, Y + 6, { al: "center", z: 92, w: 800 }); });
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
    links.forEach(([a, b, d]) => { const main = a === 0 && b === 1, p = bez([580, L[a][2] + (b - 1.5) * 18], [1180, R[b][2]], 40); ln(c, p, E(t, d, 1.1), main ? C.k : a ? "rgba(9,12,9,.5)" : "rgba(72,107,25,.4)", main ? 22 : 13); flow(c, p, t, d + 1.2 + b * .2, a ? C.t : C.k, 2.6); });
    L.forEach(([n, s, y], i) => { const f = B(t, .3 + i * 1.9 * (i ? 1.3 : 1)); box(c, 110, y - 80, 470, 160, { f, st: i ? C.t : C.k, fill: C.p }); tx(c, n, 150, y - 26, { z: 46, w: 800, a: f }); tx(c, s, 150, y + 30, { z: 34, col: C.g, a: f }); });
    R.forEach(([n, s, y], i) => { const f = B(t, [1.9, 2, 3.5, 3.8][i]); const k = i === 1; box(c, 1180, y - 58, 630, 116, { f, st: k ? C.k : C.l, lw: k ? 4 : 2 }); tx(c, n, 1215, y - 20, { z: 40, w: 750, a: f, col: k ? C.k : C.t }); tx(c, s, 1215, y + 26, { z: 32, col: C.g, a: f }); });
  };

  // ===== straighten
  S.straight = (c, t) => {
    [["Stretch the contrast", "16-bit heat becomes visible", 1.8], ["Undo the lens", "straight lines become straight", 4], ["Level the tilt", "as if looking straight down", 6.8], ["Turn it north up", "like the map", 9.2], ["Compare", "the tracks now run on into the map", 12]].forEach(([a, b, d], k) => { const y = 345 + k * 124, on = t >= d, f = E(t, d, .5); al(c, .28 + .72 * f, () => { ring(c, 144, y, 32, f > .5 ? C.k : C.g, 3); tx(c, String(k + 1), 144, y + 2, { al: "center", z: 32, w: 700, a: 1 - E(t, d + 1.2, .3) }); tick(c, 142, y, E(t, d + 1.3, .4)); tx(c, a, 205, y - 20, { z: 44, w: 750 }); tx(c, b, 205, y + 28, { z: 32, col: C.g }); }); });
    const a = E(t, 9, .4), n = E(t, 9.2, 1.8), nx = 1760, ny = 400; al(c, a, () => { ring(c, nx, ny, 50, C.l, 3); c.save(); c.translate(nx, ny); c.rotate(-X.mesh.ang * (1 - n)); ln(c, [[0, 30], [0, -34]], 1, C.k, 6); ln(c, [[-12, -18], [0, -36], [12, -18]], 1, C.k, 6); c.restore(); tx(c, "N", nx, ny - 76, { al: "center", z: 32, w: 800, col: C.k }); });
    const w = E(t, 12.6); tx(c, "Thermal", 993, 984, { z: 30, col: C.g, a: w }); tx(c, "Cartosat-3", 1667, 984, { z: 30, col: C.g, a: w, al: "right" });
  };


  // ===== terrain: which height sets the scale
  S.terrain = (c, t) => {
    const gy = x => 850 - 190 * Math.exp(-Math.pow((x - 1080) / 260, 2)) - 40 * Math.exp(-Math.pow((x - 560) / 150, 2)) + 6 * Math.sin(x / 60); const n = Math.round(1200 * E(t, .3, 1.4)), pts = []; for (let x = 110; x <= 110 + n; x += 8) pts.push([x, gy(x)]);
    if (pts.length > 1) { c.fillStyle = "#EDF2F3"; c.beginPath(); c.moveTo(110, 940); pts.forEach(p => c.lineTo(...p)); c.lineTo(pts.at(-1)[0], 940); c.fill(); ln(c, pts, 1, C.g, 4); }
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
    for (let i = 0; i < 12; i++) { const X = 720 + (i % 4) * 275, Y = 330 + (i / 4 | 0) * 200, f = B(t, 1.6 + i * .07, .5), on = Math.floor(scan) === i, win = t > 5.4 && i === best; if (f <= 0) continue; c.save(); c.globalAlpha = cl(f) * (t > 5.4 && !win ? .35 : 1); const u = (i % 4) * 480 + 40, vv = (i / 4 | 0) * 640 + 60; c.drawImage(im.near, u, vv, 480, 300, X, Y, 250, 120); code(c, i === best ? v0 : bars(i + 11), X, Y + 126, 250, 48, 1, win || on ? C.k : "#5E6C68"); if (on || win) { c.strokeStyle = C.k; c.lineWidth = win ? 6 : 3; c.strokeRect(X - 4, Y - 4, 258, 184); } c.restore(); }
    up(c, "every map window has one too", 720, by + 590, t, 2.2, { col: C.g, z: 34 }); up(c, "Closest vectors rank first.", 1380, by + 590, t, 5.6, { w: 700, col: C.k, z: 34 });
  };

  // ===== vote
  S.vote = (c, t) => {
    const lists = [["Tokens", "ABCD"], ["BoQ + MegaLoc", "BAEF"], ["Edges, fine", "AGBH"], ["Edges, coarse", "CAJB"], ["Structural", "AKCL"]], col = { A: C.k, B: "#1C211F", C: C.g };
    lists.forEach(([, s], i) => { const j = s.indexOf("A"), p = bez([110 + i * 210 + 170, 447 + j * 118], [1380, 447], 30); ln(c, p, E(t, 2.6 + i * .2, .8), rgba(C.k, .55), 3); });
    lists.forEach(([n, s], i) => { const x = 110 + i * 210; const f = O(t, .3 + i * .15); tx(c, n, x + 85, 350, { al: "center", z: i === 1 ? 25 : 28, a: f, col: C.g }); [...s].forEach((k, j) => { const g = B(t, .5 + i * .15 + j * .1, .45), y = 400 + j * 118, hot = k === "A" && t > 2.2; box(c, x, y, 170, 94, { f: g, fill: hot ? C.k : C.p, st: hot ? C.k : C.l }); tx(c, k, x + 85, y + 49, { al: "center", z: 42, w: 800, a: g, col: hot ? C.bg : col[k] || "#5F6D6A" }); }); });
    [["A", 1], ["B", .62], ["C", .45], ["…", .2]].forEach(([k, w], i) => { const f = B(t, 3.6 + i * .25), y = 400 + i * 118; box(c, 1380, y, 110, 94, { f, fill: i ? C.p : C.k, st: i ? C.l : C.k }); tx(c, k, 1435, y + 49, { al: "center", z: 42, w: 800, a: f, col: i ? C.t : C.bg }); c.fillStyle = i ? "#667C85" : C.k; c.fillRect(1510, y + 22, 300 * w * E(t, 3.8 + i * .25, .8), 50); });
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
    for (let i = 0; i <= n; i++) for (const x of [x1, x2]) { const f = E(t, .8, .8); ln(c, [[x + i * cs, y], [x + i * cs, y + s]], f, "rgba(9,12,9,.22)", 1.5); ln(c, [[x, y + i * cs], [x + s, y + i * cs]], f, "rgba(9,12,9,.22)", 1.5); }
    const run = t < 40 ? Math.max(0, t - 1.8) : 2.4, cyc = run % 3.2, qs = [[4, 3], [2, 4], [5, 2]], [qi, qj] = qs[(run / 3.2 | 0) % 3], [ri, rj] = toMap(qi, qj), q = [x1 + (qi + .5) * cs, y + (qj + .5) * cs], r = [x2 + (ri + .5) * cs, y + (rj + .5) * cs];
    if (t > 1.6) { c.strokeStyle = C.k; c.lineWidth = 5; c.strokeRect(q[0] - cs / 2, q[1] - cs / 2, cs, cs); for (let k = 0; k < n * n; k++) { const i = k % n, j = k / n | 0, f = cl(cyc * 1.1 - (i + j) * .05), keep = i === ri && j === rj; const fade = keep ? 1 : 1 - E(cyc, 1.5, .5); if (fade > .01) ln(c, [q, [x2 + (i + .5) * cs, y + (j + .5) * cs]], f, keep && cyc > 1.5 ? C.k : `rgba(140,198,63,${.17 * fade})`, keep && cyc > 1.5 ? 5 : 2); } if (cyc > 1.6) { c.strokeRect(r[0] - cs / 2, r[1] - cs / 2, cs, cs); } }
    tx(c, "Thermal photo", x1, 785, { col: C.g, z: 34, a: E(t, .6) }); tx(c, "Map, same scale", x2, 785, { col: C.g, z: 34, a: E(t, .8) });
    [["Backbone", "describes each patch"], ["Coarse transformer", "finds each patch’s best partner"], ["RANSAC", "keeps matches that agree"]].forEach(([a, b], i) => { const Y = 350 + i * 150; const f = O(t, 1 + i * .8); tx(c, String(i + 1), 1210, Y + 4, { z: 72, w: 800, col: C.k, a: f, al: "center" }); up(c, a, 1260, Y - 20, t, 1 + i * .8, { z: 44, w: 750 }); up(c, b, 1260, Y + 32, t, 1.1 + i * .8, { z: 33, col: C.g }); });
  };

  // ===== the Thermal-SAT base
  const block = (c, x, y, w, h, n, st, f, sub) => { const k = st === "train"; box(c, x, y, w, h, { f, fill: k ? "rgba(72,107,25,.16)" : C.p, st: k ? C.k : C.l, lw: k ? 4 : 2 }); tx(c, n, x + w / 2, y + h / 2 - (sub ? 18 : 0), { al: "center", z: 34, w: 700, a: f }); if (sub) tx(c, sub, x + w / 2, y + h / 2 + 28, { al: "center", z: 28, a: f, col: k ? C.k : C.g }); };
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
      const cyc = t < 40 ? (t + i * .45) % 4.4 : 0, k = E(cyc, 1.5, .7) * (1 - E(cyc, 3.4, .7)), q = good.map((p, j) => [cx + mix(p[0], bad[i][j][0], k), cy + mix(p[1], bad[i][j][1], k)]); const ok = k < .5; c.fillStyle = ok ? "rgba(72,107,25,.16)" : "rgba(9,12,9,.08)"; c.beginPath(); q.forEach(p => c.lineTo(...p)); c.fill(); ln(c, [...q, q[0]], 1, ok ? C.k : C.t, 5); const mx = q.reduce((a, p) => a + p[0], 0) / 4, my = q.reduce((a, p) => a + p[1], 0) / 4; dot(c, mx, my, 7, ok ? C.k : C.t); if (i === 3) ln(c, [[mx, my], [mix(q[0][0], q[1][0], .5), mix(q[0][1], q[1][1], .5)]], 1, ok ? C.k : C.t, 4); c.restore(); ok ? tick(c, x + 360, 385, 1) : cross(c, x + 360, 385, 1);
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
    [["G", "where the camera looked", 1.7, C.t], ["h", "height above the ground", 3.1, C.t], ["θ", "camera tilt, from the metadata", 4, C.k]].forEach(([k, s, a, col], i) => { const y = 400 + i * 120; tx(c, k, 1200, y, { z: 64, w: 800, col, a: O(t, a) }); up(c, s, 1275, y, t, a, { z: 34 }); });
    const f = B(t, 6.4); box(c, 1180, 740, 630, 120, { f, st: C.k, lw: 3 }); tx(c, "drone = G − h · tan θ", 1495, 803, { al: "center", z: 52, w: 750, a: f });
  };

  // ===== pose: two opinions about the tilt
  S.fuse = (c, t) => {
    const x0 = 160, x1 = 1120, y = 800, gs = (m, s, hgt, col, f, fill) => { c.save(); c.beginPath(); c.rect(x0, 320, (x1 - x0) * f, 520); c.clip(); c.beginPath(); for (let x = x0; x <= x1; x += 4) { const v = y - hgt * Math.exp(-Math.pow((x - m) / s, 2) / 2); x === x0 ? c.moveTo(x, v) : c.lineTo(x, v); } c.strokeStyle = col; c.lineWidth = 5; c.stroke(); if (fill) { c.lineTo(x1, y); c.lineTo(x0, y); c.fillStyle = fill; c.fill(); } c.restore(); };
    ln(c, [[x0, y], [x1, y]], E(t, .2, .8), C.g, 3); tx(c, "camera tilt", x1, y + 48, { z: 34, col: C.g, al: "right", a: E(t, .6) });
    const wob = t > 5 && t < 40 ? Math.sin((t - 5) * 1.1) : 0, si = 95, sp = 105 + wob * 55, w = si * si / (si * si + sp * sp), mi = 420, mp = 820, mf = mix(mi, mp, w), sf = Math.sqrt(1 / (1 / si / si + 1 / sp / sp));
    gs(mi, si, 30000 / si, C.g, E(t, .8, 1)); gs(mp, sp, 30000 / sp, C.t, E(t, 2, 1)); gs(mf, sf, 30000 / sf, C.k, E(t, 3.6, 1), "rgba(72,107,25,.18)"); if (t > 3.8) ln(c, [[mf, y], [mf, y - 30000 / sf]], E(t, 4, .5), C.k, 3, [8, 8]);
    tx(c, "Metadata", mi - 110, y - 345, { z: 40, w: 700, col: C.g, a: E(t, 1.2), al: "center" }); tx(c, "Match", mp + 110, y - 345, { z: 40, w: 700, a: E(t, 2.4), al: "center" }); tx(c, "blend", mf, y - 30000 / sf - 34, { z: 40, w: 800, col: C.k, a: E(t, 4.2), al: "center" });
    [["Metadata tilt", "logged with every photo", 1, C.g], ["Match tilt", "solved from matches on 3D terrain", 2.2, C.t], ["Blend", "the surer one counts for more", 3.8, C.k]].forEach(([a, b, d, col], i) => { const Y = 400 + i * 150; up(c, a, 1230, Y, t, d, { z: 48, w: 800, col }); up(c, b, 1230, Y + 54, t, d + .1, { z: 29, col: C.g }); });
  };

  // ===== pose: the example frame (marker positions read off the report's Fig. 19)
  S.walk = (c, t) => {
    const s = 640, X = 110, Y = 300, k = s / 58, o = [X + s / 2, Y + s / 2], p = (e, n) => [o[0] + e * k, o[1] - n * k]; c.save(); c.beginPath(); c.rect(X, Y, s, s); c.clip(); const z = mix(1.6, 1, E(t, 0, 1.6)); c.translate(...o); c.scale(z, z); c.translate(-o[0], -o[1]); cover(c, im.zoom, X, Y, s, s, E(t, .1) * .6); c.restore();
    const G = p(-2.78, 10.85), I = p(-1.3, 1.5), F = p(-.35, 3.2); ring(c, ...o, 8.15 * k, C.t, 3, [10, 9], E(t, 1.2, .9)); const f0 = B(t, 1); ln(c, [[o[0] - 13 * f0, o[1]], [o[0] + 13 * f0, o[1]]], f0, C.t, 4); ln(c, [[o[0], o[1] - 13 * f0], [o[0], o[1] + 13 * f0]], f0, C.t, 4);
    const g = B(t, 2.4); dot(c, ...G, 15 * g, C.t); ring(c, ...G, 15 * g, C.bg, 3); arrow(c, [G[0], G[1] + 16], [I[0], I[1] - 10], E(t, 3.8, .9), "#1C211F", 4); dot(c, ...I, 11 * B(t, 4.6), "#1C211F"); ln(c, [I, F], E(t, 5.8, .5), C.k, 4); dot(c, ...F, 17 * B(t, 6.2), C.k); ring(c, ...F, 17 * B(t, 6.2), C.bg, 3); if (t > 6.6 && t < 40) ring(c, ...F, 17 + pulse(t) * 34, rgba(C.k, 1 - pulse(t)), 4);
    [["+", "True drone position", "dashed circle: full score", 1, C.t], ["●", "Ground point G", "outside the circle", 2.4, C.t], ["●", "After the metadata step", "inside the circle", 4.4, "#1C211F"], ["●", "Final answer, tilt blended", "still inside: full score", 6.2, C.k]].forEach(([m, a, b, d, col], i) => { const y = 350 + i * 148; tx(c, m, 880, y, { z: 52, w: 800, col, al: "center", a: O(t, d) }); up(c, a, 940, y, t, d, { z: 48, w: 750, col: i === 3 ? C.k : C.t }); up(c, b, 940, y + 52, t, d + .1, { z: 34, col: C.g }); });
  };

  // ===== board: overlap
  S.gantt = (c, t) => {
    const x0 = 330, u = 168, row = (y, n, a) => tx(c, n, 110, y + 32, { z: 38, w: 600, a }), bar = (x, y, w, col, f, s, tc) => { if (f <= 0) return; c.fillStyle = col; c.beginPath(); c.roundRect(x, y, Math.max(w * f - 4, 1), 64, 4); c.fill(); tx(c, s, x + w / 2 - 2, y + 34, { al: "center", z: 30, w: 600, col: tc, a: f > .8 ? 1 : 0 }); };
    up(c, "Before: each waits for the other", 110, 350, t, .3, { z: 40, w: 700, col: C.g }); row(400, "GPU", E(t, .4)); row(480, "CPU", E(t, .4));
    for (let i = 0; i < 4; i++) { const a = .7 + i * .7; bar(x0 + i * u * 2, 400, u, "#151917", E(t, a, .35), "match", C.bg); bar(x0 + i * u * 2 + u, 480, u, "#5E6B67", E(t, a + .35, .35), "RANSAC", C.t); } ln(c, [[x0 + 8 * u, 390], [x0 + 8 * u, 556]], E(t, 3.5, .4), C.g, 4);
    up(c, "Now: the GPU moves on to the next window", 110, 660, t, 3.8, { z: 40, w: 700, col: C.k }); row(710, "GPU", E(t, 3.9)); row(790, "CPU", E(t, 3.9));
    for (let i = 0; i < 5; i++) { const a = 4.2 + i * .4; if (i < 4) bar(x0 + i * u, 710, u, C.k, E(t, a, .4), "match", C.bg); if (i) bar(x0 + i * u, 790, u, "#5E6B67", E(t, a, .4), "RANSAC", C.t); } ln(c, [[x0 + 5 * u, 700], [x0 + 5 * u, 866]], E(t, 6.2, .4), C.k, 4); arrow(c, [x0 + 8 * u, 780], [x0 + 5 * u + 14, 780], E(t, 6.5, .7), C.k, 5); tx(c, "time saved", x0 + 6.5 * u, 742, { al: "center", z: 38, w: 700, col: C.k, a: E(t, 6.9) });
  };
  // ================================================================ draft 5
  const pic = (c, i, x, y, w, h, f = 1, o = {}) => { if (f <= 0) return; const k = ek("img@" + (i.src || "").slice(-24) + "@" + Math.round(x) + "," + Math.round(y)), v = ovr(k); if (v) { if (v.hide && !window.EDITING) return; const s2 = v.k || 1; x += (v.dx || 0) - w * (s2 - 1) / 2; y += (v.dy || 0) - h * (s2 - 1) / 2; w *= s2; h *= s2; } c.save(); c.globalAlpha *= cl(f) * (v?.hide ? .3 : 1); c.translate(x + w / 2, y + h / 2); const kk = mix(.92, 1, f); c.scale(kk, kk); if (!window.PPTX_NOIMG) { o.s ? c.drawImage(i, ...o.s, -w / 2, -h / 2, w, h) : c.drawImage(i, -w / 2, -h / 2, w, h); } c.strokeStyle = o.st || C.l; c.lineWidth = 2; if (!o.nb) c.strokeRect(-w / 2, -h / 2, w, h); c.restore(); if (f > .5) mark(c, k, x, y, w, h, "img"); };
  const lab = (c, a, b, x, y, f, o = {}) => { tx(c, a, x, y, { z: o.z || 34, w: 700, a: f, al: o.al, col: o.col }); if (b) tx(c, b, x, y + (o.z || 34) * 1.12, { z: 28, col: C.g, a: f, al: o.al }); };
  const card5 = (c, x, y, w, h, a, b, f, on, subSize = 27) => { box(c, x, y, w, h, { f, st: on ? C.k : C.l, lw: on ? 3 : 2 }); tx(c, a, x + w / 2, y + h / 2 - (b ? 18 : 0), { al: "center", z: 34, w: 700, a: f }); if (b) tx(c, b, x + w / 2, y + h / 2 + 24, { al: "center", z: subSize, col: C.g, a: f }); };
  // little pictures that say what each ranker compares
  const icTok = (c, x, y, t) => { for (let i = 0; i < 16; i++) { c.fillStyle = (i === (t * 5 | 0) % 16) ? C.k : "rgba(140,198,63," + (.15 + .35 * Math.abs(Math.sin(i * 7.3))) + ")"; c.fillRect(x + (i % 4) * 20, y + (i / 4 | 0) * 20, 17, 17); } };
  const icEdge = (c, x, y, t) => { for (let i = 0; i < 9; i++) { const a = -i * Math.PI / 9, on = i === (t * 4 | 0) % 9; ln(c, [[x + 40 - 38 * Math.cos(a), y + 42 - 38 * Math.sin(a)], [x + 40 + 38 * Math.cos(a), y + 42 + 38 * Math.sin(a)]], 1, on ? C.k : "rgba(72,107,25,.4)", on ? 5 : 3); } };
  const icVec = (c, x, y, t) => { for (let i = 0; i < 9; i++) { const h = 20 + 56 * Math.abs(Math.sin(i * 2.1 + 1)); c.fillStyle = i === (t * 4 | 0) % 9 ? C.k : "rgba(72,107,25,.45)"; c.fillRect(x + i * 9, y + 78 - h, 6, h); } };
  const bars3 = (c, x, y, n, f) => { for (let r = 0; r < n; r++) for (let i = 0; i < 3; i++) { c.fillStyle = `rgba(140,198,63,${.95 - i * .28})`; c.fillRect(x + r * 62, y + i * 22, (52 - i * 14) * cl(f), 14); } };

  // ----- the whole system

  // ----- coarse stage on our photo
  S.coarse = (c, t) => {
    const y0 = 500; pic(c, im.str, 110, y0 - 100, 250, 200, E(t, .3)); lab(c, "Thermal photo", "", 235, y0 + 138, E(t, .4), { al: "center" }); arrow(c, [372, y0], [432, y0], E(t, .9, .4)); cover(c, im.th, 440, y0 - 115, 228, 230, E(t, 1.2)); lab(c, "North up", "", 554, y0 + 138, E(t, 1.3), { al: "center" });
    const X0 = 770, L = [["Token search", "what each patch looks like", icTok, 1], ["Edge search", "CFOG at two scales + structural", icEdge, 3], ["Whole-view search", "BoQ + MegaLoc", icVec, 1]];
    L.forEach(([a, b, ic, n], i) => { const y = 310 + i * 150, f = B(t, 1.8 + i * .6, .5); ln(c, bez([676, y0], [X0 - 6, y + 62]), E(t, 1.6 + i * .6, .5), C.l, 3); box(c, X0, y, 640, 126, { f, st: C.l }); al(c, f, () => { ic(c, X0 + 24, y + 22, t); tx(c, a, X0 + 130, y + 46, { z: 36, w: 750 }); tx(c, b, X0 + 130, y + 88, { z: 27, col: C.g }); bars3(c, X0 + 640 - 24 - n * 62 + 10, y + 38 - 22 + 8, n, E(t, 2.4 + i * .6)); }); const p = bez([X0 + 646, y + 62], [1500, y0], 20); ln(c, p, E(t, 3.8 + i * .15, .6), C.k, 3); flow(c, p, t, 6 + i * .3); });
    const f = B(t, 4.6); dot(c, 1556, y0, 56 * f, C.p); ring(c, 1556, y0, 56 * f, C.k, 4); tx(c, "vote", 1556, y0 + 2, { al: "center", z: 34, w: 700, a: f }); arrow(c, [1620, y0], [1660, y0], E(t, 5, .3)); const g = E(t, 5.2); cover(c, im.mid, 1668, y0 - 95, 190, 190, g * .7, 500, 500, 1048, 1048); al(c, g, () => W.peaks.forEach(([e, n], i) => { const x = 1763 + e * .023, y = y0 - n * .023; if (Math.abs(x - 1763) < 90 && Math.abs(y - y0) < 90) dot(c, x, y, i ? 5 : 10, i ? C.t : C.k); })); lab(c, "30 places", "", 1763, y0 + 138, g, { al: "center" });
    up(c, "Three independent ways to look. Five ranked lists. One vote.", 110, 830, t, 5.8, { z: 42, w: 600 }); up(c, "Each fails on different photos, so together they miss less.", 110, 890, t, 6.3, { z: 36, col: C.g });
  };

  // ----- 18 versions
  S.vers = (c, t) => {
    const ox = [160, 1010]; ["as seen", "inverted: heat can flip dark and bright"].forEach((n, k) => up(c, n, ox[k] + 90, 345, t, .5 + k * 2.2, { z: 34, w: 600, col: k ? C.t : C.t }));
    for (let k = 0; k < 2; k++) for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) { const f = B(t, .7 + k * 2.2 + (r * 3 + q) * .12, .45), x = ox[k] + 190 + q * 240, y = 470 + r * 170, s = [.88, 1, 1.12][r] * 156, win = k === 0 && r === 1 && q === 1, w = win ? E(t, 5.4, .4) : 0; if (f <= 0) continue; c.save(); c.globalAlpha = cl(f) * (t > 5.4 && !win ? mix(1, .5, E(t, 5.4, .5)) : 1); c.translate(x, y); c.rotate((q - 1) * 10 * Math.PI / 180); if (k) c.filter = "grayscale(1) invert(1)"; else c.filter = "grayscale(1)"; c.drawImage(im.th, -s / 2, -s / 2, s, s); c.restore(); if (w) ring(c, x, y, 92 * w, C.k, 5); }
    [0, 1].forEach(k => ["−10°", "0°", "+10°"].forEach((n, q) => tx(c, n, ox[k] + 190 + q * 240, 386, { al: "center", z: 26, col: C.g, a: E(t, 1 + k * 2.2) }))); ["× 0.93", "× 1", "× 1.07"].forEach((n, r) => tx(c, n, ox[0] - 50, 470 + r * 170, { z: 28, col: C.g, a: E(t, 1.2) }));
  };

  // ----- CFOG on our photo
  S.cfog = (c, t) => {
    const s = 250, y = [340, 630]; [["Photo", im.cfp, "pe"], ["Map", im.cfm, "me"]].forEach(([n, i, k], r) => { tx(c, n, 110, y[r] + s / 2, { z: 40, w: 750, a: E(t, .3) }); pic(c, i, 260, y[r], s, s, E(t, .3 + r * .2)); [0, 2, 4, 7].forEach((d, q) => pic(c, im[k + d], 600 + q * 305, y[r], s, s, E(t, 1.4 + q * .5 + r * .25))); });
    [0, 40, 80, 140].forEach((d, q) => { const f = E(t, 1.3 + q * .5), x = 600 + q * 305 + 30, a = (d - 90) * Math.PI / 180; ln(c, [[x - 18 * Math.cos(a), 312 - 18 * Math.sin(a)], [x + 18 * Math.cos(a), 312 + 18 * Math.sin(a)]], f, C.k, 5); tx(c, `edges at ${d}°`, x + 40, 313, { z: 28, col: C.g, a: f }); }); arrow(c, [525, 616], [585, 616], E(t, 1.1, .4));
  };

  // ----- fusion, on the real map
  const toP = (x, y, s, hw) => (e, n) => [x + s / 2 + e / hw * s / 2, y + s / 2 - n / hw * s / 2];
  S.vote2 = (c, t) => {
    const x = 110, y = 300, s = 640, z = E(t, 4.6, 1.8), hw = Math.exp(mix(Math.log(1900), Math.log(260), z)), P = toP(x, y, s, hw), k = 2048 / 4000; c.save(); c.beginPath(); c.rect(x, y, s, s); c.clip(); const cx = 1024, half = hw * k; cover(c, hw < 500 ? im.near : im.mid, x, y, s, s, E(t, .2) * .75, ...(hw < 500 ? [1024 - hw / 520 * 1024, 1024 - hw / 520 * 1024, hw / 260 * 1024, hw / 260 * 1024] : [cx - half, cx - half, 2 * half, 2 * half]));
    W.peaks.slice(0, 20).forEach(([e, n], i) => { const f = B(t, 1 + (19 - i) * .04, .4), p = P(e, n); dot(c, ...p, (i ? 8 : 12) * f, C.t); }); X.cpk.forEach(([e, n], i) => { const f = B(t, 2.4 + (19 - i) * .04, .4), p = P(e, n), r = (i ? 10 : 15) * f; c.strokeStyle = C.k; c.lineWidth = 4; c.strokeRect(p[0] - r, p[1] - r, 2 * r, 2 * r); });
    const g = P(-4, 12), q = E(t, 4, .5); if (q) ring(c, ...g, mix(120, 46, q), C.k, 5); c.restore(); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(x, y, s, s);
    const R0 = 850; al(c, E(t, 1), () => { dot(c, R0, 345, 10, C.t); tx(c, "Token search’s top 20", R0 + 40, 347, { z: 38, w: 650 }); }); al(c, E(t, 2.4), () => { c.strokeStyle = C.k; c.lineWidth = 4; c.strokeRect(R0 - 11, 404, 22, 22); tx(c, "Edge search’s top 20", R0 + 40, 417, { z: 38, w: 650 }); });
    up(c, "They agree on almost nothing,", R0 - 12, 510, t, 3.4, { z: 46, w: 750 }); up(c, "except the right place.", R0 - 12, 568, t, 4, { z: 46, w: 750, col: C.k });
    up(c, "Votes per list", R0 - 12, 680, t, 6.2, { z: 32, col: C.g }); [["Tokens", 2], ["Whole view", 2], ["Edges × 3", 3]].forEach(([n, w], i) => { const yy = 735 + i * 62, f = E(t, 6.4 + i * .25, .6); tx(c, n, R0 - 12, yy, { z: 34, a: f }); for (let j = 0; j < w; j++) { c.fillStyle = C.k; c.globalAlpha = f; c.fillRect(R0 + 210 + j * 92, yy - 20, 80, 40); c.globalAlpha = 1; } }); up(c, "A place earns more from each list that ranks it high.", R0 - 12, 922, t, 7.4, { z: 32, col: C.g });
  };

  // ----- four windows (our matcher, run on our photo)
  const wins = X.win.map(w => ({ ...w, n: w.p.filter(p => p[4]).length }));
  S.win = (c, t) => {
    const x = 110, y = 300, s = 640, k = s / 895; cover(c, im.crop, x, y, s, s, E(t, .2) * .8); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(x, y, s, s); cover(c, im.th, 820, 330, 300, 304, E(t, .5)); lab(c, "Our photo", "", 970, 672, E(t, .6), { al: "center" });
    wins.slice(0, 3).forEach((w, i) => { const a = 1.6 + i * 2, f = E(t, a, .5), on = t > a && (i === 2 || t < a + 2), ok = i === 2; if (f <= 0) return; c.strokeStyle = ok ? C.k : C.t; c.globalAlpha = on ? f : .25; c.lineWidth = on ? 6 : 3; c.strokeRect(x + w.x * k, y + w.y * k, 640 * k, 480 * k); c.globalAlpha = 1; if (on) w.p.forEach((p, j) => { if (p[4] || j % 3 === 0) dot(c, x + p[2] * k, y + p[3] * k, p[4] ? 4 : 2.5, p[4] ? C.k : "rgba(9,12,9,.5)"); }); });
    ["Window 1", "Window 2", "Window 3", "Window 4"].forEach((n, i) => { const yy = 372 + i * 130, a = 1.6 + i * 2, f = i < 3 ? E(t, a + .5, .6) : E(t, 8, .5), ok = i === 2; tx(c, n, 1210, yy, { z: 40, w: 700, a: f, col: ok ? C.k : C.t }); if (i < 3) { c.fillStyle = ok ? C.k : "#57665E"; c.fillRect(1210, yy + 30, Math.max(6, 560 * wins[i].n / 626 * f), 30); if (t > a + 1.1) ok ? tick(c, 1780, yy + 2, E(t, a + 1.1, .4)) : cross(c, 1780, yy + 2, E(t, a + 1.1, .4), C.g); } else tx(c, "not needed", 1440, yy + 2, { z: 34, col: C.g, a: f }); });
    up(c, "Bars: how many matched points agree. Enough, and we stop.", 820, 900, t, 8.2, { z: 34, col: C.g });
  };

  // ----- one patch against all (real scores)
  S.patch = (c, t) => {
    const w = wins[2], x1 = 110, y = 320, s1 = 520, k1 = s1 / 416, x2 = 800, k2 = 1.04, W2 = 640 * k2, H2 = 480 * k2; cover(c, im.th, x1, y, 404 * k1, 409 * k1, E(t, .2)); cover(c, im.crop, x2, y, W2, H2, E(t, .4) * .38, w.x, w.y, 640, 480); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(x2, y, W2, H2);
    const u = t < 40 ? Math.max(0, t - 1.2) : 1.6, n = (u / 2.8 | 0) % X.heat.length, v = u % 2.8, h = X.heat[n]; if (t > 1.2) { const a = cl(v * 3) * (1 - E(v, 2.5, .3)), p = [x1 + (h.p0[0] + 4) * k1, y + (h.p0[1] + 4) * k1], q = [x2 + (h.p1[0] - w.x + 4) * k2, y + (h.p1[1] - w.y + 4) * k2]; al(c, a, () => { c.imageSmoothingEnabled = true; c.drawImage(im["h" + n], x2, y, W2, H2); c.strokeStyle = C.k; c.lineWidth = 5; c.strokeRect(p[0] - 16, p[1] - 16, 32, 32); const g = E(v, .8, .4); ring(c, ...q, mix(90, 26, g), rgba(C.k, g), 5); ln(c, bez([p[0] + 18, p[1]], [q[0] - 28, q[1]]), E(v, .9, .6), rgba(C.k, .8), 3); }); }
    lab(c, "Pick a patch of the photo", "", x1 + 260, y + s1 + 44, E(t, .6), { al: "center" }); lab(c, "Glow: how well each map patch fits", "", x2 + W2 / 2, y + s1 + 44, E(t, 1.4), { al: "center" });
    [["Real scores", "from our matcher"], ["8 × 8 pixels", "is one patch"], ["Best both ways", "or it is dropped"]].forEach(([a, b], i) => lab(c, a, b, 1510, 370 + i * 160, O(t, 2 + i * .7), { z: 40, col: i === 2 ? C.k : C.t }));
  };

  // ----- matches: same colour = same place
  const hue = (x, y) => { const a = x / 404, b = y / 409; return `rgb(${Math.round(90 + 165 * a)},${Math.round(90 + 165 * (1 - b))},${Math.round(90 + 165 * b)})`; };
  S.inl = (c, t) => {
    const w = wins[2], x1 = 110, y = 300, k1 = 600 / 409, x2 = 830, k2 = 600 / 480, rs = E(t, 4, .9), b0 = w.x, b1 = w.y; cover(c, im.th, x1, y, 404 * k1, 600, E(t, .2) * mix(1, .45, E(t, .9, .6))); cover(c, im.crop, x2, y, 640 * k2, 600, E(t, .3) * mix(.9, .5, E(t, .9, .6)), b0, b1, 640, 480); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(x2, y, 640 * k2, 600);
    w.p.forEach((p, i) => { const f = cl((t - 1 - (i % 97) / 97 * 1.4) * 3); if (f <= 0) return; const a = p[4] ? 1 : 1 - rs * .999; if (a < .01) return; const col = hue(p[0], p[1]), r = (p[4] ? mix(4, 5.5, rs) : 4) * f; al(c, a, () => { dot(c, x1 + (p[0] + 4) * k1, y + (p[1] + 4) * k1, r, p[4] || rs < .05 ? col : C.t); dot(c, x2 + (p[2] - b0 + 4) * k2, y + (p[3] - b1 + 4) * k2, r, p[4] || rs < .05 ? col : C.t); }); });
    const R = 1650, txs = [["LoFTR", "features, mutual best pairs", 1.2, C.t], ["RANSAC", "fits a homography H", 4, C.t], ["Inliers", "consistent pairs", 5, C.k]]; txs.forEach(([a, b, d, col], i) => lab(c, a, "", R, 360 + i * 190, O(t, d), { z: 38, col }));
    txs.forEach(([a, b, d], i) => { b.split(" ").reduce((ls, wd) => { (ls.at(-1) + " " + wd).trim().length > 15 ? ls.push(wd) : ls[ls.length - 1] = (ls.at(-1) + " " + wd).trim(); return ls; }, [""]).forEach((l, j) => tx(c, l, R, 408 + i * 190 + j * 34, { z: 28, col: C.g, a: O(t, d + .1) })); });
  };

  // ----- proof: patch pairs
  S.proof = (c, t) => {
    const k = im.th.naturalWidth / 404, pk = [[104, 168, 352, 703], [120, 240, 360, 775], [160, 280, 400, 815], [200, 224, 440, 767], [232, 256, 472, 791]];
    pk.forEach((p, i) => { const x = 250 + i * 320, a = .5 + i * .5, sz = 270, hw = 34; pic(c, im.th, x, 330, sz, sz, E(t, a), { s: [(p[0] + 4 - hw) * k, (p[1] + 4 - hw) * k, 2 * hw * k, 2 * hw * k] }); pic(c, im.crop, x, 630, sz, sz, E(t, a + .25), { s: [p[2] + 4 - hw, p[3] + 4 - hw, 2 * hw, 2 * hw] }); for (const y of [330, 630]) { const f = E(t, a + .6, .4); ln(c, [[x + sz / 2 - 16 * f, y + sz / 2], [x + sz / 2 + 16 * f, y + sz / 2]], f, C.k, 4); ln(c, [[x + sz / 2, y + sz / 2 - 16 * f], [x + sz / 2, y + sz / 2 + 16 * f]], f, C.k, 4); } });
    tx(c, "Photo", 110, 465, { z: 38, w: 750, a: E(t, .3) }); tx(c, "Map", 110, 765, { z: 38, w: 750, a: E(t, .5) });
  };

  // ----- what is trained
  S.ckpt = (c, t) => {
    const cols = [720, 1070, 1420], R = [["MINIMA-LoFTR", "public model", ["", null, ""], .5], ["Thermal-SAT base", "tuned on Thermal-UAV pairs", ["", null, "t"], 1.8], ["High-altitude backbone-FT", "1 km and above", ["t", null, "t"], 3.4], ["Low-altitude adapter", "below 1 km", ["", "t", ""], 5]];
    ["Backbone", "Adapter", "Coarse transformer"].forEach((n, i) => tx(c, n, cols[i] + 155, 330, { al: "center", z: 32, w: 600, col: C.g, a: E(t, .4) })); ["describes patches", "", "compares patches"].forEach((n, i) => n && tx(c, n, cols[i] + 155, 366, { al: "center", z: 25, col: C.g, a: E(t, .4) }));
    R.forEach(([a, b, st, d], i) => { const y = 400 + i * 132, f = O(t, d); tx(c, a, 130, y + 34, { z: 38, w: 800, a: f, col: i === 1 ? C.k : C.t }); tx(c, b, 130, y + 76, { z: 28, col: C.g, a: f }); ln(c, [[cols[0] + 310, y + 50], [cols[2], y + 50]], E(t, d + .3, .5), C.l, 3); st.forEach((v, j) => { if (v === null) return; const on = v === "t", txt = i === 0 ? "as published" : on ? (i === 2 && j === 0 ? "upper layers trained" : "trained") : i === 2 || i === 3 ? "from the base" : "kept"; block(c, cols[j], y, 310, 100, "", on ? "train" : "", B(t, d + .2 + j * .2)); tx(c, txt, cols[j] + 155, y + 52, { al: "center", z: 30, w: on ? 700 : 400, col: on ? C.k : C.g, a: O(t, d + .3 + j * .2) }); }); if (i === 1 || i === 2 || i === 3) { } });
    ln(c, [[112, 586], [112, 846]], E(t, 3.2, 1), C.k, 4); [716, 846].forEach(y => ln(c, [[112, y], [126, y]], E(t, 3.8, .4), C.k, 4));
  };

  // ----- why this matcher (report Fig. 13)
  S.scat = (c, t) => {
    const X0 = 190, Y0 = 860, X1 = 1330, lx = v => X0 + (Math.log(v) - Math.log(14)) / (Math.log(66) - Math.log(14)) * (X1 - X0), ly = v => Y0 - (v - 2) / 7.4 * 540; ln(c, [[X0, 320], [X0, Y0], [X1, Y0]], E(t, .2, .8), C.g, 3); tx(c, "points per pair, out of 10", X0 + 14, 318, { z: 28, col: C.g, a: E(t, .5) }); tx(c, "slower →", X1, Y0 + 36, { z: 28, col: C.g, a: E(t, .5), al: "right" }); tx(c, "time per pair", X0, Y0 + 36, { z: 28, col: C.g, a: E(t, .5) });
    [["MINIMA-XoFTR", 48, 2.67], ["EDM", 17, 3.15], ["ALIKED + LightGlue", 38, 3.45], ["MINIMA-ELoFTR", 58, 3.7]].forEach(([n, a, b], i) => { const f = B(t, .8 + i * .3); dot(c, lx(a), ly(b), 12 * f, C.g); tx(c, n, lx(a) + (a > 50 ? 10 : 22), ly(b) - (a > 50 ? 34 : 0), { z: 28, col: C.g, a: f, al: a > 50 ? "right" : "left" }); });
    const P = [["Pretrained MINIMA-LoFTR", 29, 4.64], ["Thermal-SAT base", 28, 6.87], ["Our two matchers", 20, 8.73]].map(([n, a, b]) => [n, lx(a), ly(b)]); P.forEach(([n, x, y], i) => { const d = 2.4 + i * 1.2, f = B(t, d); if (i) arrow(c, [P[i - 1][1], P[i - 1][2] - 18], [mix(P[i - 1][1], x, .93), mix(P[i - 1][2], y, .9)], E(t, d - .5, .6), C.k, 4); dot(c, x, y, (i === 2 ? 20 : 15) * f, i === 2 ? C.k : C.t); tx(c, n, x + 34, y, { z: i === 2 ? 40 : 34, w: 750, a: f, col: i === 2 ? C.k : C.t }); });
    [["Higher is better", "more accurate"], ["Further left is better", "faster"]].forEach(([a, b], i) => lab(c, a, b, 1430, 400 + i * 130, O(t, 1 + i * .5), { z: 36 })); up(c, "Pairs kept out of training,", 1430, 720, t, 5.4, { z: 30, col: C.g }); up(c, "matcher tested on its own", 1430, 760, t, 5.5, { z: 30, col: C.g });
  };

  // ----- ladder
  S.ladder = (c, t) => {
    const R = [["Top places", "the shortlist’s first nine"], ["Re-crop", "a near miss? cut the map tighter, try again"], ["Rescue", "few points, but edges match sharply? accept"], ["Deeper list", "places 10 to 30, while time remains"]];
    R.forEach(([a, b], i) => { const x = 110 + i * 70, y = 320 + i * 125, f = B(t, .4 + i * 1.1); box(c, x, y, 1060, 104, { f }); tx(c, String(i + 1), x + 50, y + 54, { al: "center", z: 52, w: 800, col: C.k, a: f }); tx(c, a, x + 105, y + 54, { z: 40, w: 750, a: f }); tx(c, b, x + 355, y + 54, { z: 32, col: C.g, a: f }); ln(c, [[x + 1068, y + 52], [1560, y + 52]], E(t, 5.2 + i * .15, .5), C.k, 3); if (i) ln(c, [[x - 35, y - 21], [x - 35, y + 52], [x, y + 52]], E(t, i * 1.1, .4), C.g, 3); });
    const g = B(t, 5.8); box(c, 1560, 340, 250, 440, { f: g, st: C.k, lw: 3, fill: "rgba(72,107,25,.1)" }); tx(c, "Answer", 1685, 560, { al: "center", z: 48, w: 800, col: C.k, a: g }); const h = B(t, 6.6); arrow(c, [355, 805], [355, 852], E(t, 6.4, .3), C.g, 3); box(c, 320, 858, 420, 88, { f: h, dash: [8, 8], fill: null, st: C.g }); tx(c, "No match", 530, 904, { al: "center", z: 40, w: 700, col: C.g, a: h }); up(c, "First one to pass wins.", 1685, 830, t, 6, { al: "center", z: 27, col: C.g });
  };

  // ----- example position, drawn to be told apart (positions read off the report's Fig. 19)
  S.walk = (c, t) => {
    const s = 660, x = 110, y = 290, hw = mix(29, 14.5, E(t, .8, 1.6)), k = s / 2 / hw, o = [x + s / 2, y + s / 2 - 0], cy = 3.5, p = (e, n) => [o[0] + e * k, o[1] - (n - cy) * k]; c.save(); c.beginPath(); c.rect(x, y, s, s); c.clip(); const iz = 900 / 58, q = [(29 - hw) * iz, (29 - hw - cy) * iz, 2 * hw * iz, 2 * hw * iz]; cover(c, im.zoom, x, y, s, s, E(t, .1) * .38, ...q);
    const T0 = p(0, 0); ring(c, ...T0, 8.15 * k, C.t, 3, [12, 10], E(t, 2.4, .9)); tx(c, "full score", T0[0] + 8.15 * k * .72, T0[1] + 8.15 * k * .72 - 60, { z: 28, col: C.t, a: E(t, 3), al: "center" }); const mark = (e, n, l, a, col, dx, dy, r = 7) => { const q = p(e, n), f = B(t, a); dot(c, ...q, r * f, col); if (l) tx(c, l, q[0] + dx, q[1] + dy, { z: 32, w: 750, col, a: f, al: dx < 0 ? "right" : "left" }); return q; };
    const cr = B(t, 2); ln(c, [[T0[0] - 12 * cr, T0[1]], [T0[0] + 12 * cr, T0[1]]], cr, C.t, 4); ln(c, [[T0[0], T0[1] - 12 * cr], [T0[0], T0[1] + 12 * cr]], cr, C.t, 4); tx(c, "truth", T0[0] + 22, T0[1] + 26, { z: 32, w: 750, a: cr });
    const G = mark(-2.78, 10.85, "G", 3.4, C.t, -20, 0), I = p(-1.3, 1.39), F = p(-.35, 3.2); arrow(c, [G[0] + 1, G[1] + 12], [I[0] - 2, I[1] - 12], E(t, 4.8, .8), C.g, 3); mark(-1.3, 1.39, "metadata", 5.6, "#2B322F", -20, 8); ln(c, [I, F], E(t, 6.8, .5), C.k, 3); mark(-.35, 3.2, "final", 7.3, C.k, 20, -14, 9); c.restore(); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(x, y, s, s);
    [["G: where the camera looked", "11 m off", 3.4, C.t], ["After the metadata step", "2 m off", 5.6, "#2B322F"], ["Final, tilt blended", "3 m off, full score", 7.3, C.k]].forEach(([a, b, d, col], i) => { const yy = 400 + i * 180, f = O(t, d); dot(c, 870, yy, 11 * f, col); tx(c, a, 915, yy, { z: 46, w: 750, a: f, col: i === 2 ? C.k : C.t }); tx(c, b, 915, yy + 54, { z: 36, col: C.g, a: f }); });
  };

  // ----- time budget, stage by stage
  S.budget = (c, t) => {
    const u = 1500 / 30, x = 250, rows = [["First", [["Token search", 11, "#57665E"], ["Edges", 6.6, "#65786F"], ["Fine matching", 7.6, "#4A544E"]], .4], ["Final", [["Token search", 4.1, C.k], ["Edges", 3.9, "#6E9C33"], ["", 1.3, "#4F7026"], ["Fine matching", 4.4, "#4F7916"]], 2.6]];
    rows.forEach(([n, st, d], r) => { const y = 400 + r * 210; tx(c, n, 110, y + 55, { z: 42, w: 750, a: E(t, d) }); let px = x; st.forEach(([l, v, col], i) => { const f = E(t, d + .3 + i * .45, .6), w = v * u; c.fillStyle = col; c.fillRect(px, y, Math.max(0, w * f - 3), 110); if (l && f > .9) tx(c, l, px + w / 2, y + 56, { al: "center", z: w < 200 ? 26 : 30, w: 600, col: r ? C.bg : C.t }); px += w; }); });
    ln(c, [[x + 28.5 * u, 350], [x + 28.5 * u, 760]], E(t, .3, .6), C.t, 4, [10, 8]); tx(c, "we answer by 28.5 s", x + 28.5 * u - 16, 345, { al: "right", z: 30, a: E(t, .6) }); up(c, "The final version even adds whole-view search (dark green).", 250, 850, t, 5, { z: 38, w: 600 }); up(c, "The time it frees goes to checking more places.", 250, 905, t, 5.5, { z: 36, col: C.g });
  };
  // ===================================================================== draft 8 scenes
  const colHead = (c, n, a, b, x, y, t, d) => { const f = O(t, d, .45); tx(c, n, x, y, { z: 30, m: 1, col: C.k, a: f }); tx(c, a, x, y + 52, { z: 50, w: 800, a: f, dy: (1 - f) * 20 }); if (b) tx(c, b, x, y + 100, { z: 28, col: C.g, a: f }); };
  const wrapTx = (c, s, x, y, w, o = {}) => { const k = ek(s), v = ovr(k); o = { ...o }; if (v) { if (v.hide && !window.EDITING) return 1; if (v.t != null) s = v.t; o.z = (o.z || 28) * (v.k || 1); if (o.lh) o.lh *= v.k || 1; x += v.dx || 0; y += v.dy || 0; if (v.col) o.col = v.col; w *= v.k || 1; } c.font = `${o.w || 400} ${o.z || 28}px Archivo`; const out = []; s.split(" ").forEach(wd => { const l = out.length ? out[out.length - 1] + " " + wd : wd; if (out.length && c.measureText(l).width > w) out.push(wd); else out[out.length ? out.length - 1 : 0] = l; }); const lh = o.lh || (o.z || 28) * 1.28; WRAP++; out.forEach((l, i) => tx(c, l, x, y + i * lh, o)); WRAP--; if ((o.a ?? 1) > .3) mark(c, k, x, y - (o.z || 28) * .62, w, out.length * lh, "text", { s, z: o.z || 28, fw: o.w || 400, col: o.col || C.t, ta: "left", para: true, lines: out, lh, ax: x, ay: y }); return out.length; };
  const trainBox = (c, x, y, w, h, head, lines, f) => { box(c, x, y, w, h, { f, fill: "rgba(72,107,25,.07)", st: "#3F5226" }); if (f <= .05) return; tx(c, head, x + 22, y + 34, { z: 22, m: 1, col: C.k, a: f }); let yy = y + 78; lines.forEach(([s, col]) => { yy += wrapTx(c, s, x + 22, yy, w - 44, { z: 27, col: col || C.t, a: f }) * 35 + 10; }); };

  // ----- coarse retrieval, three rankers side by side (no heading)

  // ----- candidate selection: vote + z, then the diagonal looks

  // ----- LoFTR: more accurate and faster; and what it does

  // ----- one matcher per height band; window by window, then RANSAC


  // ----- answer correction: geometry, the two tilts, the blend, and what it buys
  S.corr = (c, t) => {
    // geometry (left): step back from G to the nadir; then where the metadata-only answer lands vs the blended one (HyTES Winelands medians)
    const gy = 690, D = [260, 330], G = [690, gy], T = [260, gy], kpm = 8, M = [T[0] + 41 * kpm, gy], Bp = [T[0] + 26.4 * kpm, gy];
    ln(c, [[110, gy], [730, gy]], E(t, .2, .6), C.g, 3); drone(c, ...D, .9, -.2 * E(t, .4, .6), C.t, t);
    ln(c, [[D[0] + 10, D[1] + 18], G], E(t, .7, .6), C.t, 3); const g = B(t, 1.3); dot(c, ...G, 11 * g, C.t); tx(c, "G", G[0], gy + 36, { z: 32, w: 800, a: g, al: "center" });
    ln(c, [[D[0], D[1] + 24], T], E(t, 1.5, .6), C.g, 3, [10, 10]); tx(c, "h", D[0] - 30, 520, { z: 38, w: 700, a: E(t, 1.8) });
    c.save(); c.strokeStyle = C.k; c.lineWidth = 4; c.beginPath(); c.arc(D[0], D[1] + 18, 100, Math.PI / 2, Math.PI / 2 - .79 * E(t, 2, .5), true); c.stroke(); c.restore(); tx(c, "θ", D[0] + 48, D[1] + 138, { z: 36, w: 700, col: C.k, a: E(t, 2.2) });
    const tf = B(t, 2.4); ring(c, ...T, 15 * tf, C.t, 3); tx(c, "true nadir", T[0], gy + 36, { z: 20, w: 750, a: tf, al: "center" });
    // metadata-only step back lands short of the true nadir; the blend lands closer
    arrow(c, [G[0] - 14, gy - 22], [M[0] + 12, gy - 22], E(t, 2.8, .7), "#313C37", 5); const mf = B(t, 3.5); dot(c, M[0], gy, 10 * mf, "#313C37"); tx(c, "metadata only", M[0], gy + 36, { z: 18, col: "#313C37", a: mf, al: "center" });
    arrow(c, [G[0] - 14, gy - 4], [Bp[0] + 12, gy - 4], E(t, 3.9, .7), C.k, 5); const bf = B(t, 4.6); dot(c, Bp[0], gy, 11 * bf, C.k); tx(c, "blend", Bp[0] - 6, gy - 74, { z: 19, w: 750, col: C.k, a: bf, al: "center" }); ln(c, [[Bp[0], gy - 62], [Bp[0], gy - 14]], bf, C.k, 2, [4, 4]);
    // distance to the true nadir, dev2 medians
    const e1 = E(t, 4.9, .5), e2 = E(t, 5.2, .5), br = (x1, y, col, lab, f) => { ln(c, [[T[0], y], [mix(T[0], x1, f), y]], 1, col, 3); ln(c, [[T[0], y - 8], [T[0], y + 8]], f, col, 2); ln(c, [[x1, y - 8], [x1, y + 8]], f, col, 2); tx(c, lab, x1 + 14, y, { z: 20, w: 750, col, a: f }); };
    if (e1 > 0) br(M[0], gy + 72, "#313C37", "41 m off", e1); if (e2 > 0) br(Bp[0], gy + 102, C.k, "26 m off", e2); tx(c, "at 2.4–2.9 km", T[0] - 12, gy + 87, { z: 17, w: 700, col: C.g, al: "right", a: e1 });
    const fb = B(t, 3.3); box(c, 110, 836, 600, 76, { f: fb, st: C.k, lw: 3 }); tx(c, "nadir = G − h · tan θ", 410, 875, { z: 36, w: 800, al: "center", a: fb });
    up(c, "G: matched ground point · h: height above ground (GLO-30 DEM)", 110, 932, t, 3.5, { z: 17, col: C.g });
    up(c, "θ: blended camera tilt from nadir · nadir: drone ground position (Winelands 2.4–2.9 km)", 110, 956, t, 4.2, { z: 17, col: C.g });
    up(c, "GLO-30 DEM gain: +0.084 score on HyTES (1,011 frames) · scale error 12.6 % → 4.0 %", 110, 986, t, 5.6, { z: 18, w: 750, col: C.k });
    // the two tilts and the blend (top right)
    const cx = [780, 1130, 1480], cw = 330, cy = 300, ch = 330;
    const cards = [["Metadata", "Metadata tilt", "Pitch and roll logged with every photo; close, but slightly off.", 3.4], ["From the match", "PnP tilt", "Matched points placed on 3D terrain; solve the camera angle that best fits them.", 4], ["Blend", "Weigh both", "The more precise one counts for more; PnP is ignored if it disagrees too much with the metadata tilt.", 4.8]];
    cards.forEach(([k, a, b, d], i) => { const f = B(t, d, .5); box(c, cx[i], cy, cw, ch, { f, st: i === 2 ? C.k : C.l, lw: i === 2 ? 3 : 2 }); if (f < .05) return; al(c, f, () => { tx(c, k, cx[i] + 20, cy + 30, { z: 18, m: 1, col: C.k }); tx(c, a, cx[i] + 20, cy + 70, { z: 32, w: 800 }); wrapTx(c, b, cx[i] + 20, cy + 112, cw - 40, { z: 21, col: C.g }); }); });
    // card visuals
    const vy = cy + 250;
    al(c, E(t, 3.95), () => { c.save(); c.translate(cx[0] + 165, vy); c.rotate(.14 * Math.sin(t * 1.4)); drone(c, 0, 0, .55, 0, C.t, t); c.restore(); ln(c, [[cx[0] + 165, vy + 14], [cx[0] + 165, vy + 60]], 1, C.g, 2, [5, 5]); });
    al(c, E(t, 4.55), () => { const bx = cx[1] + 40, by = vy + 50; ln(c, Array.from({ length: 13 }, (_, i) => [bx + i * 21, by - 18 * Math.sin(i * .7) - 6]), 1, C.g, 2); const cam = [cx[1] + 165, vy - 46]; dot(c, ...cam, 9, C.t); for (let i = 0; i < 7; i++) { const q = [bx + 10 + i * 40, by - 18 * Math.sin((10 + i * 40) / 21 * .7) - 6], f = E(t, 4.75 + i * .1, .3); ln(c, [cam, q], f, rgba(C.k, .7), 1.5); if (f > .98) dot(c, ...q, 4 * B(t, 5.05 + i * .1, .25), C.k); } });
    al(c, E(t, 5.35), () => { const x0 = cx[2] + 18, x1 = cx[2] + cw - 18, yb = cy + ch - 18, wob = t > 5.4 && t < 40 ? Math.sin((t - 5.4) * 1.1) : 0, si = 26, sp = 30 + wob * 7, w = si * si / (si * si + sp * sp), mi = x0 + 62, mp = x1 - 58, mf = mix(mi, mp, w), sf = Math.sqrt(1 / (1 / si / si + 1 / sp / sp)), H = 1050;
      const gs = (m, sg, col, fill) => { c.save(); c.beginPath(); for (let x = x0; x <= x1; x += 3) { const v = yb - H / sg * Math.exp(-Math.pow((x - m) / sg, 2) / 2); x === x0 ? c.moveTo(x, v) : c.lineTo(x, v); } c.strokeStyle = col; c.lineWidth = 3; c.stroke(); if (fill) { c.lineTo(x1, yb); c.lineTo(x0, yb); c.fillStyle = fill; c.fill(); } c.restore(); };
      ln(c, [[x0, yb], [x1, yb]], 1, C.l, 2); gs(mi, si, C.g); gs(mp, sp, C.t); gs(mf, sf, C.k, "rgba(72,107,25,.2)"); ln(c, [[mf, yb], [mf, yb - H / sf]], 1, C.k, 2, [5, 5]);
      tx(c, "metadata", mi, yb - H / si - 14, { z: 16, col: C.g, al: "center" }); tx(c, "PnP", mp, yb - H / sp - 14, { z: 16, al: "center" }); tx(c, "blend", mf, yb - H / sf - 14, { z: 17, w: 750, col: C.k, al: "center" }); });
    // with vs without the blend, same photos: bars styled like page 11
    tx(c, "With and without the blend", 780, 672, { z: 28, w: 750, a: O(t, 5.6) }); tx(c, "same photos · our own script (slide 13: organisers' kit)", 780, 702, { z: 18, col: C.g, a: O(t, 5.6) });
    [["metadata tilt only", ["#57665E", "#B4C3C0"]], ["with the blend", ["#507B14", "#5E8A2A"]]].forEach(([n, gc], i) => { const lx = 1430 + i * 200, gr = c.createLinearGradient(0, 694, 0, 710); gr.addColorStop(0, gc[0]); gr.addColorStop(1, gc[1]); c.fillStyle = gr; c.globalAlpha = O(t, 5.7); c.fillRect(lx, 694, 16, 16); c.globalAlpha = 1; tx(c, n, lx + 24, 702, { z: 17, col: C.g, a: O(t, 5.7) }); });
    const z0 = 912, kh = 150, setsB = [["dev1", .934, .961], ["dev2", .809, .904], ["HyTES · Winelands", .778, .913], ["Thermal-UAV", .945, .944]];
    ln(c, [[780, z0], [1810, z0]], E(t, 5.7, .4), C.l, 2);
    setsB.forEach(([n, a0, a1], i) => { const gx = 806 + i * 255, f0 = E(t, 6 + i * .3, .7), f1 = E(t, 6.3 + i * .3, .7);
      [[a0, ["#57665E", "#B4C3C0"], "rgba(63,71,70,.15)", f0], [a1, ["#507B14", "#5E8A2A"], "rgba(72,107,25,.18)", f1]].forEach(([v, gc, sh, f], j) => { const x = gx + j * 96, h = v * kh * f; if (h <= 0) return;
        c.fillStyle = sh; c.fillRect(x + 10, z0 - h - 7, 78, h + 7); const gr = c.createLinearGradient(0, z0 - h, 0, z0); gr.addColorStop(0, gc[0]); gr.addColorStop(1, gc[1]); c.fillStyle = gr; c.fillRect(x, z0 - h, 78, h);
        tx(c, v.toFixed(3), x + 39, z0 - h - 18, { z: j ? 22 : 19, w: 800, al: "center", col: j ? C.k : C.t, a: f }); });
      tx(c, n, gx + 87, z0 + 26, { z: 21, w: 750, al: "center", a: f0 }); });
  };;

  // ----- preprocessing extras: zoom levels and the 5 km disc (left of the 3D stack)

  // ----- data: how a synthetic photo is made (bottom strip)


  // ----- edge backup: the 28.5 s stop holds (final board run, all 500 dev1 photos)
  S.deadline = (c, t) => {
    tx(c, "When each photo finished, and what it answered", 110, 320, { z: 30, w: 800, a: O(t, .2) });
    const R = [["under 15 s", 216, 216], ["15–20 s", 252, 252], ["20–26 s", 19, 17], ["26–28.6 s", 13, 0]], k = 2.3;
    R.forEach(([n, all, ans], i) => { const y = 380 + i * 92, f = E(t, .5 + i * .25, .6); tx(c, n, 110, y + 22, { z: 26, w: 700, m: 1, a: O(t, .4 + i * .25) }); c.fillStyle = C.k; c.fillRect(330, y, ans * k * f, 44); c.fillStyle = "#57665E"; c.fillRect(330 + ans * k * f, y, (all - ans) * k * f, 44); tx(c, `${all}` + (all - ans ? ` · ${all - ans} no match` : ""), 340 + all * k * f, y + 22, { z: 24, w: 700, col: ans ? C.t : C.g, a: f }); });
    [["answered", C.k], ["no match", "#57665E"]].forEach(([n, col], i) => { const f = O(t, 1.6); c.fillStyle = col; c.globalAlpha = f; c.fillRect(330 + i * 190, 760, 18, 18); c.globalAlpha = 1; tx(c, n, 356 + i * 190, 770, { z: 20, col: C.g, a: f }); });
    up(c, "Photos that ran late found nothing: 0 wrong, 0 over 30 s.", 110, 830, t, 2, { z: 28, w: 750, col: C.k });
    ln(c, [[1060, 310], [1060, 960]], E(t, .3, .8), C.l, 2);
    // right: the clock
    tx(c, "The clock for one photo", 1110, 320, { z: 30, w: 800, a: O(t, .6) });
    const X0 = 1110, X1 = 1790, sx = v => X0 + v / 30 * (X1 - X0), ay = 520; ln(c, [[X0, ay], [X1, ay]], E(t, .7, .6), C.g, 3); [0, 10, 20, 30].forEach(v => tx(c, v + " s", sx(v), ay + 30, { z: 20, m: 1, col: C.g, al: "center", a: E(t, .8) }));
    const md = B(t, 1.2); dot(c, sx(15.1), ay, 10 * md, C.k); tx(c, "median 15.1", sx(15.1), ay - 30, { z: 20, w: 700, col: C.k, al: "center", a: md });
    ln(c, [[sx(28.5), ay - 120], [sx(28.5), ay + 10]], E(t, 1.5, .4), C.k, 3, [8, 6]); tx(c, "28.5: stop starting work", sx(28.5) - 8, ay - 132, { z: 20, w: 700, col: C.k, al: "right", a: O(t, 1.6) });
    ln(c, [[sx(30), ay - 80], [sx(30), ay + 10]], E(t, 1.8, .4), C.t, 3); tx(c, "30: limit", sx(30) - 10, ay - 92, { z: 20, w: 700, al: "right", a: O(t, 1.9) });
    const gf = E(t, 2.2, .4); c.fillStyle = rgba(C.k, .18 * gf); c.fillRect(sx(28.5), ay - 30, sx(30) - sx(28.5), 30); dot(c, sx(28.6), ay, 7 * B(t, 2.4), C.t);
    up(c, "Slowest photo: 28.6 s", 1110, 610, t, 2.4, { z: 26, w: 700 });
    up(c, "A GPU step already running cannot be cut (≤ about 1 s),", 1110, 652, t, 2.6, { z: 22, col: C.g }); up(c, "so the engine stops starting work at 28.5 s and waits ≤ 1.5 s.", 1110, 684, t, 2.6, { z: 22, col: C.g });
    // first run vs final
    tx(c, "First board run → final", 1110, 770, { z: 26, w: 700, a: O(t, 3) });
    [["over 30 s", "24 → 0"], ["over 28.5 s", "31 → 2"], ["over 26 s", "114 → 13"]].forEach(([a, b], i) => { const f = O(t, 3.2 + i * .2), x = 1110 + i * 230; tx(c, b, x, 820, { z: 34, w: 800, col: i ? C.t : C.k, a: f }); tx(c, a, x, 858, { z: 20, col: C.g, a: f }); });
    up(c, "Jetson Orin NX 15 W, the same 500 dev1 photos in both runs; recounted from the board logs.", 110, 950, t, 3.6, { z: 20, col: C.g });
  };

  // ----- edge backup: never rush an answer, and did it cost a correct answer?
  S.rush = (c, t) => {
    const fb = B(t, .3, .5);
    box(c, 110, 300, 860, 96, { f: fb, st: C.k, lw: 3, fill: "rgba(72,107,25,.08)" });
    tx(c, "start a candidate only if  time left > 1.5 t̂ + 0.5 s", 140, 349, { z: 24, m: 1, a: fb });
    [["estimate", "one candidate’s cost: starts at 1 s on every photo,"], ["", "then follows the last candidate (≤ 8 s, never below half)."], ["1.5, 0.5 s", "hand-set margins, not tuned"]].forEach(([a, b], i) => { const f = O(t, .8 + i * .2); tx(c, a, 110, 440 + i * 38, { z: 24, w: 700, col: C.k, a: f }); tx(c, b, 250, 440 + i * 38, { z: 24, col: i === 2 ? C.g : C.t, a: f }); });
    tx(c, "Out of time = no match = 0 points; a wrong answer = −20.", 110, 580, { z: 26, w: 700, a: O(t, 1.4) });
    const g = B(t, 1.8); box(c, 110, 630, 860, 210, { f: g, st: C.l }); al(c, g, () => { tx(c, "13", 150, 730, { z: 110, w: 800, col: C.k }); tx(c, "photos ran past 26 s on the board", 330, 690, { z: 30, w: 700 }); tx(c, "13 no match · 0 wrong", 330, 736, { z: 30, w: 800, col: C.k }); tx(c, "11 of them stopped before 28.5 s: the rule held back", 330, 782, { z: 22, col: C.g }); tx(c, "a candidate that could not finish", 330, 810, { z: 22, col: C.g }); });
    ln(c, [[1030, 310], [1030, 960]], E(t, .3, .8), C.l, 2);
    tx(c, "Did stopping lose a right answer?", 1080, 320, { z: 30, w: 800, a: O(t, 2.2) });
    tx(c, "Same 500 dev1 photos", 1080, 380, { z: 22, m: 1, col: C.g, a: O(t, 2.4) });
    [["A100, no time pressure", "slowest 11.9 s", 483, "#313C37", 2.6], ["Jetson, with the stop", "slowest 28.6 s", 485, C.k, 3]].forEach(([a, b, n, col, d], i) => { const y = 430 + i * 100, f = E(t, d, .6); tx(c, a, 1080, y, { z: 26, w: 700, a: O(t, d) }); tx(c, b, 1080, y + 30, { z: 20, col: C.g, a: O(t, d) }); c.fillStyle = col; c.fillRect(1400, y - 18, (n - 440) * 6.5 * f, 44); tx(c, n + " answered", 1410 + (n - 440) * 6.5 * f, y + 4, { z: 24, w: 700, col: i ? C.k : C.t, a: f }); });
    up(c, "The board answers as many photos as the A100 that never runs out of time.", 1080, 660, t, 3.4, { z: 22 });
    up(c, "The two late board photos we traced (27.0 s, 27.5 s) are no match", 1080, 712, t, 3.7, { z: 22 }); up(c, "on the A100 too, after only 5.7 s and 6.2 s: there was nothing to find.", 1080, 742, t, 3.7, { z: 22 });
    up(c, "Not yet run: the rule switched off on the board, same photos.", 1080, 810, t, 4, { z: 22, w: 700, col: C.k }); up(c, "Caveat: the A100 check moves the search centre 0.3–5 km; dev1 metadata puts it at the truth.", 1080, 845, t, 4.1, { z: 18, col: C.g });
    up(c, "Board: final run, Jetson Orin NX 15 W. A100: organisers' kit harness, frozen submission.", 110, 950, t, 4.3, { z: 20, col: C.g });
  };

  // ===================================================================== draft 10 helpers
  // the example photo's real rectification mesh (lens -> tilt -> north-up), drawn as textured triangles
  const MS = X.mesh, MNX = 41, MNY = 33;
  function tri(c, img, p0, p1, p2, t0, t1, t2) {
    const mx = (p0[0] + p1[0] + p2[0]) / 3, my = (p0[1] + p1[1] + p2[1]) / 3, g = p => [p[0] + (p[0] - mx) * .04 + Math.sign(p[0] - mx) * .5, p[1] + (p[1] - my) * .04 + Math.sign(p[1] - my) * .5];
    const q0 = g(p0), q1 = g(p1), q2 = g(p2); c.save(); c.beginPath(); c.moveTo(...q0); c.lineTo(...q1); c.lineTo(...q2); c.closePath(); c.clip();
    const d = (t1[0] - t0[0]) * (t2[1] - t0[1]) - (t2[0] - t0[0]) * (t1[1] - t0[1]); if (!d) { c.restore(); return; }
    const a = ((p1[0] - p0[0]) * (t2[1] - t0[1]) - (p2[0] - p0[0]) * (t1[1] - t0[1])) / d, b = ((p1[1] - p0[1]) * (t2[1] - t0[1]) - (p2[1] - p0[1]) * (t1[1] - t0[1])) / d;
    const cc = ((p2[0] - p0[0]) * (t1[0] - t0[0]) - (p1[0] - p0[0]) * (t2[0] - t0[0])) / d, dd = ((p2[1] - p0[1]) * (t1[0] - t0[0]) - (p1[1] - p0[1]) * (t2[0] - t0[0])) / d;
    c.transform(a, b, cc, dd, p0[0] - a * t0[0] - cc * t0[1], p0[1] - b * t0[0] - dd * t0[1]); const sx = Math.max(0, Math.min(t0[0], t1[0], t2[0]) - 2), sy = Math.max(0, Math.min(t0[1], t1[1], t2[1]) - 2), sw = Math.min(img.naturalWidth - sx, Math.max(t0[0], t1[0], t2[0]) - sx + 4), sh = Math.min(img.naturalHeight - sy, Math.max(t0[1], t1[1], t2[1]) - sy + 4); if (sw > 0 && sh > 0) c.drawImage(img, sx, sy, sw, sh, sx, sy, sw, sh); c.restore();
  }
  function warpMesh(c, img, cx, cy, sc, k1, k2, k3, a = 1) {
    if (a <= .01 || !img.naturalWidth) return; const iw = img.naturalWidth, ih = img.naturalHeight, th = MS.ang * k3, ca = Math.cos(th), sa = Math.sin(th), P = [];
    for (let i = 0; i < MNX * MNY; i++) { let x = mix(MS.raw[0][i], MS.und[0][i], k1), y = mix(MS.raw[1][i], MS.und[1][i], k1); x = mix(x, MS.lev[0][i], k2); y = mix(y, MS.lev[1][i], k2); P.push([cx + (x * ca - y * sa) * sc, cy + (x * sa + y * ca) * sc]); }
    c.save(); c.globalAlpha *= cl(a); const st = 2;
    for (let y = 0; y < MNY - 1; y += st) for (let x = 0; x < MNX - 1; x += st) { const i = y * MNX + x, u0 = x / (MNX - 1) * iw, u1 = (x + st) / (MNX - 1) * iw, v0 = y / (MNY - 1) * ih, v1 = (y + st) / (MNY - 1) * ih; tri(c, img, P[i], P[i + st], P[i + st * MNX], [u0, v0], [u1, v0], [u0, v1]); tri(c, img, P[i + st], P[i + st * MNX + st], P[i + st * MNX], [u1, v0], [u1, v1], [u0, v1]); }
    c.restore();
  }
  // the rectified photo (im.th, 404 × 409 frame) laid exactly where warpMesh ends: mesh = A · [x, y, 1]
  const TA = [.78302, -.03396, -.04279, .80031, -150.38135, -170.59557];
  const thPt = (cx, cy, sc, x, y) => [cx + sc * (TA[0] * x + TA[2] * y + TA[4]), cy + sc * (TA[1] * x + TA[3] * y + TA[5])];
  // the true rectified query (lens undistorted, tilt removed, north-up) = the end state of the real warp mesh; match points from the matcher's frame are mapped onto it with TA
  function thAt(c, cx, cy, sc, a = 1) { warpMesh(c, im.str, cx, cy, sc, 1, 1, 1, a); }
  // a smaller block for model diagrams
  const blk = (c, x, y, w, h, n, sub, on, f) => { box(c, x, y, w, h, { f, fill: on ? "rgba(72,107,25,.14)" : C.p, st: on ? C.k : C.l, lw: on ? 3 : 2 }); tx(c, n, x + w / 2, y + h / 2 - (sub ? 13 : 0), { al: "center", z: 22, w: 700, a: f }); if (sub) tx(c, sub, x + w / 2, y + h / 2 + 17, { al: "center", z: 19, a: f, col: on ? C.k : C.g }); };
  const mono = (c, s, x, y, a, col = C.k) => tx(c, s, x, y, { z: 20, m: 1, col, a });
  const loop = (t, p) => t < 40 ? t % p : p * .999;

  // ----- 02 architecture overview
  S.arch = (c, t) => {
    const zone = (x, y, w, h, n, a, r) => { const f = E(t, a, .5); box(c, x, y, w, h, { f, fill: "rgba(247,249,249,.5)", dash: [8, 8] }); tx(c, n, x + 22, y + 32, { z: 28, w: 700, col: C.k, a: f }); if (r) tx(c, r, x + w - 20, y + 32, { z: 24, col: C.g, a: f, al: "right" }); };
    // photo: the real rectification of the example frame
    zone(110, 280, 300, 330, "Photo", .3);
    const rt = loop(t, 7), k1 = E(rt, .8, .7), k2 = E(rt, 1.8, .7), k3 = E(rt, 2.8, .8); const ef = E(rt, 3.7, .5); warpMesh(c, im.str, 260, 420, .56, k1, k2, k3, E(t, .4) * (1 - ef)); thAt(c, 260, 420, .56, E(t, .4) * ef);
    const step = rt < 1.6 ? "undistort lens" : rt < 2.6 ? "remove tilt (metadata)" : "turn north-up";
    tx(c, step, 260, 528, { z: 20, col: C.g, al: "center", a: E(t, .6) }); card5(c, 140, 548, 240, 50, "Rectify", "", B(t, .9));
    zone(470, 280, 800, 330, "Coarse retrieval", 1.6);
    [["Token search", "DINOv2 + adapter W", icTok], ["CFOG edges", "fine, coarse, structural", icEdge], ["BoQ + MegaLoc", "whole-view vectors", icVec]].forEach(([n, sb, ic], i) => { const y = 344 + i * 87, f = B(t, 2 + i * .35, .5); al(c, f, () => { c.save(); c.translate(500, y); c.scale(.82, .82); ic(c, 0, 0, t); c.restore(); tx(c, n, 595, y + 24, { z: 30, w: 600 }); tx(c, sb, 595, y + 54, { z: 20, col: C.g }); bars3(c, 900, y + 10, i === 1 ? 3 : 1, 1); }); const ex = i === 1 ? 1090 : 965; ln(c, [[ex, y + 36], [1100, y + 36]], E(t, 3.4, .4), C.l, 3); });
    ln(c, [[1100, 380], [1100, 554]], E(t, 3.5, .4), C.l, 3); ln(c, [[1100, 460], [1133, 460]], E(t, 3.6, .3), C.l, 3);
    const sf = B(t, 3.6); dot(c, 1185, 460, 52 * sf, C.p); ring(c, 1185, 460, 52 * sf, C.k, 3); tx(c, "WRRF", 1185, 462, { al: "center", z: 30, w: 700, a: sf });
    zone(1330, 280, 480, 330, "Shortlist", 4.2); cover(c, im.mid, 1360, 330, 420, 190, E(t, 4.4) * .6, 300, 500, 1400, 640); al(c, E(t, 4.6), () => { W.peaks.slice(0, 14).filter(([e, n]) => Math.abs(e * .052) < 200 && Math.abs(n * .052) < 88).forEach(([e, n], i) => dot(c, 1570 + e * .052, 425 - n * .052, i ? 6 : 11, i ? "#1C211F" : C.k)); }); lab(c, "30 places, in order", "", 1570, 565, E(t, 4.6), { al: "center" });
    arrow(c, [412, 445], [464, 445], E(t, 1.4, .4)); arrow(c, [1240, 460], [1324, 460], E(t, 4, .4));
    ln(c, [[1570, 612], [1570, 650], [290, 650], [290, 680]], E(t, 5.2, .9), C.k, 4); arrow(c, [290, 650], [290, 692], E(t, 5.9, .2));
    zone(110, 696, 1160, 230, "Fine matching", 5.8, "top 9 first, then places 10–30");
    const stages = [
      ["Matching", "LoFTR (<1 km, ≥1 km)"],
      ["Checking", "finding H and geometry checks"],
      ["Abstention Ladder", "rescue + veto"],
    ];
    stages.forEach(([title, sub], i) => {
      const x = 150 + i * 375;
      card5(c, x, 770, 310, 100, title, sub, B(t, 6.2 + i * .4), true, 22);
      if (i) arrow(c, [x - 65, 820], [x - 8, 820], E(t, 6.3 + i * .4, .3));
    });
    zone(1330, 696, 480, 230, "Answer", 7.4, "by 28.5 s on Jetson");
    // z >= 6.1 provisional coarse answer (amber dashed, straight down from Shortlist to Answer)
    const pf = E(t, 5.0, .4); ln(c, [[1624, 612], [1624, 686]], pf, "#805D0A", 3, [8, 6]); arrow(c, [1624, 670], [1624, 694], pf, "#805D0A", 3);
    tx(c, "z ≥ 6.1 provisional", 1638, 654, { z: 18, w: 700, col: "#805D0A", al: "left", a: pf });
    ln(c, [[1210, 820], [1285, 820], [1285, 790]], E(t, 7.3, .3), C.k, 4);
    arrow(c, [1285, 790], [1356, 790], E(t, 7.6, .3)); tx(c, "verified", 1315, 770, { z: 18, w: 700, col: C.k, al: "center", a: O(t, 7.6) });
    const cf = B(t, 7.8); box(c, 1356, 752, 214, 76, { f: cf, st: C.l }); tx(c, "Correct", 1463, 778, { al: "center", z: 30, w: 700, a: cf }); tx(c, "metadata + PnP tilt", 1463, 808, { al: "center", z: 19, col: C.g, a: cf }); arrow(c, [1574, 790], [1600, 790], E(t, 8.1, .2));
    const f1 = B(t, 8.2); box(c, 1604, 752, 186, 76, { f: f1, fill: C.k, st: null }); tx(c, "Lat, Lon", 1697, 791, { al: "center", z: 30, w: 800, col: C.bg, a: f1 });
    ln(c, [[1055, 870], [1055, 896], [1560, 896], [1560, 880]], E(t, 8.4, .4), C.g, 3, [8, 7]);
    arrow(c, [1560, 880], [1604, 880], E(t, 8.8, .2), C.g, 3);
    tx(c, "none verified", 1430, 879, { z: 18, col: C.g, al: "center", a: O(t, 8.5) });
    const f2 = B(t, 8.6); box(c, 1604, 852, 186, 56, { f: f2, dash: [8, 8], fill: null, st: C.g }); tx(c, "No match", 1697, 881, { al: "center", z: 26, col: C.g, a: f2 });
    // Offline preprocessing strip feeding Coarse, Fine, and Correct
    const of = E(t, 1.2, .5); box(c, 110, 952, 1700, 52, { f: of, fill: "rgba(247,249,249,.65)", st: "#3F5226", dash: [8, 7], lw: 2 });
    tx(c, "OFFLINE PREPROCESSING", 136, 978, { z: 17, m: 1, w: 700, col: C.k, a: of });
    tx(c, "0.5 m sharp map  ·  GLO-30 DEM  ·  CFOG edges  ·  DINOv2 tokens (int8)  ·  BoQ / MegaLoc bank", 420, 978, { z: 20, col: C.t, a: of });
    tx(c, "feeds Coarse · Fine · Correct", 1786, 978, { z: 18, col: C.g, al: "right", a: of });
    [[680, 952, 928], [1463, 952, 928]].forEach(([ax, y0, y1]) => arrow(c, [ax, y0], [ax, y1], of, "#5D7B38", 2));
    flow(c, [[412, 445], [464, 445]], t, 9.5); flow(c, [[1240, 460], [1324, 460]], t, 9.8); flow(c, [[1570, 612], [1570, 650], [290, 650], [290, 692]], t, 10.1, C.k, 2.4);
  };

  // ----- 03 data: query generation (two rows)
  S.synth = (c, t) => {
    tx(c, "How the generated queries are made", 110, 718, { z: 24, w: 750, col: C.k, a: O(t, 2.4) });
    const rows = [["HyTES", 790, [["Quality gate", "drop bad strips"], ["Radiance", "to drone height"], ["Mosaic", "UTM grid"], ["Ray cast", "dev camera, terrain, pose"], ["Sensor model", "fitted noise, shading"]], "map: NAIP (US) or Sentinel-2", "hut", "hum"], ["NAIP render", 940, [["NAIP 2021", "image as source"], ["3DEP surface", "lidar heights"], ["Ray cast", "dev camera, pose"], ["Sensor model", "fitted noise, shading"]], "map: NAIP 2017, four years apart", "nqt", "nqm"]];
    rows.forEach(([n, y, st, mp, qa, qb], r) => { const d = 2.6 + r * 1.2, f = O(t, d); tx(c, n, 110, y, { z: 25, w: 800, col: C.k, a: f }); const x0 = 280, x1 = 1130; ln(c, [[x0, y], [x1, y]], E(t, d + .2, 1.2), C.k, 3); const dx = (x1 - x0 - 120) / (st.length - 1);
      st.forEach(([a, b], i) => { const x = x0 + 60 + i * dx, g = B(t, d + .3 + i * .2, .4); dot(c, x, y, 10 * g, C.k); tx(c, a, x, y - 26, { z: 21, w: 750, al: "center", a: g }); tx(c, b, x, y + 26, { z: 17, col: C.g, al: "center", a: g }); });
      arrow(c, [x1, y], [1170, y], E(t, d + 1.2, .3), C.k, 3); flow(c, [[x0, y], [1170, y]], t, d + 2, C.k, 2.4); const pf = B(t, d + 1.2, .5); pic(c, im[qa], 1180, y - 30, 52, 42, pf, { st: C.k }); pic(c, im[qb], 1236, y - 30, 52, 42, pf, { st: C.k }); tx(c, "query · map pair", 1234, y + 30, { z: 15, w: 700, col: C.k, al: "center", a: pf }); tx(c, mp, x1 - 60, y + 50, { z: 16, col: C.g, al: "center", a: O(t, d + 1) }); });
  };;

  // ----- 04 preprocessing (left of the 3D stack)
  S.prep = (c, t) => {
    // left column in three clear sections: the map (once), each photo (as it arrives), height above the ground
    const x0 = 110, head = (txt, y, d) => tx(c, txt, x0, y, { z: 26, w: 750, col: C.k, a: O(t, d) });
    head("The map, once per region", 302, .4);
    let x = x0;
    for (let i = 0; i < 18; i++) { const size = 6 + i * 1.9, f = B(t, .6 + i * .04, .35); al(c, f, () => { c.strokeStyle = i === 0 || i === 17 ? C.k : rgba(C.k, .5); c.lineWidth = 2; c.strokeRect(x, 366 - size, size, size); }); x += size + 6; }
    tx(c, "18 zoom levels, 0.5 to 22 m/px", x0, 396, { z: 25, w: 700, a: O(t, 1.2) });
    const storage = O(t, 1.6);
    [["≈ 180 GB", "100 × 100 km"], ["56 GB", "56 × 52 km Satara map"]].forEach(([size, area], i) => { const xx = x0 + i * 300; tx(c, size, xx, 452, { z: 46, w: 800, col: C.k, a: storage }); tx(c, area, xx, 488, { z: 19, col: C.g, a: storage }); });
    head("Each photo, as it arrives", 566, 2);
    // the four stages are the engine's own lens + tilt mesh for this frame (EX.mesh): raw, undistorted, tilt removed, north-up
    const stages = [["Raw frame", [0, 0, 0], .84, [-2, 3]], ["Undistorted", [1, 0, 0], .59, [-3, 4]], ["Tilt removed", [1, 1, 0], .54, [-24, -5]], ["Nadir, north-up", [1, 1, 1], .35, [-13, -30]]], TY = 594, TW = 150, TH = 122;
    stages.forEach(([label, k, sc, o], i) => {
      const xx = x0 + i * 182, f = E(t, 2.2 + i * .35, .5), cx = xx + TW / 2 - o[0] * sc, cy = TY + TH / 2 - o[1] * sc;
      al(c, f, () => { c.fillStyle = "#F7F9F9"; c.fillRect(xx, TY, TW, TH); c.strokeStyle = i === 3 ? rgba(C.k, .55) : "#C8D4D7"; c.lineWidth = i === 3 ? 2 : 1; c.strokeRect(xx + .5, TY + .5, TW - 1, TH - 1); });
      warpMesh(c, im.str, cx, cy, sc, ...k, f);
      tx(c, label, xx + TW / 2, TY + TH + 24, { z: 20, w: i === 3 ? 750 : 400, a: f, al: "center", col: i === 3 ? C.k : C.t });
      if (i) arrow(c, [xx - 26, TY + TH / 2], [xx - 7, TY + TH / 2], f, C.k, 3);
    });
    tx(c, "16-bit values stretched 1st–99th percentile, then corrected with the photo’s metadata", x0, TY + TH + 58, { z: 18, col: C.g, a: O(t, 2.8) });
    head("Height above the ground", 840, 3);
    const gy = 978, terrain = E(t, 3.2, .6);
    al(c, terrain, () => {
      const groundY = x => gy - 46 * Math.exp(-Math.pow((x - 278) / 45, 2));
      c.beginPath(); c.moveTo(x0, gy); for (let x = x0; x <= 365; x += 4) c.lineTo(x, groundY(x)); c.lineTo(365, gy); c.closePath(); c.fillStyle = "#BFD5CA"; c.fill();
      c.beginPath(); for (let x = x0; x <= 365; x += 4) { const y = groundY(x); x === x0 ? c.moveTo(x, y) : c.lineTo(x, y); } c.strokeStyle = "#2E3D35"; c.lineWidth = 2.5; c.stroke();
      ln(c, [[x0, gy], [365, gy]], 1, "#2E3D35", 2, [6, 5]);
      tx(c, "take-off", x0 + 4, gy - 12, { z: 15, col: "#212B26" });
      drone(c, 278, 888, .38, 0, C.t, t);
      ln(c, [[284, 900], [284, gy]], 1, "#19211E", 2.5, [5, 5]);
      ln(c, [[264, 900], [264, groundY(264)]], 1, C.k, 4);
      tx(c, "DEM", 252, 916, { z: 15, w: 750, col: C.k, al: "right" });
    });
    tx(c, "Copernicus GLO-30 DEM: height above local ground,", 400, 900, { z: 21, a: O(t, 3.4) }); tx(c, "not above take-off", 400, 928, { z: 21, a: O(t, 3.4) });
    tx(c, "Median scale error 12.6 % → 4.0 %", 400, 968, { z: 25, w: 750, col: C.k, a: O(t, 3.6) });
  };;

  // ----- 05 coarse retrieval, three rankers side by side (no heading)
  const trainingCard = { top: 690, height: 284, inset: 20, heading: 30, body: 66 };
  const twoBox = (c, x, width, did, goal, f) => {
    const { top, height, inset, heading, body } = trainingCard;
    box(c, x, top, width, height, { f, fill: "rgba(72,107,25,.06)", st: "#3F5226" });
    if (f <= .05) return;
    const textX = x + inset, textWidth = width - 2 * inset;
    mono(c, "Fine Tuning", textX, top + heading, f);
    let yy = top + body;
    did.forEach(s => { yy += wrapTx(c, s, textX, yy, textWidth, { z: 22, a: f }) * 28 + 6; });
    mono(c, "GOAL", textX, yy + 14, f);
    wrapTx(c, goal, textX, yy + 50, textWidth, { z: 22, col: C.k, w: 600, a: f });
  };
  S.rank3 = (c, t) => {
    const X = [110, 700, 1290], W = 520;
    colHead(c, "01", "Token search", "our own: dense patch search", X[0], 150, t, .1);
    thAt(c, X[0] + 70, 398, .4, E(t, .3)); tx(c, "query, rectified", X[0] + 70, 470, { z: 16, col: C.g, al: "center", a: E(t, .4) });
    arrow(c, [X[0] + 150, 392], [X[0] + 186, 392], E(t, .6, .3), C.k, 3);
    for (let i = 0; i < 12; i++) { const f = B(t, .7 + i * .04, .35), x = X[0] + 200 + i * 19, y = 352; if (f <= 0) continue; c.globalAlpha = cl(f); if (i < 8) { c.fillStyle = "#667C85"; c.fillRect(x, y, 14, 80); } else if (i === 8) { c.fillStyle = C.k; c.fillRect(x, y, 14, 80); } else { c.strokeStyle = "#667C85"; c.setLineDash([4, 4]); c.lineWidth = 2; c.strokeRect(x, y, 14, 80); c.setLineDash([]); } c.globalAlpha = 1; }
    tx(c, "DINOv2 block 9", X[0] + 200 + 8 * 19 + 7, 448, { z: 17, m: 1, col: C.k, al: "center", a: E(t, 1.2) });
    const wf = B(t, 1.3, .5); box(c, X[0] + 194, 326, 236, 22, { f: wf, fill: "rgba(72,107,25,.25)", st: C.k, lw: 2 }); tx(c, "+ adapter W (photo side)", X[0] + 312, 338, { z: 16, m: 1, al: "center", col: C.k, a: wf });
    // the photo's token grid slides over the stored map tokens
    const my = 506, mh = 88; cover(c, im.near, X[0], my, W, mh, E(t, 1.4) * .6, 200, 500, 1700, 300); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(X[0], my, W, mh);
    const best = X[0] + 330, gx = t < 40 && t > 1.6 ? X[0] + 6 + ((t - 1.6) * 110) % (W - 84) : best, gf = E(t, 1.6, .4); al(c, gf, () => { c.strokeStyle = C.k; c.lineWidth = 1; for (let k = 0; k <= 6; k++) { c.beginPath(); c.moveTo(gx + k * 12, my + 10); c.lineTo(gx + k * 12, my + 82); c.stroke(); } for (let k = 0; k <= 6; k++) { c.beginPath(); c.moveTo(gx, my + 10 + k * 12); c.lineTo(gx + 72, my + 10 + k * 12); c.stroke(); } c.lineWidth = 3; c.strokeRect(gx, my + 10, 72, 72); });
    if (t > 2.2) ring(c, best + 36, my + 46, 46 + (t < 40 ? pulse(t) * 10 : 0), rgba(C.k, t < 40 ? 1 - pulse(t) * .6 : 1), 3);
    mono(c, "STORED MAP TOKENS", X[0], my - 12, E(t, 1.4), C.g);
    up(c, "The photo’s token grid slides over the map’s;", X[0], 616, t, 1.8, { z: 22 }); up(c, "the best overlaps become candidates.", X[0], 642, t, 1.9, { z: 22 }); up(c, "18 versions: 3 headings × 3 scales × 2 polarities", X[0], 666, t, 2, { z: 18, col: C.g });
    twoBox(c, X[0], W, ["LoRA (rank 4) on DINOv2 blocks 1–9, photo side only; folded into the weights at load.", "HyTES + Thermal-UAV, loss on the z-score."], "The true place stands out more: higher z there, look-alike peaks pushed down.", B(t, 2, .5));
    colHead(c, "02", "BoQ + MegaLoc", "pretrained place recognition", X[1], 150, t, .45);
    const vp = [X[1], 330]; thAt(c, vp[0] + 55, vp[1] + 60, .34, E(t, .7));
    arrow(c, [vp[0] + 118, vp[1] + 55], [vp[0] + 150, vp[1] + 55], E(t, .9, .3), C.k, 3);
    const tf = B(t, 1, .4); box(c, vp[0] + 156, vp[1] + 10, 120, 90, { f: tf, st: C.l }); tx(c, "DINOv2", vp[0] + 216, vp[1] + 42, { z: 22, w: 700, al: "center", a: tf }); tx(c, "shared", vp[0] + 216, vp[1] + 70, { z: 19, col: C.g, al: "center", a: tf });
    [["BoQ", -28], ["MegaLoc", 52]].forEach(([n, dy], i) => { const f = E(t, 1.2 + i * .15, .4); ln(c, [[vp[0] + 280, vp[1] + 55], [vp[0] + 312, vp[1] + 55 + dy * .9]], f, C.l, 2); tx(c, n, vp[0] + 318, vp[1] + 55 + dy * .9, { z: 22, w: 700, a: f }); });
    for (let i = 0; i < 14; i++) { const b = .25 + .75 * Math.abs(Math.sin(i * 2.3 + 1 + (t < 40 ? t * .9 : 0))), f = cl((t - 1.5) * 3 - i * .1); c.fillStyle = C.k; c.fillRect(vp[0] + 420 + i * 7, vp[1] + 100 - 80 * b * f, 5, 80 * b * f); }
    for (let i = 0; i < 8; i++) { const x = X[1] + (i % 4) * 130, y = 460 + (i / 4 | 0) * 66, f = B(t, 1.7 + i * .05, .4), best = i === 5, lit = t > 2.6 && best; if (f <= 0) continue; c.globalAlpha = cl(f) * (t > 2.6 && !best ? .4 : 1); c.drawImage(im.near, 300 + i * 150, 300 + (i % 3) * 200, 300, 160, x, y, 112, 52); if (lit) { c.strokeStyle = C.k; c.lineWidth = 4; c.strokeRect(x - 2, y - 2, 116, 56); } c.globalAlpha = 1; }
    up(c, "The map windows that fit best rank first.", X[1], 600, t, 2.7, { z: 22, col: C.g });
    twoBox(c, X[1], W, ["Photo-side LoRA (rank 8); the released map-side model is kept, so the map bank needs no rebuild.", "Contrastive (InfoNCE) on thermal–map pairs."], "A thermal photo’s vector lands next to its own map window.", B(t, 2.4, .5));
    colHead(c, "03", "CFOG edges", "hand-built edge descriptor", X[2], 150, t, .8);
    const ep = [X[2], 330]; thAt(c, ep[0] + 55, ep[1] + 60, .34, E(t, 1));
    c.save(); c.translate(ep[0] + 175, ep[1] + 55); for (let i = 0; i < 9; i++) { const a = -i * Math.PI / 9, on = i === ((t * 5) | 0) % 9; ln(c, [[-44 * Math.cos(a), -44 * Math.sin(a)], [44 * Math.cos(a), 44 * Math.sin(a)]], E(t, 1.1 + i * .03, .3), on ? C.k : "rgba(72,107,25,.4)", on ? 5 : 3); } c.restore();
    tx(c, "9 edge directions,", ep[0] + 250, ep[1] + 38, { z: 24, a: E(t, 1.3) }); tx(c, "dark↔bright treated alike", ep[0] + 250, ep[1] + 70, { z: 22, col: C.g, a: E(t, 1.3) });
    const descriptionX = X[2] + 246;
    [["CFOG fine", "closest to the photo’s scale"], ["CFOG coarse", "twice as coarse"], ["Structural", "also weighs edge strength"]].forEach(([title, description], i) => {
      const y = 470 + i * 58, centerY = y + 25, f = B(t, 1.5 + i * .2, .4);
      box(c, X[2], y, W, 50, { f, st: C.l });
      al(c, f, () => {
        c.save();
        c.translate(X[2] + 30, centerY);
        [0, 1, 2].forEach(k => ln(c, [[-14 + k * 10, 12], [-4 + k * 10, -12]], 1, C.k, 3));
        c.restore();
        tx(c, title, X[2] + 70, centerY, { z: 24, w: 700 });
        tx(c, description, descriptionX, centerY, { z: 20, col: C.g });
      });
    });
    const nf = B(t, 2.8, .5);
    const { top, height, inset, heading, body } = trainingCard;
    const textX = X[2] + inset;
    box(c, X[2], top, W, height, { f: nf, st: C.l });
    mono(c, "NO TRAINING", textX, top + heading, nf);
    tx(c, "Pure maths, scanned over the whole 5 km disc.", textX, top + body, { z: 22, a: nf });
    // the example frame's own CFOG channels: edge strength per direction, photo and map, compared by FFT over the disc
    tx(c, "Same edge directions in photo and map, matched by FFT.", textX, top + body + 28, { z: 18, col: C.g, a: nf });
    [["Photo", im.cfp, "pe"], ["Map", im.cfm, "me"]].forEach(([lab, src, ch], r) => { const y = top + 124 + r * 80, f = E(t, 3.2 + r * .3, .5);
      tx(c, lab, textX, y + 35, { z: 20, w: 700, a: f }); pic(c, src, textX + 70, y, 70, 70, f);
      [0, 3, 6].forEach((d, j) => { pic(c, im[ch + d], textX + 170 + j * 80, y, 70, 70, E(t, 3.4 + r * .3 + j * .1, .4)); if (!r) tx(c, ["0°", "60°", "120°"][j], textX + 205 + j * 80, top + 114, { z: 15, col: C.g, al: "center", a: f }); });
      arrow(c, [textX + 146, y + 35], [textX + 164, y + 35], f, C.k, 2); });
  };

  // ----- 06 candidate selection
  S.cand = (c, t) => {
    tx(c, "Weighted rank fusion", 110, 316, { z: 36, w: 800, a: O(t, .2) });
    const fb = B(t, .4, .5); box(c, 110, 344, 470, 72, { f: fb, st: C.k, fill: "rgba(72,107,25,.08)" }); tx(c, "V(c) = Σᵢ wᵢ / (60 + rᵢ(c))", 345, 381, { z: 32, w: 700, al: "center", a: fb });
    tx(c, "c: a candidate place   i: one of the five lists", 610, 362, { z: 20, a: O(t, .7) }); tx(c, "wᵢ: weight of list i   rᵢ(c): c’s rank in list i", 610, 394, { z: 20, a: O(t, .8) });
    const hf = O(t, .9); mono(c, "EXAMPLE: CANDIDATE α", 110, 432, hf); mono(c, "LIST i", 110, 462, hf, C.g); mono(c, "wᵢ", 322, 462, hf, C.g); mono(c, "rᵢ(c)", 380, 462, hf, C.g); mono(c, "wᵢ/(60+rᵢ)", 468, 462, hf, C.g);
    const L = [["Tokens", 2, 1], ["BoQ + MegaLoc", 2, 3], ["CFOG fine", 1, 2], ["CFOG coarse", 1, 1], ["Structural", 1, 5]]; let V = 0;
    L.forEach(([n, w, r], i) => { const y = 494 + i * 30, f = O(t, 1 + i * .12, .4), v = w / (60 + r); V += v; tx(c, n, 110, y, { z: 21, a: f }); tx(c, String(w), 328, y, { z: 21, w: 700, m: 1, a: f }); tx(c, String(r), 392, y, { z: 21, w: 700, m: 1, a: f }); tx(c, v.toFixed(3), 468, y, { z: 21, m: 1, col: C.k, a: f }); });
    const sf = O(t, 1.8); ln(c, [[110, 640], [560, 640]], sf, C.g, 1); tx(c, "V(α)", 110, 662, { z: 22, w: 800, a: sf }); tx(c, V.toFixed(3), 468, 662, { z: 22, w: 800, m: 1, col: C.k, a: sf });
    // fused ranking: every candidate gets a V, sorted; top 5 shown (d–g use illustrative ranks, a missing list adds 0)
    const V5 = [V, ...[[2, 1, 4, 0, 3], [3, 5, 0, 2, 0], [6, 0, 3, 4, 2], [0, 2, 1, 0, 0]].map(R => R.reduce((s, r, i) => s + (r ? L[i][1] / (60 + r) : 0), 0))].sort((x, y) => y - x).map((v, i) => ["αβγδε"[i], v]);  // Greek names follow rank order
    mono(c, "FUSED RANKING · TOP 5 BY V(c)", 610, 462, O(t, 2), C.g);
    V5.forEach(([n, v], i) => { const y = 498 + i * 34, g = E(t, 2.1 + i * .12, .5), top = !i; tx(c, "#" + (i + 1), 610, y, { z: 18, m: 1, col: C.g, a: g }); tx(c, n, 660, y, { z: 22, w: 800, col: top ? C.k : C.t, a: g });
      c.fillStyle = top ? C.k : "#57665E"; c.fillRect(690, y - 10, 200 * v / .12 * g, 20); tx(c, v.toFixed(3), 698 + 200 * v / .12 * g, y, { z: 18, m: 1, col: top ? C.k : C.g, a: g }); });
    tx(c, "illustrative ranks", 610, 670, { z: 15, col: C.g, a: O(t, 2.8) });
    ln(c, [[110, 690], [970, 690]], E(t, 2.3, .6), C.g, 2);
    c.save(); c.font = "800 36px Archivo"; const zw = c.measureText("Confidence: the ").width; c.restore();
    tx(c, "Confidence: the ", 110, 722, { z: 36, w: 800, a: O(t, 2.4) }); tx(c, "z-score", 110 + zw, 722, { z: 36, w: 800, col: C.k, a: O(t, 2.4) });
    // what goes to matching, by z band: T token search #1, W next in the fused list (duplicates skipped), L look around slot 1
    const SL = [["z ≥ 6.1", "TLLLL", "5 crops"], ["4 ≤ z < 6.1", "TWWWWLLLL", "9, then 10–30"], ["z < 4", "WTWWWLLLL", "9, then 10–30"]];
    SL.forEach(([lab, k, cap], r) => { const y = 752 + r * 46, f = O(t, 2.6 + r * .25); tx(c, lab, 110, y + 15, { z: 17, m: 1, col: C.g, a: f });
      [...k].forEach((ch, i) => { const x = 222 + i * 38, g = B(t, 2.7 + r * .25 + i * .04, .4); if (g <= 0) return; c.save(); c.globalAlpha = cl(g);
        if (ch === "T") { c.fillStyle = C.k; c.fillRect(x, y, 32, 30); } else if (ch === "W") { c.fillStyle = "rgba(72,107,25,.22)"; c.fillRect(x, y, 32, 30); c.strokeStyle = C.k; c.lineWidth = 1; c.strokeRect(x, y, 32, 30); } else { c.strokeStyle = C.k; c.lineWidth = 2; c.setLineDash([5, 4]); c.strokeRect(x + 1, y + 1, 30, 28); }
        c.restore(); tx(c, ch, x + 16, y + 15, { z: 16, w: 800, col: ch === "T" ? C.bg : C.t, al: "center", a: g }); });
      tx(c, cap, 222 + k.length * 38 + 8, y + 15, { z: 16, col: r ? C.g : C.k, w: r ? 400 : 700, a: f }); });
    tx(c, "T token search #1 · W fused list · L look around slot 1", 110, 902, { z: 15, col: C.g, a: O(t, 3.4) });
    const gz = B(t, 4, .5); box(c, 700, 738, 260, 54, { f: gz, st: C.k }); tx(c, "z = (s − μ) / σ", 830, 766, { z: 26, w: 700, al: "center", a: gz });
    [["s: best peak · μ, σ: top 200", C.t], ["z ≥ 6.1: early provisional answer", C.k], ["84 % of flights · 843/843 right", C.k]].forEach(([s, col], i) => tx(c, s, 700, 818 + i * 28, { z: 18, col, w: col === C.k ? 700 : 400, a: O(t, 4.2 + i * .1) }));
    // Coarse Recall@30 proof strip (big, scannable scores)
    const rf = O(t, 4.5); box(c, 110, 926, 860, 76, { f: rf, fill: "rgba(72,107,25,.09)", st: C.k, lw: 2 });
    tx(c, "RECALL@30", 132, 954, { z: 18, m: 1, w: 800, col: C.k, a: rf });
    tx(c, "to fine", 132, 980, { z: 16, col: C.g, a: rf });
    tx(c, "right place among the ≤ 30 crops sent to fine matching (looks included; 5 when z ≥ 6.1)", 110, 1022, { z: 16, col: C.g, a: rf });
    [["98.6 %", "dev1"], ["98.2 %", "dev2"], ["98.9 %", "HyTES"], ["99.1 %", "Thermal-UAV"]].forEach(([v, n], i) => {
      const rx = 335 + i * 175;
      tx(c, v, rx, 954, { z: 30, w: 800, col: C.k, al: "center", a: rf });
      tx(c, n, rx, 984, { z: 18, w: 600, col: C.t, al: "center", a: rf });
    });
    ln(c, [[1015, 300], [1015, 1030]], E(t, .3, .8), C.t, 2);
    tx(c, "Diagonal looks", 1060, 316, { z: 36, w: 800, a: O(t, .8) });
    tx(c, "#1 is often the right place, a little off-centre.", 1060, 356, { z: 21, a: O(t, 1) });
    const mx = 1060, my = 410, ms = 380; cover(c, im.near, mx, my, ms, ms, E(t, 1) * .55, 500, 500, 1048, 1048);
    const cs = 210, dd = 40, cx0 = mx + ms / 2, cy0 = my + ms / 2, tr = [cx0 + 44, cy0 - 36];
    const f1 = E(t, 1.3, .4); c.strokeStyle = C.t; c.lineWidth = 4; c.globalAlpha = f1; c.strokeRect(cx0 - cs / 2, cy0 - cs / 2, cs, cs); c.globalAlpha = 1; tx(c, "#1", cx0 - cs / 2 + 8, cy0 - cs / 2 + 18, { z: 20, w: 700, a: f1 });
    [[1, -1], [-1, -1], [1, 1], [-1, 1]].forEach(([sx2, sy2], i) => { const f = B(t, 2 + i * .15, .4), x = cx0 + sx2 * dd, y = cy0 + sy2 * dd, hit = i === 0; if (f <= 0) return; c.save(); c.globalAlpha = cl(f); c.strokeStyle = hit && t > 2.9 ? C.k : "rgba(72,107,25,.6)"; c.lineWidth = hit && t > 2.9 ? 5 : 2; c.setLineDash(hit && t > 2.9 ? [] : [10, 8]); c.strokeRect(x - cs / 2, y - cs / 2, cs, cs); c.restore(); arrow(c, [cx0, cy0], [cx0 + sx2 * (dd - 4), cy0 + sy2 * (dd - 4)], E(t, 1.9 + i * .15, .3), C.k, 2); });
    const tf2 = B(t, 1.6); dot(c, ...tr, 9 * tf2, C.k); ring(c, ...tr, 9 * tf2, C.bg, 2); tx(c, "truth", tr[0] - 14, tr[1] - 18, { z: 20, w: 700, al: "right", a: tf2 });
    tx(c, "crop ≈ 600 m; shift 160 m (113 m per axis)", mx, my + ms + 28, { z: 18, col: C.g, a: E(t, 2.2) });
    tx(c, "the 4 looks fill slots 6–9; at z ≥ 6.1 they are the only other crops", mx, my + ms + 56, { z: 18, col: C.g, a: E(t, 2.4) });
    const gx = 1500, g0 = 760, gH = 270, k = gH / 160; tx(c, "Points gained", gx, 432, { z: 24, w: 700, a: E(t, 3.1) }); tx(c, "over no looks, by shift", gx, 460, { z: 19, col: C.g, a: E(t, 3.1) });
    ln(c, [[gx, g0], [gx + 300, g0]], E(t, 3.2, .4), C.g, 2);
    [["80", 77], ["120", 134], ["160", 156], ["200", 119], ["240", 37], ["320", 50]].forEach(([n, v], i) => { const x = gx + 10 + i * 48, h = v * k * E(t, 3.3 + i * .08, .45), ours = n === "160"; c.fillStyle = ours ? C.k : "#57665E"; c.fillRect(x, g0 - h, 34, h); tx(c, n, x + 17, g0 + 18, { z: 16, m: 1, col: ours ? C.k : C.g, al: "center", a: E(t, 3.3) }); if (ours) tx(c, "+156", x + 17, g0 - h - 16, { z: 18, w: 800, col: C.k, al: "center", a: E(t, 3.8) }); });
    tx(c, "shift, m", gx + 300, g0 + 44, { z: 16, col: C.g, al: "right", a: E(t, 3.4) });
    up(c, "160 m: the most points; no setting adds a wrong answer", 1060, 900, t, 4, { z: 22, w: 700, col: C.k }); up(c, "Ablation on the submitted code (dev1, dev2, HyTES val)", 1060, 932, t, 4.1, { z: 18, col: C.g });
  };

  // ----- 07 LoFTR: more accurate and faster; rectification, then matching
  S.fine1 = (c, t) => {
    // Keep the matcher story looping while the slide is on screen.
    t %= 40;
    const X0 = 130, Y0 = 860, X1 = 920, lx = v => X0 + (Math.log(v) - Math.log(14)) / (Math.log(66) - Math.log(14)) * (X1 - X0), ly = v => Y0 - (v - 2) / 7.4 * 500;
    ln(c, [[X0, 340], [X0, Y0], [X1, Y0]], E(t, .2, .6), C.g, 3); tx(c, "↑ points per image pair (out of 10)", X0 + 14, 336, { z: 22, col: C.g, a: E(t, .4) }); tx(c, "time per image pair (ms, log) →", X1, Y0 + 44, { z: 20, col: C.g, a: E(t, .4), al: "right" });
    // numeric ticks on both axes
    const tf7 = E(t, .45, .4);
    [3, 5, 7, 9].forEach(v => { const yy = ly(v); ln(c, [[X0 - 7, yy], [X0, yy]], tf7, C.g, 2); tx(c, String(v), X0 - 13, yy, { z: 16, m: 1, col: C.g, al: "right", a: tf7 }); });
    [15, 20, 30, 45, 60].forEach(v => { const xx = lx(v); ln(c, [[xx, Y0], [xx, Y0 + 7]], tf7, C.g, 2); tx(c, String(v), xx, Y0 + 21, { z: 16, m: 1, col: C.g, al: "center", a: tf7 }); });
    [["XoFTR", 48, 2.67], ["EDM", 17, 3.15], ["ALIKED + LightGlue", 38, 3.45], ["ELoFTR", 58, 3.7]].forEach(([n, a, b], i) => { const f = B(t, .6 + i * .15); dot(c, lx(a), ly(b), 10 * f, "#57665E"); tx(c, n, lx(a) + (a > 50 ? -14 : 18), ly(b) + (a > 50 ? -26 : 0), { z: 22, col: C.g, a: f, al: a > 50 ? "right" : "left" }); });
    const P = [["Pretrained MINIMA-LoFTR", 29, 4.64], ["Thermal-SAT base", 28, 6.87], ["Our two matchers", 20, 8.73]].map(([n, a, b]) => [n, lx(a), ly(b)]);
    P.forEach(([name, x, y], i) => {
      const d = 1.4 + i * .9, f = B(t, d), ours = i === 2;
      if (i) {
        const [, previousX, previousY] = P[i - 1];
        const end = [mix(previousX, x, .86), mix(previousY, y, .86)];
        arrow(c, [previousX, previousY - 20], end, E(t, d - .45, .45), C.k, 4);
      }
      dot(c, x, y, (ours ? 18 : 13) * f, ours ? C.k : C.t);
      const labelX = x + (ours ? 30 : 24), labelSize = ours ? 34 : 28;
      tx(c, name, labelX, y, { z: labelSize, w: 750, a: f, col: ours ? C.k : C.t });
      if (i) {
        c.save();
        c.font = `750 ${labelSize}px Archivo`;
        const labelWidth = c.measureText(name).width;
        c.restore();
        tx(c, ours ? "**" : "*", labelX + labelWidth + 4, y - 9, { z: 18, w: 750, a: f, col: ours ? C.k : C.t });
      }
    });
    const g = O(t, 3.4); [["4.6 → 8.7", "points per pair, pretrained → ours"], ["29 → 20 ms", "per pair on A100, pretrained → ours"]].forEach(([a, b], i) => { tx(c, a, 700, 350 + i * 84, { z: 34, w: 800, col: C.k, a: g }); tx(c, b, 700, 384 + i * 84, { z: 20, col: C.g, a: g }); });
    up(c, "Held-out thermal–satellite pairs, each matcher tested on its own.", 110, 927, t, 3.6, { z: 20, col: C.g });
    up(c, "* Thermal-SAT base: MINIMA-LoFTR, coarse transformer tuned on Thermal-UAV.", 110, 957, t, 3.6, { z: 20, col: C.g });
    up(c, "** Low-altitude adapter below 1 km, fine-tuned backbone at 1 km and above.", 110, 987, t, 3.6, { z: 20, col: C.g });
    ln(c, [[1050, 310], [1050, 960]], E(t, .3, .8), C.l, 2);
    // what fine matching receives: the candidate place from coarse, the map crop around it, and what goes into LoFTR
    tx(c, "What LoFTR gets", 1100, 320, { z: 30, w: 800, a: O(t, .4) });
    // two small steps, then a wide "Into LoFTR" box where the photo and the map window are large enough to see
    const by = 345, bh = 186, BX = [[1100, 168], [1300, 168], [1500, 310]], f0 = B(t, .6, .5), f1 = B(t, .95, .5), f2 = B(t, 1.3, .5);
    [[f0, "From coarse", ["a candidate place", "+ its rank"]], [f1, "Map crop", ["600 m + photo’s area,", "at the photo’s scale"]]].forEach(([f, h, ls], i) => { const [bx, bw] = BX[i]; box(c, bx, by, bw, bh, { f, st: C.l, lw: 2 }); if (f < .05) return;
      al(c, f, () => { tx(c, h, bx + 14, by + 26, { z: 21, w: 750, col: C.k }); if (i === 0) { cover(c, im.mid, bx + 14, by + 46, 140, 80, 1); dot(c, bx + 84, by + 86, 6, C.k); ring(c, bx + 84, by + 86, 14, C.k, 2); } else { cover(c, im.crop, bx + 14, by + 46, 140, 80, 1); c.strokeStyle = C.k; c.lineWidth = 2; c.strokeRect(bx + 14, by + 46, 140, 80); }
        ls.forEach((l, j) => tx(c, l, bx + 14, by + 148 + j * 22, { z: 16, col: C.t })); }); });
    { const [bx, bw] = BX[2]; box(c, bx, by, bw, bh, { f: f2, st: C.k, lw: 3 }); if (f2 > .05) al(c, f2, () => { tx(c, "Into LoFTR", bx + 14, by + 26, { z: 21, w: 750, col: C.k });
      c.fillStyle = "#F7F9F9"; c.fillRect(bx + 14, by + 44, 120, 112); thAt(c, bx + 78, by + 106, .33, 1);
      const w = wins[2]; cover(c, im.crop, bx + 150, by + 50, 146, 110, 1, w.x, w.y, 640, 480); c.strokeStyle = C.k; c.lineWidth = 2; c.strokeRect(bx + 150, by + 50, 146, 110);
      tx(c, "+", bx + 142, by + 104, { z: 22, w: 800, col: C.k, al: "center" });
      tx(c, "rectified photo", bx + 74, by + 172, { z: 15, col: C.t, al: "center" }); tx(c, "640 × 480 map window", bx + 223, by + 172, { z: 15, col: C.t, al: "center" }); }); }
    [[1268, f1], [1468, f2]].forEach(([ax, f]) => arrow(c, [ax + 2, by + 92], [ax + 28, by + 92], f, C.k, 3));
    tx(c, "How LoFTR matches", 1100, 570, { z: 30, w: 800, a: O(t, 1.4) });
    // one photo throughout: the rectification ends by fading into the rectified frame at the same place, and the matches are drawn on that frame
    const QC = [1205, 742], QS = .56, k1 = E(t, 1.4, 1.1), k2 = E(t, 3.2, 1.1), k3 = E(t, 5, 1.2), ef = E(t, 6.4, .8);
    warpMesh(c, im.str, ...QC, QS, k1, k2, k3, E(t, .8) * (1 - ef)); thAt(c, ...QC, QS, ef);
    if (t < 6.4) { const st = t < 3 ? "undistort the lens" : t < 4.8 ? "remove the tilt (metadata)" : "turn north-up, at matching scale"; tx(c, "Rectify: " + st, 1100, 870, { z: 21, w: 700, col: C.k, a: E(t, 1) }); }
    const Bf = E(t, 7.2, .8); if (Bf > .01) { const w = wins[2], x2 = 1520, y2 = 622, k2 = 280 / 640, b0 = w.x, b1 = w.y, rs = E(t, 10.6, 2.6);
      cover(c, im.crop, x2, y2, 280, 480 * k2, Bf * .7, b0, b1, 640, 480); c.strokeStyle = C.l; c.lineWidth = 2; c.globalAlpha = Bf; c.strokeRect(x2, y2, 280, 480 * k2); c.globalAlpha = 1;
      w.p.forEach((p, i) => { if (i % 3) return; const f = cl((t - 7.8 - (i % 90) / 90 * 1.8) * 2); if (f <= 0) return; const ok = p[4], a = ok ? 1 : 1 - rs; if (a < .01) return; const A2 = thPt(...QC, QS, p[0] + 4, p[1] + 4), B2 = [x2 + (p[2] - b0 + 4) * k2, y2 + (p[3] - b1 + 4) * k2], col = ok ? (rs > .2 ? C.k : C.t) : (rs > .05 ? "#83100A" : C.t);
        al(c, a * Bf * .8, () => { ln(c, [A2, B2], f, col, 1.1); dot(c, ...A2, 2.2, col); if (f > .98) dot(c, ...B2, 2.2, col); }); });
      tx(c, rs > .1 ? "Match: inliers (lime) kept, outliers (red) dropped" : "Match: every mutual best pair", 1100, 870, { z: 21, w: 700, col: C.k, a: Bf }); }
    const st = [["8 × 8 pixel cells, each with a feature", " (backbone)", 1.6], ["Cells compare within and across images", " (coarse transformer)", 2.3], ["Keep every mutual best pair", " · refinement step not run", 3]];
    st.forEach(([a, b, d], i) => { const yy = 912 + i * 30, f = O(t, d); tx(c, a, 1100, yy, { z: 20, w: 700, a: f }); c.save(); c.font = "700 20px Archivo"; const wA = c.measureText(a).width; c.restore(); tx(c, b, 1100 + wA, yy, { z: 18, col: C.g, a: f }); });
  };

  // ----- 08 one matcher per height band; window by window, then RANSAC
  S.fine2 = (c, t) => {
    const rx = 150, ry0 = 905, rm = 585, ry1 = 345, ky = h => h < 1000 ? ry0 - h / 1000 * (ry0 - rm) : rm - (h - 1000) / 2000 * (rm - ry1);
    ln(c, [[rx, ry0], [rx, ry1]], E(t, .2, .6), C.g, 3); [[0, "0"], [1000, "1 km"], [3000, "3 km"]].forEach(([h, n]) => tx(c, n, rx - 16, ky(h), { z: 20, m: 1, col: h === 1000 ? C.k : C.g, al: "right", a: E(t, .4) }));
    ln(c, [[rx, rm], [960, rm]], E(t, .6, .6), C.k, 2, [10, 9]);
    const alt = t < 40 ? (t > 3 ? 1450 + 1250 * Math.sin((t - 3) * .7 - Math.PI / 2) : 200) : 2400, hi = alt >= 1000; al(c, E(t, 1), () => drone(c, rx, ky(cl(alt, 120, 2900)), .45, 0, C.t, t));
    const rows = [["High-altitude backbone-FT", "≥ 1 km · bar 145", [["ResNet, early layers", "kept", 0], ["ResNet L2–L3", "trained", 1], ["Coarse transformer", "trained", 1]], "HyTES 1–3 km + Thermal-UAV (40 %)", 370, true], ["Low-altitude adapter", "< 1 km · bar 218", [["ResNet", "frozen", 0], ["Residual adapter", "0.66 M, trained", 1], ["Coarse transformer", "frozen, from base", 0]], "HyTES below 1 km + Thermal-UAV (20 %)", 660, false]];
    rows.forEach(([a, b, bl, d, y, isHi], i) => { const f = O(t, .7 + i * .6), act = t > 3 && t < 40 && hi === isHi; tx(c, a, 220, y, { z: 30, w: 800, a: f, col: act || t >= 40 ? C.k : C.t }); tx(c, b, 950, y, { z: 22, w: 700, m: 1, col: C.k, a: f, al: "right" }); bl.forEach(([n, s, on], j) => blk(c, 220 + j * 248, y + 30, 232, 78, n, s, on, B(t, .9 + i * .6 + j * .1, .4))); tx(c, "trained on " + d, 220, y + 140, { z: 20, col: C.g, a: f }); if (act) { c.strokeStyle = rgba(C.k, .45); c.lineWidth = 2; c.strokeRect(206, y - 28, 760, 196); } });
    up(c, "Both start from the Thermal-SAT base; the photo’s height picks one.", 220, 912, t, 2.2, { z: 20, w: 700, col: C.k });
    up(c, "Thermal-SAT base: public MINIMA-LoFTR, ResNet unchanged,", 220, 942, t, 2.4, { z: 18, col: C.g }); up(c, "coarse transformer fine-tuned on Thermal-UAV thermal–map pairs.", 220, 966, t, 2.5, { z: 18, col: C.g });
    ln(c, [[1010, 310], [1010, 960]], E(t, .3, .8), C.l, 2);
    tx(c, "Window by window", 1060, 320, { z: 32, w: 800, a: O(t, .8) });
    const x = 1060, y = 350, s = 300, k = s / 895; cover(c, im.crop, x, y, s, s, E(t, .9) * .8); c.strokeStyle = C.l; c.lineWidth = 2; c.strokeRect(x, y, s, s);
    const N = [38, 41, 795], T0 = 1.4, dt = .9;
    wins.slice(0, 3).forEach((w, i) => { const a = T0 + i * dt, f = E(t, a, .35), on = i === 2 ? t > a : (t > a && t < a + dt), ok = i === 2; if (f <= 0) return; c.strokeStyle = ok ? C.k : C.t; c.globalAlpha = on ? f : .22; c.lineWidth = on ? 5 : 2; c.strokeRect(x + w.x * k, y + w.y * k, 640 * k, 480 * k); c.globalAlpha = 1; });
    const BX = 1500, BW = 200;
    ["Window 1", "Window 2", "Window 3", "Window 4"].forEach((n, i) => { const yy = 384 + i * 66, a = T0 + i * dt, f = i < 3 ? E(t, a + .2, .4) : E(t, T0 + 3 * dt, .4), ok = i === 2; tx(c, n, 1380, yy, { z: 22, w: 700, a: f, col: ok ? C.k : C.t }); if (i < 3) { const bw = Math.max(5, BW * N[i] / 860 * f); c.fillStyle = ok ? C.k : "#57665E"; c.fillRect(BX, yy - 9, bw, 18); tx(c, String(N[i]), BX + bw + 10, yy, { z: 18, w: 700, m: 1, col: ok ? C.k : C.g, a: f }); if (t > a + .5) ok ? tick(c, 1790, yy, E(t, a + .5, .3)) : cross(c, 1790, yy, E(t, a + .5, .3), C.g); } else tx(c, "not needed", BX, yy, { z: 20, col: C.g, a: f }); });
    const lx = BX + BW * 322 / 860; ln(c, [[lx, 362], [lx, 534]], E(t, T0 + 2 * dt, .4), C.t, 2, [6, 6]); tx(c, "322 inliers: stop early", lx + 8, 352, { z: 16, m: 1, col: C.t, a: E(t, T0 + 2 * dt) });
    // RANSAC on window 3, slow: pairs appear, then outliers fade and inliers turn lime (loops live)
    const w = wins[2], ra = 4.2, x1 = 1060, yb = 720, k1 = 180 / 409, x2 = 1260, k2 = 226 / 640, b0 = w.x, b1 = w.y, lt = t < 40 ? Math.max(0, t - ra) % 9 : 8, rs = E(lt, 2.4, 3), appear = cl(lt / 1.6);
    tx(c, "RANSAC on window 3", 1060, 692, { z: 24, w: 800, a: O(t, ra - .2) });
    const RC = [1150, 818], RS = .56; thAt(c, ...RC, RS, E(t, ra)); cover(c, im.crop, x2, yb, 226, 480 * k2, E(t, ra) * .75, b0, b1, 640, 480);
    if (t > ra) w.p.filter((p, i) => p[4] || i % 2 === 0).forEach((p, i) => { if ((i % 60) / 60 > appear) return; const ok = p[4], a = ok ? mix(.35, .85, rs) : (1 - rs) * .5; if (a < .01) return; const A2 = thPt(...RC, RS, p[0] + 4, p[1] + 4), Bq = [x2 + (p[2] - b0 + 4) * k2, yb + (p[3] - b1 + 4) * k2], col = ok && rs > .4 ? C.k : C.t; if (i % 3 === 0) ln(c, [A2, Bq], 1, ok && rs > .4 ? rgba(C.k, a * .55) : `rgba(238,242,238,${a * .45})`, 1.2); dot(c, ...A2, 2.2, col); dot(c, ...Bq, 2.2, col); });
    [["Pairs from LoFTR:", "right and wrong mixed", ra], ["RANSAC fits the one", "homography most agree with", ra + 1.4], ["Pairs within 8 px are inliers;", "≥ 218 (<1 km) / ≥ 145 (≥1 km) passes", ra + 2.6]].forEach(([a, b, d], i) => { const f = O(t, d); tx(c, String(i + 1), 1515, 742 + i * 66, { z: 28, w: 800, col: C.k, a: f }); tx(c, a, 1548, 732 + i * 66, { z: 20, a: f }); tx(c, b, 1548, 758 + i * 66, { z: 20, a: f }); });
  };

  window.SCENES = S;
})();
