// Team 5709 end-term deck. Build: node build.js && python3 motion.py
// Every number is taken from CLEAN_MAIN_BENCHMARK.md (main 9cd7c2d, final-dance 0454a99)
// or from the end-term report; the source is noted next to each one.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const OUT = process.argv[2] || "deck_raw.pptx";
const A = (f) => path.join(__dirname, "assets", f);

// ------------------------------------------------------------------ design tokens
const F = { head: "Space Grotesk", body: "Inter", mono: "JetBrains Mono" };
const C = {
  bg: "0A0B0E", panel: "15171C", panel2: "1C1F26", line: "2C3039",
  text: "F3F0EA", muted: "A3A9B5", dim: "6E7480",
  hot: "FF7A1A", gold: "FFC53D", ember: "F2545B", violet: "A472FF", ice: "8FC9EA", mint: "5FD3A6",
};
const SW = 13.333, SH = 7.5, MX = 0.6;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Team 5709";
pres.title = "UAV visual geo-localisation, team 5709";
pres.theme = { headFontFace: F.head, bodyFontFace: F.body };

const motion = { slides: [] }; // sidecar for motion.py
let slideNo = 0;
let afterDivider = false;
let uid = 0;
const nm = (g, kind = "") => `a${g}${kind}_${++uid}`; // build group g, kind f(ade)/w(ipe)/z(oom)

// ------------------------------------------------------------------ helpers
function newSlide({ bg = "bg_content.jpg", kicker, title, notes, transition = "fade", trigger = "auto", footer = true }) {
  const s = pres.addSlide();
  const morphIn = afterDivider && kicker; afterDivider = false;
  if (morphIn) transition = "morph";
  slideNo += 1;
  s.background = { path: A(bg) };
  if (kicker) {
    s.addText(kicker.toUpperCase(), { x: MX, y: 0.42, w: 9, h: 0.3, fontFace: F.mono, fontSize: 11, color: C.hot, charSpacing: 3, margin: 0, isTextBox: true, objectName: morphIn ? "!!secnum" : "kicker" });
  }
  if (title) {
    s.addText(title, { x: MX, y: 0.72, w: SW - 2 * MX, h: 1.0, fontFace: F.head, fontSize: 30, bold: true, color: C.text, margin: 0, valign: "top", isTextBox: true, objectName: morphIn ? "!!sectitle" : "title", lineSpacingMultiple: 0.95 });
  }
  if (footer) {
    s.addText("5709  ·  UAV VISUAL GEO-LOCALISATION", { x: MX, y: 7.02, w: 6, h: 0.25, fontFace: F.mono, fontSize: 10, color: C.dim, margin: 0, isTextBox: true, objectName: "footer" });
    s.addText(String(slideNo).padStart(2, "0"), { x: SW - MX - 1, y: 7.02, w: 1, h: 0.25, fontFace: F.mono, fontSize: 10, color: C.dim, align: "right", margin: 0, isTextBox: true, objectName: "pageno" });
  }
  if (notes) s.addNotes(notes);
  motion.slides.push({ n: slideNo, transition, trigger });
  return s;
}

function card(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: o.r ?? 0.12,
    fill: { color: o.fill || C.panel, transparency: o.transparency ?? 8 },
    line: { color: o.line || C.line, width: o.lw ?? 0.75 },
    objectName: o.name || nm(o.g ?? 1),
  });
}

function txt(s, text, x, y, w, h, o = {}) {
  s.addText(text, {
    x, y, w, h, margin: o.margin ?? 0, isTextBox: true,
    fontFace: o.font || F.body, fontSize: o.size || 14, color: o.color || C.text,
    bold: o.bold || false, italic: o.italic || false, align: o.align || "left", valign: o.valign || "top",
    charSpacing: o.cs, lineSpacingMultiple: o.lsm || 1.08, paraSpaceAfter: o.psa,
    objectName: o.name || nm(o.g ?? 1, o.kind || ""),
    fit: o.fit,
  });
}

function label(s, text, x, y, w, o = {}) {
  txt(s, text.toUpperCase(), x, y, w, 0.25, { font: F.mono, size: o.size || 10.5, color: o.color || C.muted, cs: 2, g: o.g, name: o.name });
}

function stat(s, big, small, x, y, w, o = {}) {
  txt(s, big, x, y, w, o.bh || 0.9, { font: F.head, size: o.size || 48, bold: true, color: o.color || C.hot, g: o.g, kind: o.kind || "z" });
  txt(s, small, x, y + (o.bh || 0.9) + 0.02, w, o.sh || 0.6, { size: o.ssize || 14, color: C.muted, g: o.g });
}

function arrow(s, x1, y1, x2, y2, o = {}) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2);
  s.addShape(pres.shapes.LINE, {
    x, y, w: Math.max(Math.abs(x2 - x1), 0.001), h: Math.max(Math.abs(y2 - y1), 0.001),
    flipH: x2 < x1, flipV: y2 < y1,
    line: { color: o.color || C.dim, width: o.w || 1.5, endArrowType: o.noHead ? undefined : "triangle", dashType: o.dash },
    objectName: o.name || nm(o.g ?? 1, "w"),
  });
}

function chip(s, text, x, y, o = {}) {
  const w = o.w || (0.16 + text.length * 0.085);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.32, rectRadius: 0.16, fill: { color: o.fill || C.hot, transparency: o.ft ?? 82 }, line: { color: o.color || C.hot, width: 0.75 }, objectName: nm(o.g ?? 1) });
  txt(s, text.toUpperCase(), x, y, w, 0.32, { font: F.mono, size: 10, color: o.color || C.hot, align: "center", valign: "middle", cs: 1.5, g: o.g ?? 1 });
}

function img(s, file, x, y, w, h, o = {}) {
  s.addImage({ path: A(file), x, y, w, h, rounding: o.round || false, sizing: o.cover ? { type: "cover", w, h } : undefined, objectName: o.name || nm(o.g ?? 1, o.kind || ""), altText: o.alt || "" });
}

function video(s, file, poster, x, y, w, h) {
  const b64 = "data:image/png;base64," + fs.readFileSync(A(poster)).toString("base64");
  s.addMedia({ type: "video", path: A(file), cover: b64, x, y, w, h, objectName: "vid_" + (++uid) });
}

function frame(s, x, y, w, h, o = {}) {
  s.addShape(pres.shapes.RECTANGLE, { x: x - 0.04, y: y - 0.04, w: w + 0.08, h: h + 0.08, fill: { color: C.panel }, line: { color: o.color || C.line, width: o.lw || 1 }, objectName: nm(o.g ?? 1) });
}

const chartBase = {
  catAxisLabelColor: C.muted, valAxisLabelColor: C.muted,
  catAxisLabelFontFace: F.body, valAxisLabelFontFace: F.body,
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  dataLabelFontFace: F.mono, dataLabelFontSize: 11, dataLabelColor: C.text,
  valGridLine: { color: "2C3039", size: 0.5 }, catGridLine: { style: "none" },
  catAxisLineShow: false, valAxisLineShow: false,
  legendFontFace: F.body, legendFontSize: 12, legendColor: C.muted,
  plotArea: { fill: { color: C.bg, transparency: 100 } },
};

// ------------------------------------------------------------------ section divider (with the pipeline strip motif)
const SECTIONS = ["Data", "Pipeline", "Coarse search", "Fine matching", "On the board", "Results"];
function divider(idx, title, sub, notes) {
  const s = newSlide({ bg: "bg_section.jpg", notes, transition: "push", footer: false });
  txt(s, String(idx + 1).padStart(2, "0"), MX, 1.0, 4, 2.0, { font: F.head, size: 150, bold: true, color: C.hot, g: 1, kind: "z", name: "!!secnum" });
  txt(s, title, MX, 3.15, 9.5, 1.1, { font: F.head, size: 54, bold: true, color: C.text, g: 2, name: "!!sectitle" });
  txt(s, sub, MX, 4.3, 8.5, 0.9, { size: 20, color: C.muted, g: 3 });
  // pipeline strip, current section lit
  const y = 6.3, w = (SW - 2 * MX) / SECTIONS.length;
  SECTIONS.forEach((t, i) => {
    const on = i === idx;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX + i * w, y, w: w - 0.12, h: 0.5, rectRadius: 0.25, fill: { color: on ? C.hot : C.panel, transparency: on ? 0 : 20 }, line: { color: on ? C.hot : C.line, width: 0.75 }, objectName: `!!strip${i}` });
    s.addText(`${String(i + 1).padStart(2, "0")}  ${t}`, { x: MX + i * w, y, w: w - 0.12, h: 0.5, fontFace: F.mono, fontSize: 11, color: on ? C.bg : C.muted, bold: on, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `!!stript${i}` });
  });
  afterDivider = true;
  return s;
}

// ================================================================== 1 TITLE
{
  const s = newSlide({ bg: "bg_title.jpg", footer: false, transition: "fade", notes:
    "(0:45) Team 5709. Our engine takes one thermal frame from a drone and its metadata row, and finds where the drone was on a Cartosat-3 satellite map, on a Jetson Orin NX at 15 W, in under 30 seconds. Every frame stands alone. The picture on the right is a real dev2 thermal frame, flown at 341 m, laid at its true position on the dev2 Cartosat-3 map." });
  txt(s, "IDEAFORGE  ·  END-TERM  ·  TEAM 5709", MX, 0.75, 7, 0.3, { font: F.mono, size: 12, color: C.hot, cs: 3, g: 1 });
  txt(s, "Finding a thermal photo on a satellite map", MX, 1.35, 7.0, 2.6, { font: F.head, size: 54, bold: true, color: C.text, lsm: 0.92, g: 2 });
  txt(s, "Cross-modal thermal to Cartosat-3 geolocation, one frame at a time, on a Jetson Orin NX at 15 W", MX, 4.0, 6.6, 0.9, { size: 18, color: C.muted, g: 3 });
  [["0.961", "dev1 score"], ["0.904", "dev2 score"], ["2", "wrong answers in 5,364 test frames"]].forEach(([b, l], i) => {
    const x = MX + i * 2.25;
    txt(s, b, x, 5.25, 2.1, 0.75, { font: F.head, size: 40, bold: true, color: i === 2 ? C.gold : C.hot, g: 4 + i, kind: "z" });
    txt(s, l, x, 6.0, 2.0, 0.6, { size: 13, color: C.muted, g: 4 + i });
  });
  frame(s, 7.85, 0.6, 4.88, 6.05, { g: 1, color: "3A2A22" });
  img(s, "d2_hero.png", 7.85, 0.6, 4.88, 6.05, { g: 1, alt: "dev2 thermal frame at its true position on the dev2 map" });
  txt(s, "Real dev2 frame (341 m) at its true position on the dev2 Cartosat-3 map", 7.85, 6.75, 4.88, 0.3, { size: 11, color: C.dim, g: 2 });
}

// ================================================================== 2 TASK
{
  const s = newSlide({ kicker: "The task", title: "One thermal frame in, one position out, within 30 seconds", notes:
    "(1:15) Input: a 320 by 256 thermal frame plus one metadata row with height above take-off, attitude, intrinsics and a rough position. The truth is within 5 km of that position, so the search disc is about 79 square kilometres. Output: latitude and longitude, or no match. Offline, on the Orin NX at 15 W, 30 seconds per frame, and nothing carried from one frame to the next." });
  // input
  label(s, "Input, per frame", MX, 1.95, 3.2, { g: 1 });
  frame(s, MX, 2.35, 3.2, 2.56, { g: 1 });
  img(s, "d2_raw.png", MX, 2.35, 3.2, 2.56, { g: 1 });
  txt(s, "320 × 256 thermal frame", MX, 5.05, 3.4, 0.3, { size: 14, bold: true, g: 1 });
  txt(s, "plus one metadata row: height above take-off, yaw / pitch / roll, intrinsics, a position within 5 km", MX, 5.4, 3.3, 1.0, { size: 13, color: C.muted, g: 1 });
  arrow(s, 4.05, 3.75, 4.85, 3.75, { color: C.hot, w: 2, g: 2 });
  // disc
  label(s, "Search disc", 5.05, 1.95, 3, { g: 2 });
  img(s, "d2_disc.png", 5.05, 2.3, 3.1, 3.1, { round: true, g: 2, kind: "z" });
  s.addShape(pres.shapes.OVAL, { x: 5.05, y: 2.3, w: 3.1, h: 3.1, fill: { color: C.bg, transparency: 100 }, line: { color: C.ice, width: 1.25, dashType: "dash" }, objectName: nm(2) });
  txt(s, "r = 5 km  ·  ≈ 79 km² of the dev2 Cartosat-3 map", 4.85, 5.55, 3.6, 0.6, { size: 13, color: C.muted, align: "center", g: 2 });
  arrow(s, 8.4, 3.75, 9.2, 3.75, { color: C.hot, w: 2, g: 3 });
  // output
  label(s, "Output", 9.4, 1.95, 3, { g: 3 });
  card(s, 9.4, 2.35, 3.33, 1.45, { g: 3, line: C.hot });
  txt(s, "lat, lon", 9.6, 2.5, 3, 0.6, { font: F.head, size: 30, bold: true, color: C.hot, g: 3 });
  txt(s, "or no match, which scores 0", 9.6, 3.15, 3, 0.4, { size: 14, color: C.muted, g: 3 });
  const cons = ["Jetson Orin NX, 15 W", "≤ 30 s per frame", "Fully offline", "No state between frames"];
  cons.forEach((t, i) => { chip(s, t, 9.4, 4.1 + i * 0.45, { w: 3.33, g: 4, color: i % 2 ? C.ice : C.gold, fill: i % 2 ? C.ice : C.gold }); });
}

// ================================================================== 3 WHY HARD
{
  const s = newSlide({ kicker: "Why it is hard", title: "Four things stand between a thermal frame and the map", notes:
    "(1:30) One, different physics: the frame records heat, the map records reflected daylight, and contrast flips between day and night. Two, a tiny frame over a huge range: with dev2's 202 px focal length a frame spans 158 m across at 100 m and 4.7 km at 3,000 m. Three, the metadata height is above take-off, not above the ground, so on hills the scale is wrong. Four, one shot: no tracking, no feedback, and a wrong answer costs minus 20." });
  const items = [
    ["01", "Different physics", "The frame records heat; the PAN map records reflected daylight. Contrast flips between day and night, and water, haze and bare fields give few edges.", C.hot],
    ["02", "Small frame, huge range", "320 × 256 px. With dev2's fx = 202 px a frame spans 158 m across at 100 m and 4.7 km at 3,000 m.", C.gold],
    ["03", "Height is above take-off", "Metadata altitude is not height above the ground. Over 100 hilly Grand Blanco frames it put the scale off by 12.6 % (median), 36.5 % (p95).", C.violet],
    ["04", "One shot per frame", "No tracking, no feedback, no state between frames. A wrong answer costs −20, so the engine has to know when to stay silent.", C.ember],
  ];
  items.forEach(([n, h, b, col], i) => {
    const x = MX + i * 3.07, y = 2.05, w = 2.87, hh = 4.6;
    card(s, x, y, w, hh, { g: i + 1 });
    txt(s, n, x + 0.3, y + 0.3, 2, 0.8, { font: F.head, size: 44, bold: true, color: col, g: i + 1 });
    txt(s, h, x + 0.3, y + 1.25, w - 0.5, 0.8, { font: F.head, size: 20, bold: true, g: i + 1 });
    txt(s, b, x + 0.3, y + 2.1, w - 0.55, 2.4, { size: 14, color: C.muted, g: i + 1 });
  });
}

// ================================================================== 4 SCORING
{
  const s = newSlide({ kicker: "Scoring", title: "A wrong answer costs as much as two perfect ones", notes:
    "(1:15) Error is the WGS84 geodesic distance. Sigma grows with height: at 100 m it is about 8 m, at 1 km about 17 m. Plus 10 within 1 sigma, 6 within 2, 3 within 4, 0 up to 8 sigma or for no match, and minus 20 beyond 8 sigma. One wrong answer wipes out two perfect ones, so abstaining when unsure is part of the method." });
  // points per band, drawn as shapes so each bar can wipe in
  const bands = [["≤ 1σ", 10, C.hot], ["≤ 2σ", 6, "FF9A4A"], ["≤ 4σ", 3, C.gold], ["≤ 8σ or no match", 0, C.dim], ["> 8σ", -20, C.ember]];
  const x0 = 5.15, unit = 0.16; // inches per point
  s.addShape(pres.shapes.LINE, { x: x0, y: 1.95, w: 0, h: 4.7, line: { color: C.line, width: 1 }, objectName: nm(1) });
  bands.forEach(([t, v, col], i) => {
    const y = 2.05 + i * 0.92;
    txt(s, t, MX, y + 0.12, 2.3, 0.45, { size: 15, color: C.text, g: 1 + i });
    if (v !== 0) {
      const w = Math.abs(v) * unit;
      s.addShape(pres.shapes.RECTANGLE, { x: v > 0 ? x0 : x0 - w, y, w, h: 0.66, fill: { color: col }, line: { color: col, width: 0 }, objectName: nm(1 + i, "w") });
    }
    const lbl = v > 0 ? `+${v}` : String(v).replace("-", "−");
    txt(s, lbl, v >= 0 ? x0 + Math.abs(v) * unit + 0.12 : x0 + 0.12, y + 0.08, 1.0, 0.5, { font: F.head, size: 22, bold: true, color: v < 0 ? C.ember : v === 0 ? C.muted : col, g: 1 + i });
  });
  card(s, 8.25, 1.95, 4.48, 2.35, { g: 2 });
  label(s, "Tolerance per frame", 8.5, 2.15, 4, { g: 2 });
  txt(s, "σ = √(8² + (3·GSD)²) m", 8.5, 2.5, 4.1, 0.55, { font: F.mono, size: 20, bold: true, color: C.gold, g: 2 });
  txt(s, "GSD = max(h, 100 m) / fx", 8.5, 3.1, 4.1, 0.4, { font: F.mono, size: 15, color: C.text, g: 2 });
  txt(s, "score = points / (10 × frames)", 8.5, 3.55, 4.1, 0.4, { font: F.mono, size: 15, color: C.text, g: 2 });
  card(s, 8.25, 4.5, 4.48, 2.15, { g: 3 });
  label(s, "dev2, fx = 202 px", 8.5, 4.7, 4, { g: 3 });
  [["100 m", "σ = 8.2 m"], ["1,000 m", "σ = 16.8 m"], ["3,000 m", "σ = 45.2 m"]].forEach(([a, b], i) => {
    txt(s, a, 8.5, 5.1 + i * 0.45, 1.6, 0.4, { font: F.mono, size: 15, color: C.muted, g: 3 });
    txt(s, b, 10.2, 5.1 + i * 0.45, 2.4, 0.4, { font: F.mono, size: 15, bold: true, color: C.text, g: 3 });
  });
}

// ================================================================== 5 HEADLINE
{
  const s = newSlide({ kicker: "Where we landed", title: "0.961 on dev1 and 0.904 on dev2, with no wrong answer on either", notes:
    "(1:00) The headline, before the detail. Final engine, main commit 9cd7c2d, run through the production serve entry point on the A100 server. dev1 0.961, dev2 0.904, zero wrong answers on both. Outside dev1 and dev2: Thermal-UAV 0.954 and HyTES 0.763. Across all 26 cases, 5,364 frames, there were 2 wrong answers and no late results. The board numbers come in section 5." });
  const big = [["0.961", "dev1  ·  484 of 500 answered  ·  0 wrong", C.hot], ["0.904", "dev2  ·  488 of 500 answered  ·  0 wrong", C.hot]];
  big.forEach(([b, l, col], i) => {
    const x = MX + i * 6.15;
    card(s, x, 1.95, 5.95, 2.45, { g: 1 + i });
    txt(s, b, x + 0.35, 2.05, 5, 1.5, { font: F.head, size: 88, bold: true, color: col, g: 1 + i, kind: "z" });
    txt(s, l, x + 0.4, 3.6, 5.4, 0.5, { font: F.mono, size: 13, color: C.muted, g: 1 + i });
  });
  const small = [["0.954", "Thermal-UAV, 2,350 real DJI frames"], ["0.763", "HyTES, 15 sites, 1,018 frames up to 2,750 m"], ["2", "wrong answers in 5,364 frames, 26 cases"], ["0", "late results"]];
  small.forEach(([b, l], i) => {
    const x = MX + i * 3.07;
    txt(s, b, x, 4.75, 2.9, 0.85, { font: F.head, size: 44, bold: true, color: i >= 2 ? C.gold : C.text, g: 3 + i, kind: "z" });
    txt(s, l, x, 5.6, 2.8, 0.7, { size: 14, color: C.muted, g: 3 + i });
  });
  txt(s, "A100 server, production serve path, main 9cd7c2d.", MX, 6.55, 12, 0.3, { size: 11, color: C.dim, g: 7 });
}

// ================================================================== 01 DATA
divider(0, "Data", "Real drone thermal exists at about 300 m only, so the rest was rendered from NASA airborne thermal", "(0:15) Data.");

// 8 thermal training
{
  const s = newSlide({ kicker: "01 · Data", title: "Real drone thermal stops near 300 m, so we rendered 100 m to 3 km from NASA HyTES", notes:
    "(1:15) Thermal-UAV is real DJI thermal over Changsha, roughly 200 to 330 m. Nothing like it exists at 2 or 3 km. HyTES is NASA's airborne thermal imager. We took its calibrated strips, fixed their alignment to the map, rendered 320 by 256 views at 100 m to 3 km with random yaw and tilt, and balanced the set by land cover: 37,738 frames, 27,257 below 1 km and 10,481 from 1 to 3 km." });
  label(s, "Thermal-UAV, real DJI thermal, ~200–330 m", MX, 1.95, 5.5, { g: 1 });
  [0, 1, 2, 3].forEach((k) => {
    const x = MX + (k % 2) * 2.55, y = 2.35 + Math.floor(k / 2) * 2.2;
    img(s, `tuav_${k}.png`, x, y, 2.4, 2.05, { cover: true, g: 1 });
  });
  label(s, "HyTES, NASA airborne thermal, rendered", 6.15, 1.95, 6, { g: 2 });
  const steps = [["Calibrated strips", "HyTES L1 + L2 airborne thermal radiance"], ["Alignment fix", "Each flight line shifted onto the map"], ["Render", "320 × 256 views, 100–3,000 m, random yaw and tilt"], ["Balance", "By ESA WorldCover land cover and height"]];
  steps.forEach(([h, b], i) => {
    const y = 2.35 + i * 0.85;
    s.addShape(pres.shapes.OVAL, { x: 6.15, y: y + 0.08, w: 0.5, h: 0.5, fill: { color: C.hot, transparency: 80 }, line: { color: C.hot, width: 1 }, objectName: nm(2 + i) });
    txt(s, String(i + 1), 6.15, y + 0.08, 0.5, 0.5, { font: F.mono, size: 14, bold: true, color: C.hot, align: "center", valign: "middle", g: 2 + i });
    txt(s, h, 6.85, y, 5.8, 0.35, { font: F.head, size: 17, bold: true, g: 2 + i });
    txt(s, b, 6.85, y + 0.35, 5.8, 0.35, { size: 14, color: C.muted, g: 2 + i });
  });
  [["37,738", "rendered frames", C.text], ["27,257", "below 1 km", C.hot], ["10,481", "1 to 3 km", C.gold]].forEach(([b, l, col], i) => {
    stat(s, b, l, 6.15 + i * 2.2, 5.8, 2.1, { size: 30, bh: 0.55, color: col, g: 6, ssize: 13 });
  });
}

// 9 terrain x height heatmap (report, curated HyTES set)
{
  const s = newSlide({ kicker: "01 · Data", title: "Every land cover and height band is covered, from barren rock to city", notes:
    "(0:45) The curated HyTES set by land cover and height band. Cropland and grassland dominate below 1 km; the high bands are thinner but every terrain type has frames up to 3 km. This balance is what lets one matcher work over desert, farmland and town." });
  const bands = ["< 0.5", "0.5–1", "1–1.5", "1.5–2", "2–2.5", "2.5–3"];
  const rows = [["Barren", 449, 722, 531, 185, 0, 0], ["Cropland", 300, 2001, 712, 11, 0, 4], ["Forest", 143, 734, 157, 44, 123, 14], ["Grassland", 350, 744, 287, 39, 366, 40], ["Mixed", 91, 401, 350, 27, 55, 46], ["Shrubland", 146, 222, 291, 97, 108, 128], ["Urban", 208, 673, 188, 3, 80, 39], ["Water / wetland", 5, 32, 37, 110, 82, 14]];
  const heat = (v) => { if (!v) return C.panel; const t = Math.min(Math.log10(v + 1) / Math.log10(2002), 1); const stops = [[28, 31, 38], [110, 40, 170], [226, 68, 92], [255, 122, 26], [255, 197, 61]]; const p = t * (stops.length - 1); const i = Math.min(Math.floor(p), stops.length - 2); const f = p - i; const c = stops[i].map((a, k) => Math.round(a + (stops[i + 1][k] - a) * f)); return c.map((x) => x.toString(16).padStart(2, "0")).join("").toUpperCase(); };
  const hdr = [{ text: "Land cover  /  height (km)", options: { color: C.muted, fontFace: F.mono, fontSize: 11, fill: { color: C.bg } } }].concat(bands.map((b) => ({ text: b, options: { color: C.muted, fontFace: F.mono, fontSize: 12, align: "center", fill: { color: C.bg } } })));
  const body = rows.map((r) => [{ text: r[0], options: { color: C.text, fontFace: F.body, fontSize: 14, fill: { color: C.bg } } }].concat(r.slice(1).map((v) => ({ text: v ? v.toLocaleString("en-US") : "–", options: { color: v > 120 ? C.bg : C.text, bold: v > 120, fontFace: F.mono, fontSize: 13, align: "center", fill: { color: heat(v) } } }))));
  s.addTable([hdr, ...body], { x: MX, y: 1.95, w: 8.1, colW: [2.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], rowH: 0.5, border: { type: "solid", color: C.bg, pt: 2 }, valign: "middle", objectName: nm(1) });
  card(s, 9.0, 1.95, 3.73, 4.55, { g: 2 });
  label(s, "What trained what", 9.25, 2.15, 3.3, { g: 2 });
  const tw = [["Fine base", "LoFTR + 250 steps on Thermal-UAV"], ["Fine, < 1 km", "27,257 HyTES + 20 % Thermal-UAV"], ["Fine, 1–3 km", "10,481 HyTES + 40 % Thermal-UAV"], ["Coarse tokens", "HyTES 50 %, Thermal-UAV 50 %"], ["BoQ / MegaLoc", "BoQ: HyTES 70 %, Thermal-UAV 30 %"]];
  tw.forEach(([a, b], i) => {
    txt(s, a, 9.25, 2.55 + i * 0.76, 3.3, 0.3, { font: F.head, size: 14, bold: true, color: C.gold, g: 2 });
    txt(s, b, 9.25, 2.85 + i * 0.76, 3.35, 0.4, { size: 13, color: C.muted, g: 2 });
  });
  txt(s, "Curated HyTES set, frames per cell (end-term report, section 2)", MX, 6.55, 9, 0.3, { size: 11, color: C.dim, g: 3 });
}

// 10 test sets
{
  const s = newSlide({ kicker: "01 · Data", title: "5,364 test frames in 26 cases", notes:
    "(1:00) The test side. dev1 and dev2 are the organiser sets; we never trained on them. Thermal-UAV test is real DJI thermal. HyTES 15 sites are held out from training; the 5 DEM sites stress hilly terrain. P4 is our own render of 2021 NAIP views over a 2017 map. FerraraIT and VintageDairy were added last, with stores built fresh by the submitted preprocessing." });
  const sets = [["dev1", 500, "Organiser flights over Cartosat-3", C.hot], ["dev2", 500, "Organiser flights, up to ~2 km", C.hot], ["Thermal-UAV test", 2350, "Real DJI thermal, Changsha, 8 flights", C.gold], ["HyTES, 15 sites", 1018, "NASA airborne thermal, held out, 3 continents", C.violet], ["HyTES DEM sites", 500, "5 hilly sites, terrain stress test", C.violet], ["P4", 300, "2021 NAIP views over a 2017 map", C.ice], ["VintageDairy", 136, "Fresh store, no DEM", C.ice], ["FerraraIT", 60, "Fresh store", C.ice]];
  const max = 2350;
  sets.forEach(([n, f, d, col], i) => {
    const y = 1.95 + i * 0.6;
    txt(s, n, MX, y + 0.05, 2.6, 0.4, { font: F.head, size: 16, bold: true, g: 1 + Math.floor(i / 2) });
    const bw = 0.12 + 4.6 * (f / max);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 3.3, y: y + 0.08, w: bw, h: 0.34, rectRadius: 0.06, fill: { color: col, transparency: 10 }, line: { color: col, width: 0 }, objectName: nm(1 + Math.floor(i / 2), "w") });
    txt(s, f.toLocaleString("en-US"), 3.3 + bw + 0.12, y + 0.05, 1.0, 0.4, { font: F.mono, size: 14, bold: true, color: C.text, g: 1 + Math.floor(i / 2) });
    txt(s, d, 9.0, y + 0.07, 3.8, 0.4, { size: 14, color: C.muted, g: 1 + Math.floor(i / 2) });
  });
  txt(s, "Bars to scale. dev1 and dev2 were never used for training. Thermal-UAV training images come from the same city as its test flights.", MX, 6.75, 12, 0.25, { size: 11, color: C.dim, g: 5 });
}

// ================================================================== 02 PIPELINE
divider(1, "Pipeline", "Heavy work on the map happens once, offline; each frame then runs through four stages", "(0:15) The pipeline.");

// 12 architecture
{
  const s = newSlide({ kicker: "02 · Pipeline", title: "The whole engine on one page", trigger: "click", notes:
    "(1:30, click to build) Offline, once per map: the Cartosat-3 map becomes a read-only map bank. Per frame: photo preparation, then coarse search with five rankers fused into 30 ordered places, then fine matching with MINIMA-LoFTR and RANSAC, then a decision ladder that either answers or abstains. Coarse search takes about 10 seconds on the board; everything has to finish by 28.5 seconds, leaving margin to the 30 second limit." });
  // offline lane
  card(s, MX, 1.95, 12.13, 1.15, { g: 1, fill: C.panel, transparency: 30 });
  label(s, "Offline, once per map", MX + 0.25, 2.05, 4, { g: 1, color: C.ice });
  const off = ["Cartosat-3 PAN 0.28 m", "Token store", "BoQ + MegaLoc bank", "CFOG copies", "Fine copy 0.5 m", "GLO-30 DEM"];
  off.forEach((t, i) => {
    const x = MX + 0.25 + i * 1.98;
    card(s, x, 2.38, 1.8, 0.55, { g: 1, fill: C.panel2, line: i === 0 ? C.ice : C.line });
    txt(s, t, x, 2.38, 1.8, 0.55, { size: 12, align: "center", valign: "middle", color: i === 0 ? C.ice : C.text, g: 1 });
  });
  // online lane
  label(s, "Per frame", MX + 0.25, 3.35, 4, { g: 2, color: C.hot });
  const on = [["Thermal frame", "+ metadata row", C.hot], ["Photo prep", "undistort, stretch, north-up", C.text], ["Coarse search", "5 rankers → 30 places", C.text], ["Fine matching", "MINIMA-LoFTR + RANSAC", C.text], ["Decide", "5-rung ladder", C.text]];
  on.forEach(([h, b, col], i) => {
    const x = MX + i * 2.18, y = 3.7, w = 1.95;
    card(s, x, y, w, 1.25, { g: 2 + i, line: i === 0 ? C.hot : C.line });
    txt(s, h, x + 0.15, y + 0.2, w - 0.3, 0.4, { font: F.head, size: 16, bold: true, color: col, g: 2 + i });
    txt(s, b, x + 0.15, y + 0.62, w - 0.3, 0.55, { size: 12, color: C.muted, g: 2 + i });
    if (i < 4) arrow(s, x + w + 0.02, y + 0.62, x + 2.16, y + 0.62, { color: C.hot, g: 3 + i });
  });
  // answer / abstain
  card(s, 11.55, 3.7, 1.18, 0.55, { g: 7, line: C.mint, fill: C.panel2 });
  txt(s, "Answer", 11.55, 3.7, 1.18, 0.55, { size: 13, bold: true, color: C.mint, align: "center", valign: "middle", g: 7 });
  card(s, 11.55, 4.4, 1.18, 0.55, { g: 7, line: C.dim, fill: C.panel2 });
  txt(s, "No match", 11.55, 4.4, 1.18, 0.55, { size: 13, bold: true, color: C.muted, align: "center", valign: "middle", g: 7 });
  arrow(s, 11.3, 4.32, 11.53, 3.98, { color: C.mint, g: 7 });
  arrow(s, 11.3, 4.32, 11.53, 4.67, { color: C.dim, g: 7 });
  // map bank feeds
  [2, 3].forEach((i) => arrow(s, MX + i * 2.18 + 0.97, 3.12, MX + i * 2.18 + 0.97, 3.68, { color: C.ice, dash: "dash", g: 2 + i }));
  // time bar
  label(s, "Time per frame on the Orin NX (board medians)", MX, 5.35, 8, { g: 8 });
  const tx = MX, tw = 12.13, tt = 30;
  const seg = (a, b, col, t, g) => {
    s.addShape(pres.shapes.RECTANGLE, { x: tx + tw * a / tt, y: 5.75, w: tw * (b - a) / tt, h: 0.42, fill: { color: col, transparency: 5 }, line: { color: C.bg, width: 1 }, objectName: nm(g, "w") });
    txt(s, t, tx + tw * a / tt + 0.08, 5.75, tw * (b - a) / tt - 0.1, 0.42, { size: 12, bold: true, color: C.bg, valign: "middle", g });
  };
  seg(0, 10.1, C.hot, "Coarse ≈ 10.1 s", 8);
  seg(10.1, 14.5, C.gold, "Fine 4.4 s", 8);
  seg(14.5, 28.5, C.panel2, "", 8);
  txt(s, "left for ranks 10–30 and rescue, when needed", tx + tw * 14.6 / tt, 5.75, 5, 0.42, { size: 12, color: C.muted, valign: "middle", g: 8 });
  s.addShape(pres.shapes.LINE, { x: tx + tw * 28.5 / tt, y: 5.62, w: 0, h: 0.7, line: { color: C.ember, width: 2 }, objectName: nm(8) });
  txt(s, "28.5 s budget", tx + tw * 28.5 / tt - 1.6, 6.32, 1.55, 0.3, { font: F.mono, size: 11, color: C.ember, align: "right", g: 8 });
  txt(s, "30 s", tx + tw - 0.6, 6.32, 0.6, 0.3, { font: F.mono, size: 11, color: C.muted, align: "right", g: 8 });
}

// 13 map bank
{
  const s = newSlide({ kicker: "02 · Offline map bank", title: "One Cartosat-3 map becomes five read-only products", notes:
    "(1:15) The map arrives 24 to 36 hours before submission, so all heavy work on it happens once, offline. Five products: a DINOv2 token store at 18 zoom levels, a BoQ and MegaLoc descriptor bank, CFOG edge copies from 2 to 64 m per pixel, a fine copy at 0.5 m, and the GLO-30 elevation cut to the map plus 20 km. A stopped build resumes, and at run time everything is read-only. For the 20 by 21 km dev2 map the bank is 3.15 GB and took 7.7 minutes to build." });
  const prods = [
    ["Token store", "DINOv2-B block-9 values, PCA 768 → 128, int8. 18 zoom levels from 0.5 m, each 1.25× coarser.", "Token search", C.hot],
    ["Descriptors", "BoQ and MegaLoc vectors for windows of 256–4,096 m, stepped a quarter side.", "BoQ + MegaLoc", C.hot],
    ["CFOG copies", "Map box-averaged to 2–64 m per pixel; each height band reads one scale and the next coarser.", "CFOG, structural", C.hot],
    ["Fine copy", "0.5 m, stretched so the 1st–99.5th percentile spans 1–255, 0 for no-data.", "Fine matching", C.gold],
    ["Elevation", "Copernicus GLO-30 cut to the map plus 20 km. Without tiles the run goes on without it.", "Height above ground", C.violet],
  ];
  prods.forEach(([h, b, u, col], i) => {
    const x = MX + i * 2.45, y = 1.95, w = 2.28;
    card(s, x, y, w, 3.6, { g: 1 + i });
    txt(s, String(i + 1).padStart(2, "0"), x + 0.25, y + 0.22, 1, 0.5, { font: F.mono, size: 14, bold: true, color: col, g: 1 + i });
    txt(s, h, x + 0.25, y + 0.65, w - 0.3, 0.45, { font: F.head, size: 17, bold: true, g: 1 + i });
    txt(s, b, x + 0.25, y + 1.15, w - 0.45, 1.85, { size: 13, color: C.muted, g: 1 + i });
    txt(s, "→ " + u, x + 0.25, y + 3.08, w - 0.4, 0.35, { font: F.mono, size: 11, color: col, g: 1 + i });
  });
  [["3.15 GB", "dev2 map bank on disk (20.3 × 21.2 km map)"], ["7.7 min", "to build the dev2 map bank"], ["24–36 h", "from map release to the deadline"]].forEach(([b, l], i) => {
    stat(s, b, l, MX + i * 4.1, 5.8, 3.9, { size: 30, bh: 0.55, color: i === 2 ? C.gold : C.text, g: 6, ssize: 13 });
  });
}

// 14 photo prep (running example)
{
  const s = newSlide({ kicker: "02 · Photo preparation  ·  running example", title: "dev2 frame 7332d21a, flown at 106.5 m with the camera tilted 5.2°", notes:
    "(1:00) Our running example, a real dev2 frame. The 16-bit frame is undistorted with its five coefficients and stretched between the 1st and 99th percentile. For coarse search it is warped to a straight-down, north-up view at the map's scale, using yaw corrected by the WMM2025 magnetic declination and the height above ground. Fine matching keeps the undistorted frame with its attitude." });
  frame(s, MX, 2.0, 4.6, 3.68, { g: 1 });
  img(s, "d2_raw.png", MX, 2.0, 4.6, 3.68, { g: 1 });
  txt(s, "As captured: 320 × 256, 16-bit, false colour", MX, 5.78, 4.6, 0.3, { size: 12, color: C.dim, g: 1 });
  arrow(s, 5.35, 3.85, 6.1, 3.85, { color: C.hot, w: 2.25, g: 2 });
  frame(s, 6.3, 2.0, 3.6, 3.6, { g: 3 });
  img(s, "d2_warp.png", 6.3, 2.0, 3.6, 3.6, { g: 3 });
  txt(s, "Straight down, north up, at the map's scale", 6.3, 5.78, 3.6, 0.3, { size: 12, color: C.dim, g: 3 });
  const st = [["Undistort", "five supplied lens coefficients"], ["Stretch", "1st–99th percentile → 8 bits"], ["Orient", "IMU yaw + WMM2025 declination"], ["Scale", "height above ground from GLO-30"]];
  st.forEach(([h, b], i) => {
    const y = 2.0 + i * 0.95;
    txt(s, h, 10.25, y, 2.5, 0.35, { font: F.head, size: 17, bold: true, color: C.hot, g: 2 });
    txt(s, b, 10.25, y + 0.36, 2.5, 0.5, { size: 13, color: C.muted, g: 2 });
  });
  txt(s, "σ = 8.15 m here", 10.25, 5.85, 2.5, 0.35, { font: F.mono, size: 13, bold: true, color: C.gold, g: 4 });
}

// 15 DEM
{
  const s = newSlide({ kicker: "02 · Terrain", title: "GLO-30 cuts the height error from 12.6 % to 4.0 %", notes:
    "(1:15) The metadata height is above take-off. Over hills the ground under the frame is higher or lower, and the frame is scaled wrongly. We add the take-off elevation and subtract the ground elevation from Copernicus GLO-30. On 100 Grand Blanco frames the median height error falls from 12.6 to 4.0 percent and the p95 from 36.5 to 4.8. Switching the DEM off on main costs 0.084 on the 15 HyTES sites, confidence interval 0.055 to 0.118." });
  frame(s, MX, 2.0, 5.2, 3.58, { g: 1 });
  img(s, "dem_map.png", MX, 2.0, 5.2, 3.58, { g: 1 });
  txt(s, "GLO-30 under 100 Grand Blanco frames (dots); 1,700–2,100 m", MX, 5.7, 5.2, 0.3, { size: 12, color: C.dim, g: 1 });
  txt(s, "h = alt + DEM(take-off) − DEM(P)   (relief ≥ 20 m only)", MX, 6.15, 5.6, 0.45, { font: F.mono, size: 17, bold: true, color: C.gold, g: 2 });
  s.addChart(pres.charts.BAR, [{ name: "Median", labels: ["Metadata height only", "With GLO-30"], values: [12.6, 4.0] }, { name: "p95", labels: ["Metadata height only", "With GLO-30"], values: [36.5, 4.8] }], {
    x: 6.2, y: 1.95, w: 6.5, h: 3.3, barDir: "col", chartColors: [C.hot, C.violet], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"%\"",
    valAxisHidden: true, valGridLine: { style: "none" }, showLegend: true, legendPos: "t", barGapWidthPct: 60, ...chartBase, valGridLine: { style: "none" }, objectName: nm(3),
  });
  txt(s, "Height-above-ground error, % (100 frames)", 6.2, 5.25, 6.5, 0.3, { size: 12, color: C.dim, g: 3 });
  card(s, 6.2, 5.65, 6.53, 1.05, { g: 4 });
  txt(s, "+0.084", 6.45, 5.75, 2.2, 0.85, { font: F.head, size: 36, bold: true, color: C.hot, valign: "middle", g: 4 });
  txt(s, "score lost on 15 HyTES sites (1,011 frames) when the DEM is switched off; 95 % CI +0.055 to +0.118", 8.6, 5.75, 4.0, 0.85, { size: 13, color: C.muted, valign: "middle", g: 4 });
}

// ================================================================== 03 COARSE
divider(2, "Coarse search", "Five rankers turn a 79 km² disc into 30 ordered places in about 10 seconds", "(0:15) Coarse search.");

// 17 rankers overview
{
  const s = newSlide({ kicker: "03 · Coarse search", title: "Five rankers search the disc on their own, then vote", notes:
    "(1:00) The north-up frame goes to three families of rankers. Token search with DINOv2, 4.1 seconds. CFOG and structural edges, three lists, 3.9 seconds. BoQ and MegaLoc global descriptors, 1.3 seconds. Each searches the whole disc independently. A weighted reciprocal-rank vote merges their lists into 30 places at least 128 m apart." });
  s.addShape(pres.shapes.OVAL, { x: MX, y: 2.5, w: 2.6, h: 2.6, fill: { color: C.hot, transparency: 88 }, line: { color: C.hot, width: 1.25, dashType: "dash" }, objectName: nm(1, "z") });
  txt(s, "79 km²", MX, 3.3, 2.6, 0.6, { font: F.head, size: 28, bold: true, color: C.hot, align: "center", g: 1 });
  txt(s, "north-up frame", MX, 3.85, 2.6, 0.4, { size: 13, color: C.muted, align: "center", g: 1 });
  const fam = [["Token search", "DINOv2 to block 9, FFT correlation", "4.1 s", "1 list, weight 2"], ["CFOG + structural", "oriented edges, 2 scales", "3.9 s", "3 lists, weight 1 each"], ["BoQ + MegaLoc", "global descriptors", "1.3 s", "1 list, weight 2"]];
  fam.forEach(([h, b, t, w], i) => {
    const y = 1.95 + i * 1.6, x = 4.0;
    arrow(s, 3.25, 3.8, x - 0.05, y + 0.7, { color: C.dim, g: 2 + i });
    card(s, x, y, 4.9, 1.4, { g: 2 + i });
    txt(s, h, x + 0.3, y + 0.18, 3.2, 0.4, { font: F.head, size: 19, bold: true, g: 2 + i });
    txt(s, b, x + 0.3, y + 0.6, 3.3, 0.35, { size: 13, color: C.muted, g: 2 + i });
    txt(s, w, x + 0.3, y + 0.93, 3.3, 0.35, { font: F.mono, size: 11, color: C.gold, g: 2 + i });
    txt(s, t, x + 3.6, y + 0.3, 1.1, 0.7, { font: F.head, size: 24, bold: true, color: C.hot, align: "right", g: 2 + i });
    arrow(s, x + 4.95, y + 0.7, 9.65, 3.8, { color: C.dim, g: 5 });
  });
  card(s, 9.7, 2.6, 3.03, 2.4, { g: 5, line: C.hot });
  txt(s, "30", 9.7, 2.7, 3.03, 1.1, { font: F.head, size: 66, bold: true, color: C.hot, align: "center", g: 5, kind: "z" });
  txt(s, "ordered places, ≥ 128 m apart", 9.85, 3.85, 2.75, 0.4, { size: 14, align: "center", g: 5 });
  txt(s, "V(p) = Σ w / (60 + r)", 9.85, 4.3, 2.75, 0.4, { font: F.mono, size: 13, color: C.gold, align: "center", g: 5 });
  txt(s, "Times are board medians per frame.", MX, 6.7, 8, 0.25, { size: 11, color: C.dim, g: 6 });
}

// 18 token search
{
  const s = newSlide({ kicker: "03 · Token search", title: "DINOv2 run only to block 9 matches thermal against PAN", notes:
    "(1:15) Following AnyLoc, mid-depth value features match across image types better than the last layers. We run DINOv2 ViT-B/14 through block 8 and read only the value vectors of block 9; blocks 10 to 12 never run. PCA cuts 768 to 128 numbers, the map is stored as int8, and the search is one dense FFT correlation, 7 m per step at 0.5 m per pixel. A rank-4 LoRA on the photo side adapts DINOv2 to thermal; it is folded into the weights at load, so it costs no run time." });
  label(s, "DINOv2 ViT-B/14 blocks", MX, 1.95, 6, { g: 1 });
  for (let b = 1; b <= 12; b++) {
    const x = MX + (b - 1) * 0.62, col = b <= 8 ? C.hot : b === 9 ? C.gold : C.panel2;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.35, w: 0.52, h: 0.9, rectRadius: 0.06, fill: { color: col, transparency: b <= 9 ? 5 : 0 }, line: { color: b > 9 ? C.line : col, width: 0.75 }, objectName: nm(1, "w") });
    txt(s, String(b), x, 2.35, 0.52, 0.9, { font: F.mono, size: 14, bold: true, color: b > 9 ? C.dim : C.bg, align: "center", valign: "middle", g: 1 });
  }
  txt(s, "run in full", MX, 3.35, 4.9, 0.3, { font: F.mono, size: 11, color: C.hot, align: "center", g: 2 });
  txt(s, "V only", MX + 8 * 0.62 - 0.1, 3.35, 0.75, 0.3, { font: F.mono, size: 11, color: C.gold, align: "center", g: 2 });
  txt(s, "never run", MX + 9 * 0.62, 3.35, 1.8, 0.3, { font: F.mono, size: 11, color: C.dim, align: "center", g: 2 });
  const flow = [["33 × 33 × 768", "value tokens"], ["PCA → 128", "fitted on this map"], ["int8 store", "18 zoom levels"], ["FFT search", "7 m step at 0.5 m/px"]];
  flow.forEach(([h, b], i) => {
    const x = MX + i * 1.9, y = 4.0;
    card(s, x, y, 1.7, 1.1, { g: 3 + i, fill: C.panel2 });
    txt(s, h, x + 0.1, y + 0.18, 1.5, 0.4, { font: F.mono, size: 13, bold: true, color: C.text, align: "center", g: 3 + i });
    txt(s, b, x + 0.1, y + 0.6, 1.5, 0.4, { size: 12, color: C.muted, align: "center", g: 3 + i });
    if (i < 3) arrow(s, x + 1.72, y + 0.55, x + 1.88, y + 0.55, { color: C.hot, g: 4 + i });
  });
  txt(s, "S(u) = (1/|Ω|) Σ q(c) · m(c + u)", MX, 5.5, 7.4, 0.45, { font: F.mono, size: 18, bold: true, color: C.gold, g: 7 });
  txt(s, "Highest peak per 128 m kept; the best 200 rescored on their best-matching half of tokens, so a new building or a changed field cannot sink the right place.", MX, 6.0, 7.4, 0.8, { size: 13, color: C.muted, g: 7 });
  card(s, 8.55, 1.95, 4.18, 4.85, { g: 8, line: C.hot });
  label(s, "Photo-only adapter", 8.8, 2.15, 3.8, { g: 8, color: C.hot });
  stat(s, "356 k", "parameters, 1.4 MB: rank-4 LoRA on blocks 1–9 qkv and the MLPs of blocks 1–8", 8.8, 2.5, 3.7, { size: 44, bh: 0.85, sh: 1.0, g: 8 });
  stat(s, "0 ms", "run-time cost: folded into the weights at load; the stored map tokens stay plain DINOv2", 8.8, 4.45, 3.7, { size: 44, bh: 0.85, sh: 1.0, color: C.gold, g: 9 });
}

// 19 18 versions
{
  const s = newSlide({ kicker: "03 · Token search", title: "18 versions of each frame absorb heading, scale and polarity errors", notes:
    "(0:45) The metadata is not exact, and thermal polarity can flip. So each frame is searched in 18 versions: three headings, minus 10, 0 and plus 10 degrees, three scales, 0.93, 1 and 1.07, as seen and inverted. These are real warps of our dev2 running example, 7332d21a. The version whose best peak stands out most wins, measured by z: the best peak against the mean and spread of all peaks." });
  frame(s, 1.6, 2.35, 7.45, 3.7, { g: 1 });
  img(s, "d2_versions18.png", 1.6, 2.35, 7.45, 3.7, { g: 1, kind: "z" });
  txt(s, "AS SEEN", 1.6, 1.98, 3.65, 0.3, { font: F.mono, size: 11, color: C.hot, align: "center", cs: 2, g: 1 });
  txt(s, "INVERTED", 5.4, 1.98, 3.65, 0.3, { font: F.mono, size: 11, color: C.violet, align: "center", cs: 2, g: 1 });
  ["× 0.93", "× 1.00", "× 1.07"].forEach((t, i) => txt(s, t, MX, 2.35 + i * 1.25 + 0.42, 0.9, 0.4, { font: F.mono, size: 13, color: C.muted, g: 1 }));
  txt(s, "−10°      0°     +10°", 1.6, 6.15, 3.65, 0.3, { font: F.mono, size: 11, color: C.dim, align: "center", g: 1 });
  txt(s, "−10°      0°     +10°", 5.4, 6.15, 3.65, 0.3, { font: F.mono, size: 11, color: C.dim, align: "center", g: 1 });
  card(s, 9.45, 2.35, 3.28, 4.28, { g: 2 });
  label(s, "Winner", 9.7, 2.55, 3, { g: 2 });
  txt(s, "z = (s − μ) / σ", 9.7, 2.95, 3, 0.6, { font: F.mono, size: 22, bold: true, color: C.gold, g: 2 });
  txt(s, "s is the best rescored peak; μ and σ are the mean and spread of all ≤ 200 peaks. A high z means one place stands clear of everything else that also looked like a match.", 9.7, 3.7, 2.85, 2.0, { size: 13, color: C.muted, g: 2 });
  txt(s, "z ≥ 6.1 also decides how many places fine matching gets", 9.7, 5.85, 2.85, 0.5, { font: F.mono, size: 11, color: C.hot, g: 3 });
}

// 20 CFOG
{
  const s = newSlide({ kicker: "03 · CFOG and structural", title: "Edges survive the switch from heat to reflected light", notes:
    "(1:00) Thermal and the PAN map disagree on brightness but agree on edges: roads, field boundaries, walls. CFOG describes each pixel by edge strength in nine directions, 20 degrees apart, using absolute values, so a dark-to-bright edge looks the same as bright-to-dark and no polarity search is needed. These tiles are computed from a real dev2 frame flown at 407 m and the dev2 map under it: the vehicle tracks show up in both at 60 and 120 degrees. The structural variant also keeps edge strength." });
  const cols = ["src", "0", "60", "120"]; const heads = ["Input", "θ = 0°", "θ = 60°", "θ = 120°"];
  cols.forEach((c, i) => {
    const x = MX + 1.25 + i * 2.05;
    txt(s, heads[i], x, 1.95, 1.85, 0.3, { font: F.mono, size: 12, color: i ? C.gold : C.muted, align: "center", g: 1 });
    img(s, `d2_cfog_th_${c}.png`, x, 2.3, 1.85, 1.85, { g: 1 + i, kind: i ? "z" : "" });
    img(s, `d2_cfog_map_${c}.png`, x, 4.35, 1.85, 1.85, { g: 1 + i, kind: i ? "z" : "" });
  });
  txt(s, "Thermal", MX, 3.0, 1.15, 0.4, { font: F.head, size: 15, bold: true, color: C.hot, g: 1 });
  txt(s, "Map", MX, 5.05, 1.15, 0.4, { font: F.head, size: 15, bold: true, color: C.ice, g: 1 });
  card(s, 10.15, 2.3, 2.58, 3.9, { g: 5 });
  txt(s, "f(θ) = G ∗ |gx cos θ + gy sin θ|", 10.35, 2.45, 2.25, 0.9, { font: F.mono, size: 12, bold: true, color: C.gold, g: 5 });
  txt(s, "9 directions, 20° apart. Absolute value: no polarity search. Map scales 2–64 m per pixel; fine level is the first at or above the frame's GSD, coarse is twice that.", 10.35, 3.4, 2.25, 2.7, { size: 13, color: C.muted, g: 5 });
  txt(s, "Computed for this slide from dev2 frame 77004475 (407 m) and the dev2 map under it, at the frame's 2 m GSD (3 of 9 channels).", MX, 6.45, 9.5, 0.3, { size: 11, color: C.dim, g: 6 });
}

// 21 BoQ MegaLoc
{
  const s = newSlide({ kicker: "03 · BoQ and MegaLoc", title: "One shared trunk, two global descriptors, one list", notes:
    "(0:45) BoQ and MegaLoc squeeze a whole view into one vector. They share a DINOv2 trunk for blocks 1 to 7, run once. BoQ has its own blocks 8 to 12 and 64 learned queries; MegaLoc uses SALAD with 64 clusters. The map bank keeps the authors' weights; we tuned only the photo side, with rank-8 LoRA on BoQ from block 9 and on all of MegaLoc, so the bank never needs a rebuild. Each frame searches the window size nearest its footprint, from 256 m to 4 km." });
  card(s, MX, 3.0, 2.7, 1.5, { g: 1, fill: C.panel2 });
  txt(s, "DINOv2 blocks 1–7", MX + 0.2, 3.25, 2.3, 0.4, { font: F.head, size: 17, bold: true, g: 1 });
  txt(s, "shared, run once", MX + 0.2, 3.7, 2.3, 0.4, { size: 13, color: C.muted, g: 1 });
  const br = [["BoQ", "blocks 8–12, 64 learned queries", "12,288-D", "rank-8 LoRA (α 16) from block 9", "35,798 pairs · 2,000 × 64"], ["MegaLoc", "blocks 8–12, SALAD, 64 clusters", "8,448-D", "rank-8 LoRA on all layers, heads included", "8,676 pairs · 350 × 64"]];
  br.forEach(([h, a, d, t, p], i) => {
    const y = 1.95 + i * 2.5, x = 4.2;
    arrow(s, 3.35, 3.75, x - 0.05, y + 1.0, { color: C.hot, g: 2 + i });
    card(s, x, y, 5.0, 2.1, { g: 2 + i });
    txt(s, h, x + 0.3, y + 0.2, 2.5, 0.5, { font: F.head, size: 22, bold: true, color: C.hot, g: 2 + i });
    txt(s, d, x + 2.9, y + 0.25, 1.85, 0.45, { font: F.mono, size: 15, bold: true, color: C.gold, align: "right", g: 2 + i });
    txt(s, a, x + 0.3, y + 0.78, 4.4, 0.35, { size: 14, g: 2 + i });
    txt(s, t, x + 0.3, y + 1.15, 4.4, 0.35, { size: 13, color: C.muted, g: 2 + i });
    txt(s, p, x + 0.3, y + 1.52, 4.4, 0.35, { font: F.mono, size: 11, color: C.dim, g: 2 + i });
    arrow(s, x + 5.05, y + 1.0, 9.85, 3.75, { color: C.dim, g: 4 });
  });
  card(s, 9.9, 2.85, 2.83, 1.8, { g: 4, line: C.hot });
  txt(s, "z-score each over the 5 km disc, then add", 10.1, 3.05, 2.45, 1.4, { size: 15, valign: "middle", g: 4 });
  txt(s, "Windows 256–4,096 m, overlapping by three quarters, stored as int8. Photo side trained with symmetric InfoNCE.", MX, 6.5, 12, 0.3, { size: 11, color: C.dim, g: 5 });
}

// 22 fusion, with the real token peaks of dev2 7332d21a (serve log, main benchmark)
{
  const s = newSlide({ kicker: "03 · Fusion  ·  running example", title: "Token search ranks 7332d21a's true place first, 7 m off", notes:
    "(1:30) Fusion first: the five lists are merged by weighted reciprocal rank. Entries within rho, max of 128 m and 8 sigma, count as the same place, so two rankers agree when neither answer would cost minus 20 if the other were right. Then the slots: the top 5 fused places, four looks 160 m around rank 1, then ranks 10 to 30. The video is the real log for our dev2 frame: these are the 20 token-search peaks on the dev2 map. Rank 1 is 7 m from the truth and stands out with z = 11.1. Above 6.1, only rank 1 and its four looks go to fine matching, which is why this frame finished in 2.3 seconds." });
  frame(s, MX, 1.95, 7.2, 4.5, { g: 1 });
  video(s, "d2_peaks.mp4", "d2_peaks_poster.png", MX, 1.95, 7.2, 4.5);
  txt(s, "dev2 map: the 20 logged token peaks (blue, by rank), rank 1 (orange), the truth (white ring), rank 1's four looks (yellow). Black: beyond the map edge.", MX, 6.55, 7.2, 0.4, { size: 11, color: C.dim, g: 1 });
  const X = 8.15;
  label(s, "Fusion", X, 1.95, 4.5, { g: 2 });
  txt(s, "V(p) = Σ w / (60 + r)", X, 2.3, 4.6, 0.4, { font: F.mono, size: 16, bold: true, color: C.gold, g: 2 });
  txt(s, "same place within ρ = max(128 m, 8σ)", X, 2.72, 4.6, 0.35, { font: F.mono, size: 13, color: C.text, g: 2 });
  txt(s, "w: tokens 2 · BoQ + MegaLoc 2 · CFOG fine 1 · CFOG coarse 1 · structural 1", X, 3.1, 4.6, 0.6, { size: 13, color: C.muted, g: 2 });
  label(s, "Slots to fine matching", X, 3.85, 4.5, { g: 3 });
  const slot = (i) => (i < 5 ? C.hot : i < 9 ? C.gold : C.panel2);
  for (let i = 0; i < 30; i++) {
    const x = X + (i % 10) * 0.45, y = 4.22 + Math.floor(i / 10) * 0.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 0.38, h: 0.38, rectRadius: 0.05, fill: { color: slot(i) }, line: { color: i < 9 ? slot(i) : C.line, width: 0.75 }, objectName: nm(3 + (i < 5 ? 0 : i < 9 ? 1 : 2), "z") });
  }
  [["1–5", "top fused places", C.hot], ["6–9", "4 looks, 160 m around rank 1", C.gold], ["10–30", "if time is left", C.muted]].forEach(([a, b, col], i) => {
    txt(s, a, X, 5.62 + i * 0.3, 0.8, 0.3, { font: F.mono, size: 12, bold: true, color: col, g: 6 });
    txt(s, b, X + 0.8, 5.62 + i * 0.3, 3.8, 0.3, { size: 13, g: 6 });
  });
  txt(s, "Here z = 11.1 ≥ 6.1: rank 1 and its looks only", X, 6.55, 4.6, 0.35, { size: 13, bold: true, color: C.gold, g: 7 });
}

// 23 retrieval chart
{
  const s = newSlide({ kicker: "03 · Coarse results", title: "The truth is among the 30 places on 98 to 100 % of frames", notes:
    "(1:00) Measured from the same benchmark runs. A rank is a hit within half the frame's footprint of the truth. Rank 1 alone is right on 86 to 99 percent of frames; among the 30 candidates the truth is present on 98.2 percent of dev2 and 98.6 to 100 percent elsewhere. The weakest case is Suffolk farmland at 0.617 for rank 1, 0.817 within the 30. So when we lose a frame, it is usually in fine matching or by choice, not because coarse missed it." });
  const lab = ["dev1", "dev2", "P4", "Thermal-UAV", "HyTES 15 sites"];
  s.addChart(pres.charts.BAR, [
    { name: "R@1", labels: lab, values: [0.956, 0.864, 0.987, 0.955, 0.948] },
    { name: "R@5", labels: lab, values: [0.960, 0.896, 0.993, 0.969, 0.970] },
    { name: "Among the 30", labels: lab, values: [0.986, 0.982, 1.0, 0.991, 0.989] },
  ], { x: MX, y: 1.9, w: 8.9, h: 4.8, barDir: "col", chartColors: [C.violet, C.hot, C.gold], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10,
    valAxisMinVal: 0.8, valAxisMaxVal: 1.02, valAxisMajorUnit: 0.05, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "t", barGapWidthPct: 55, ...chartBase, objectName: nm(1) });
  card(s, 9.85, 1.95, 2.88, 2.2, { g: 2 });
  stat(s, "0.617", "Suffolk farmland, rank 1; 0.817 among the 30. The weakest case of 26.", 10.05, 2.05, 2.55, { size: 34, bh: 0.65, sh: 1.2, color: C.ember, g: 2 });
  card(s, 9.85, 4.35, 2.88, 2.3, { g: 3 });
  stat(s, "7 m", "median rank-1 error on dev1 (half footprint 98 m); 23 m on dev2", 10.05, 4.45, 2.55, { size: 34, bh: 0.65, sh: 1.2, color: C.gold, g: 3 });
  txt(s, "Hit = within half the frame's shorter footprint side. Axis starts at 0.80.", MX, 6.75, 9, 0.25, { size: 11, color: C.dim, g: 4 });
}

// ================================================================== 04 FINE
divider(3, "Fine matching", "Thirty places become one position, or the engine stays silent", "(0:15) Fine matching.");

// 25 matcher
{
  const s = newSlide({ kicker: "04 · Fine matching", title: "MINIMA-LoFTR without its fine stage, every mutual match to RANSAC", notes:
    "(1:00) Each candidate is cropped from the map, at least 600 m, scaled with the frame's resolution, and cut into overlapping 640 by 480 windows. MINIMA-LoFTR runs its coarse transformer; we removed the sub-pixel fine stage and the confidence cutoff, and pass every mutual match straight to RANSAC with an 8 pixel threshold, one homography per window. On the board a window costs 298 ms of GPU matching and 82 ms of RANSAC." });
  const steps = [["Map crop", "≥ 600 m around the candidate, read at the frame's GSD ÷ 1.5, up to 1,200 px", C.ice], ["Windows", "overlapping 640 × 480", C.text], ["LoFTR coarse", "coarse transformer, fine-tuned weights", C.hot], ["All matches", "mutual only, no confidence cutoff, no sub-pixel stage", C.hot], ["RANSAC 8 px", "one homography per window", C.gold]];
  steps.forEach(([h, b, col], i) => {
    const x = MX + i * 2.45, y = 2.2, w = 2.2;
    card(s, x, y, w, 2.0, { g: 1 + i, line: col === C.text ? C.line : col });
    txt(s, String(i + 1).padStart(2, "0"), x + 0.2, y + 0.2, 1, 0.35, { font: F.mono, size: 12, bold: true, color: col, g: 1 + i });
    txt(s, h, x + 0.2, y + 0.55, w - 0.3, 0.4, { font: F.head, size: 16, bold: true, g: 1 + i });
    txt(s, b, x + 0.2, y + 1.0, w - 0.35, 0.95, { size: 13, color: C.muted, g: 1 + i });
    if (i < 4) arrow(s, x + w + 0.02, y + 1.0, x + 2.43, y + 1.0, { color: C.hot, g: 2 + i });
  });
  [["298 ms", "GPU matching per window on the board"], ["82 ms", "RANSAC per window, hidden on a CPU thread"], ["1.14 → 0.98 s", "per candidate after overlapping the two"]].forEach(([b, l], i) => {
    stat(s, b, l, MX + i * 4.1, 4.75, 3.9, { size: 36, bh: 0.7, color: i === 2 ? C.gold : C.text, g: 6 + i, ssize: 14 });
  });
}

// 26 routing
{
  const s = newSlide({ kicker: "04 · Altitude routing", title: "Two fine-tuned checkpoints, split at 1 km", notes:
    "(1:15) Below 1 km: a 0.66 million parameter adapter on top of the frozen s250 coarse output. s250 is LoFTR after 250 steps on Thermal-UAV. Trained on 27,257 HyTES frames with 20 percent Thermal-UAV. At 1 km and above, bb0: s250 with ResNet layers 2 and 3 and the coarse transformer trained, 8.81 million trainable parameters, on 10,481 high HyTES frames with 40 percent Thermal-UAV. On 10 held-out HyTES sites at 1 km and above it raised the score from 0.719 to 0.742." });
  // altitude axis
  s.addShape(pres.shapes.LINE, { x: 1.2, y: 2.0, w: 0, h: 4.6, line: { color: C.dim, width: 1.5 }, objectName: nm(1) });
  [["3,000 m", 2.0], ["1,000 m", 4.05], ["100 m", 6.55]].forEach(([t, y]) => txt(s, t, 0.1, y - 0.15, 1.0, 0.3, { font: F.mono, size: 10, color: C.muted, align: "right", g: 1 }));
  s.addShape(pres.shapes.LINE, { x: 1.2, y: 4.2, w: 11.53, h: 0, line: { color: C.hot, width: 1, dashType: "dash" }, objectName: nm(1, "w") });
  const two = [
    [2.0, "≥ 1 km", "bb0", "s250 + ResNet layers 2–3 + coarse transformer trained", "8.81 M", "trainable parameters", "10,481 HyTES + 40 % Thermal-UAV", C.gold],
    [4.4, "< 1 km", "Adapter on frozen s250", "small head on the frozen s250 coarse output", "0.66 M", "parameters", "27,257 HyTES + 20 % Thermal-UAV", C.hot],
  ];
  two.forEach(([y, band, h, b, n, nl, data, col], i) => {
    card(s, 1.55, y, 7.0, 2.0, { g: 2 + i, line: col });
    txt(s, band, 1.8, y + 0.2, 1.3, 0.35, { font: F.mono, size: 12, bold: true, color: col, g: 2 + i });
    txt(s, h, 1.8, y + 0.52, 4.5, 0.45, { font: F.head, size: 21, bold: true, g: 2 + i });
    txt(s, b, 1.8, y + 1.0, 4.4, 0.4, { size: 13, color: C.muted, g: 2 + i });
    txt(s, data, 1.8, y + 1.45, 4.4, 0.35, { font: F.mono, size: 11, color: C.dim, g: 2 + i });
    txt(s, n, 6.25, y + 0.35, 2.1, 0.75, { font: F.head, size: 38, bold: true, color: col, align: "right", g: 2 + i, kind: "z" });
    txt(s, nl, 6.25, y + 1.1, 2.1, 0.35, { size: 12, color: C.muted, align: "right", g: 2 + i });
  });
  card(s, 8.9, 2.0, 3.83, 4.4, { g: 4 });
  label(s, "Why bb0, ≥ 1 km", 9.15, 2.2, 3.4, { g: 4 });
  txt(s, "0.719 → 0.742", 9.15, 2.6, 3.4, 0.6, { font: F.head, size: 30, bold: true, color: C.gold, g: 4, kind: "z" });
  txt(s, "10 held-out HyTES sites, 718 frames, gross errors 1 → 0", 9.15, 3.25, 3.4, 0.7, { size: 13, color: C.muted, g: 4 });
  txt(s, "0.785 → 0.844", 9.15, 4.05, 3.4, 0.5, { font: F.head, size: 22, bold: true, color: C.text, g: 5 });
  txt(s, "dev2 frames ≥ 1 km (191)", 9.15, 4.55, 3.4, 0.4, { size: 13, color: C.muted, g: 5 });
}

// 27 matcher comparison (16 Nov stage-6 pair test, docs/LOFTR_FINETUNING.md)
{
  const s = newSlide({ kicker: "04 · Choosing the matcher", title: "No other matcher beat fine-tuned MINIMA-LoFTR on our pair test", notes:
    "(1:00) On 16 November we tried replacing or swapping the matcher: DINOv2 features, EfficientLoFTR, ALIKED with LightGlue, RoMa and XoFTR. On our held-out thermal-satellite pair test, s250 with brute-force matching earned 8.14 points per pair; its ResNet features alone 7.26, EfficientLoFTR 6.10, ALIKED 4.54, DINOv2 features 3.5. None beat s250, so both shipped checkpoints are built on it." });
  const lab = ["s250, brute force", "s250 ResNet features alone", "EfficientLoFTR", "ALIKED + LightGlue", "DINOv2 features"];
  s.addChart(pres.charts.BAR, [{ name: "Points per pair", labels: lab, values: [8.14, 7.26, 6.10, 4.54, 3.5] }], {
    x: MX, y: 1.9, w: 8.8, h: 4.8, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [C.hot, "C8682A", C.dim, C.dim, C.dim], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 10, valAxisMajorUnit: 2, showLegend: false, barGapWidthPct: 40, ...chartBase, catAxisLabelFontSize: 14, objectName: nm(1),
  });
  card(s, 9.75, 1.95, 2.98, 4.7, { g: 2 });
  label(s, "Also tried", 9.98, 2.15, 2.6, { g: 2 });
  txt(s, "RoMa and XoFTR, and DINOv2 in place of the ResNet. None beat s250 brute force; the line was closed.", 9.98, 2.55, 2.55, 1.9, { size: 14, color: C.muted, g: 2 });
  txt(s, "s250", 9.98, 4.55, 2.55, 0.6, { font: F.head, size: 30, bold: true, color: C.hot, g: 3 });
  txt(s, "is the base of both shipped checkpoints", 9.98, 5.15, 2.55, 0.9, { size: 13, color: C.muted, g: 3 });
  txt(s, "Mean contest points per held-out thermal–satellite pair, stage-6 test of 16 Nov.", MX, 6.75, 9, 0.25, { size: 11, color: C.dim, g: 4 });
}

// 28 running example match: real inliers from the pnpdiag2 dump, animated
{
  const s = newSlide({ kicker: "04 · Running example", title: "LoFTR ties 7332d21a to the map; the answer lands 6.6 m from the truth", notes:
    "(1:15) Left, the frame as LoFTR sees it: straight down, north up, 0.53 m per pixel. Right, the Cartosat-3 crop at the same ground scale. Every line is a real RANSAC inlier from a run on this frame, 45 of its 534, so you can follow each tree clump from thermal to map. Yellow is the frame outline pushed through the homography, and the orange cross is the frame centre and the ground point it maps to. On main this frame's answer landed 6.6 m from the truth, plus 10, in 2.31 seconds on the A100." });
  frame(s, MX, 1.95, 9.4, 4.41, { g: 1 });
  video(s, "d2_match.mp4", "d2_match.png", MX, 1.95, 9.4, 4.41);
  txt(s, "Lines: 45 of the 534 RANSAC inliers from a run on this frame. Yellow: frame outline through the homography. Orange: frame centre and its ground point.", MX, 6.45, 9.4, 0.5, { size: 11, color: C.dim, g: 1 });
  const facts = [["534", "RANSAC inliers; the bar below 1 km is 218", C.gold], ["6.6 m", "answer on main: +10 (σ = 8.15 m)", C.hot], ["2.31 s", "A100 server, main 9cd7c2d", C.text]];
  facts.forEach(([b, l, col], i) => stat(s, b, l, 10.3, 1.95 + i * 1.5, 2.45, { size: 32, bh: 0.62, sh: 0.75, color: col, g: 2 + i, ssize: 12 }));
}

// 29 geometry gates
{
  const s = newSlide({ kicker: "04 · Geometry gates", title: "A fit must look like a camera before its inliers count", notes:
    "(1:15) Every homography passes four geometric gates: determinant between 0.2 and 5, a convex outline, the frame centre inside the crop, and rotation within 15 degrees of the metadata heading, 30 at 100 inliers or more. Then the inlier bar: 145, and 218 below 1 km, both above the 99th-percentile impostor count of about 60 inliers, about 80 for the high-altitude matcher. Look-alike places can still pass the bar, and the ambiguity veto handles those." });
  const gates = [["det(H) in 0.2 – 5", "no collapse or blow-up"], ["Convex outline", "no folded projection"], ["Centre inside crop", "the answer is on this map"], ["Rotation ≤ 15°", "of the metadata heading (30° at ≥ 100 inliers)"]];
  gates.forEach(([h, b], i) => {
    const y = 1.95 + i * 1.02;
    card(s, MX, y, 5.4, 0.88, { g: 1 + i });
    s.addShape(pres.shapes.OVAL, { x: MX + 0.22, y: y + 0.24, w: 0.4, h: 0.4, fill: { color: C.mint, transparency: 75 }, line: { color: C.mint, width: 1 }, objectName: nm(1 + i) });
    txt(s, "✓", MX + 0.22, y + 0.24, 0.4, 0.4, { size: 14, bold: true, color: C.mint, align: "center", valign: "middle", g: 1 + i });
    txt(s, h, MX + 0.8, y + 0.1, 4.4, 0.38, { font: F.head, size: 17, bold: true, g: 1 + i });
    txt(s, b, MX + 0.8, y + 0.47, 4.4, 0.35, { size: 13, color: C.muted, g: 1 + i });
  });
  [["145", "inlier bar"], ["218", "below 1 km"], ["322", "early exit"]].forEach(([b, l], i) => stat(s, b, l, MX + i * 1.85, 6.05, 1.7, { size: 26, bh: 0.48, sh: 0.3, color: i === 1 ? C.hot : C.text, g: 5, ssize: 12 }));
  card(s, 6.5, 1.95, 6.23, 4.7, { g: 6 });
  label(s, "Inliers at the wrong place", 6.75, 2.15, 5.8, { g: 6 });
  [["≈ 60", "99th-percentile impostor inliers, base matcher", C.text], ["≈ 80", "the same for the high-altitude matcher", C.gold], ["145 / 218", "our bars, above both", C.hot]].forEach(([b, l, col], i) => {
    txt(s, b, 6.75, 2.55 + i * 1.15, 2.4, 0.7, { font: F.head, size: 34, bold: true, color: col, g: 6 + i, kind: "z" });
    txt(s, l, 9.2, 2.65 + i * 1.15, 3.35, 0.6, { size: 14, color: C.muted, valign: "middle", g: 6 + i });
  });
  txt(s, "The ×1.50 factor below 1 km was set on 704 Thermal-UAV impostor frames: the smallest factor with at most 5 new false accepts. Look-alike places can still pass; the ambiguity veto handles them.", 6.75, 5.65, 5.8, 0.9, { size: 12, color: C.dim, g: 9 });
}

// 30 abstention ladder (click build)
{
  const s = newSlide({ kicker: "04 · Decision", title: "Five rungs to an answer, and a veto that can withdraw it", trigger: "click", notes:
    "(1:30, click per rung) Rung 1: the top 9 slots; a fit over the bar answers immediately. Rung 2: two-pass, re-centring the crop on a partial lock of at least 10 inliers. Rung 3: z-rescue, a fit with 20 inliers backed by coarse z of at least 5 within the top 16. Rung 4: ranks 10 to 30 while time remains. Rung 5: late z-rescue, 12 inliers at z of 4.5. Over all of them sits an ambiguity veto: if another candidate more than 8 sigma away has at least half the inliers of the best, the answer is withdrawn and the engine says no match." });
  const rungs = [["Top 9", "slots 1–9; a fit over the bar answers at once", C.hot], ["Two-pass", "re-centre the crop on a partial lock (≥ 10 inliers)", C.hot], ["z-rescue", "20 inliers backed by coarse z ≥ 5, within the top 16", C.gold], ["Ranks 10–30", "while the 28.5 s budget allows", C.gold], ["Late z-rescue", "12 inliers at coarse z ≥ 4.5", C.violet]];
  rungs.forEach(([h, b, col], i) => {
    const x = MX + i * 2.0, y = 4.45 - i * 0.6, w = 1.85;
    card(s, x, y, w, 6.75 - y, { g: 1 + i, line: col });
    txt(s, String(i + 1), x + 0.2, y + 0.15, 0.6, 0.55, { font: F.head, size: 28, bold: true, color: col, g: 1 + i });
    txt(s, h, x + 0.2, y + 0.75, w - 0.3, 0.4, { font: F.head, size: 16, bold: true, g: 1 + i });
    txt(s, b, x + 0.2, y + 1.15, w - 0.3, 1.0, { size: 12, color: C.muted, g: 1 + i });
  });
  card(s, 10.65, 1.95, 2.08, 4.8, { g: 6, line: C.ember, fill: "2A1416" });
  txt(s, "VETO", 10.85, 2.15, 1.7, 0.5, { font: F.mono, size: 16, bold: true, color: C.ember, cs: 3, g: 6 });
  txt(s, "Another candidate more than 8σ away with at least half the inliers withdraws the answer.", 10.85, 2.7, 1.75, 2.2, { size: 13, color: C.text, g: 6 });
  txt(s, "→ no match, 0 points instead of −20", 10.85, 5.2, 1.75, 1.0, { size: 13, bold: true, color: C.ember, g: 6 });
}

// 31 where points go
{
  const s = newSlide({ kicker: "04 · Decision results", title: "Most lost points are safe silences or +6 answers, almost none are −20", notes:
    "(1:00) Every frame's band on the five main sets. dev1: 475 perfect, 9 at plus 6, 16 no-matches, no wrong. Of the 196 points dev1 lost, 160 came from those 16 safe silences. dev2 loses more to plus 6 answers at altitude than to silence. Across these 4,668 frames there are 2 wrong answers, one on Thermal-UAV and one on HyTES Suffolk." });
  const lab = ["dev1", "dev2", "P4", "Thermal-UAV", "HyTES 15"];
  const tot = [500, 500, 300, 2350, 1018];
  const b = { p10: [475, 402, 202, 2204, 565], p6: [9, 81, 75, 60, 332], p3: [0, 5, 11, 9, 49], nm: [16, 12, 12, 76, 71], w: [0, 0, 0, 1, 1] };
  const pct = (arr) => arr.map((v, i) => +(100 * v / tot[i]).toFixed(1));
  s.addChart(pres.charts.BAR, [
    { name: "+10", labels: lab, values: pct(b.p10) }, { name: "+6", labels: lab, values: pct(b.p6) }, { name: "+3", labels: lab, values: pct(b.p3) },
    { name: "No match (0)", labels: lab, values: pct(b.nm) }, { name: "−20", labels: lab, values: pct(b.w) },
  ], { x: MX, y: 1.9, w: 8.6, h: 4.8, barDir: "bar", barGrouping: "percentStacked", catAxisOrientation: "maxMin", chartColors: [C.hot, "FFA25A", C.gold, "3A3F4B", C.ember],
    showValue: false, showLegend: true, legendPos: "t", barGapWidthPct: 45, ...chartBase, valAxisLabelFormatCode: "0%", catAxisLabelFontSize: 14, objectName: nm(1) });
  card(s, 9.55, 1.95, 3.18, 2.3, { g: 2 });
  stat(s, "160 / 196", "dev1 points lost that came from 16 safe no-matches", 9.8, 2.05, 2.8, { size: 32, bh: 0.65, sh: 0.9, color: C.gold, g: 2 });
  card(s, 9.55, 4.4, 3.18, 2.3, { g: 3 });
  stat(s, "2", "wrong answers (−20) across these 4,668 frames", 9.8, 4.5, 2.8, { size: 44, bh: 0.8, sh: 0.9, color: C.ember, g: 3 });
}

// 32 pose chain (dev2 7332d21a: geometry from its metadata, answer from the main benchmark log)
{
  const s = newSlide({ kicker: "04 · From match to position  ·  running example", title: "A 5.2° tilt at 106.5 m moves the camera axis 9.7 m, more than 1σ", notes:
    "(1:30) The homography maps the frame centre to a ground point, but a tilted camera does not look straight down. For our dev2 frame, 106.5 m and 5.2 degrees of tilt, the camera axis meets the ground 9.7 m from the drone, which is more than 1 sigma of 8.15 m: left uncorrected that alone costs the frame its plus 10. So we subtract the ray offset, h times tan tilt along the tilt direction, and blend the IMU tilt with the tilt the homography implies. On main the final answer for this frame landed 6.6 m from the truth, inside 1 sigma, plus 10." });
  // drawn to scale: 1 in = 8 m
  const cx = 3.3, cy = 4.3, k = 1 / 8;
  const ring = (r, col, dash, t) => { s.addShape(pres.shapes.OVAL, { x: cx - r * k, y: cy - r * k, w: 2 * r * k, h: 2 * r * k, fill: { color: col, transparency: 94 }, line: { color: col, width: 1.25, dashType: dash }, objectName: nm(1, "z") }); txt(s, t, cx + r * k * 0.71 + 0.08, cy + r * k * 0.71 - 0.12, 1.9, 0.3, { font: F.mono, size: 10, color: col, g: 1 }); };
  ring(16.3, C.gold, "dash", "2σ = 16.3 m, +6");
  ring(8.15, C.mint, "solid", "1σ = 8.15 m, +10");
  const pt = (e, n, col, t, g, dx = 0.15, dy = -0.15, w = 3.3) => { s.addShape(pres.shapes.OVAL, { x: cx + e * k - 0.1, y: cy - n * k - 0.1, w: 0.2, h: 0.2, fill: { color: col }, line: { color: C.bg, width: 1 }, objectName: nm(g, "z") }); txt(s, t, cx + e * k + dx, cy - n * k + dy, w, 0.32, { size: 12, bold: true, color: col, g }); };
  pt(0, 0, C.text, "truth (drone)", 1, 0.17, -0.05);
  arrow(s, cx, cy, cx - 1.6 * k, cy - 9.6 * k + 0.1, { color: C.ember, dash: "dash", g: 2 });
  pt(-1.6, 9.6, C.ember, "camera axis on the ground: 9.7 m, +6", 2, 0.17, -0.2);
  pt(-1.76, 6.42, C.hot, "answer on main: 6.6 m, +10", 3, 0.17, -0.08, 2.8);
  txt(s, "dev2 7332d21a: 106.5 m, tilt 5.2°, σ = 8.15 m. Axis offset = h · tan(tilt), from the metadata; answer from the main benchmark log. To scale.", MX, 6.45, 6.2, 0.5, { size: 11, color: C.dim, g: 4 });
  // steps
  const st = [["1", "Ground point", "G = H(frame centre): where the camera axis meets the ground", C.ember], ["2", "Ray offset", "subtract h · tan(tilt) along the IMU tilt direction", C.violet], ["3", "Image-tilt blend", "mix IMU tilt with the tilt the homography implies", C.hot]];
  st.forEach(([n, h, b, col], i) => {
    const y = 1.95 + i * 1.2;
    txt(s, n, 7.0, y, 0.5, 0.6, { font: F.head, size: 30, bold: true, color: col, g: 2 + i });
    txt(s, h, 7.55, y + 0.02, 5.1, 0.4, { font: F.head, size: 18, bold: true, g: 2 + i });
    txt(s, b, 7.55, y + 0.42, 5.1, 0.6, { size: 13, color: C.muted, g: 2 + i });
  });
  card(s, 7.0, 5.65, 5.73, 0.95, { g: 5, line: C.gold });
  txt(s, "w = s² / (s² + c · tilt_var),  c = 17.49", 7.2, 5.65, 5.4, 0.55, { font: F.mono, size: 15, bold: true, color: C.gold, valign: "middle", g: 5 });
  txt(s, "c pooled over 24 HyTES groups; s = 1", 7.2, 6.15, 5.4, 0.35, { size: 12, color: C.muted, g: 5 });
}

// 33 pose results
{
  const s = newSlide({ kicker: "04 · Pose layer, measured", title: "The image-tilt blend adds 0.071 on P4 and nothing measurable on HyTES", notes:
    "(1:00) Same harness, one part switched off per arm, paired by frame. The image-tilt blend adds 0.071 on P4, confidence interval 0.037 to 0.104. On the 15 HyTES sites it is plus 0.007, and the interval includes zero. On Thermal-UAV, nadir and stabilised, it moves positions but never across a scoring band. Two HyTES sites lose: Cederberg and St Helena, the two left out of the pooled tilt-weight fit. Without them the gain is 0.046 on 780 frames." });
  const lab = ["DEM, HyTES (1,011)", "Tilt blend, P4 (300)", "Tilt blend, HyTES (1,018)", "Tilt blend, Thermal-UAV (560)"];
  s.addChart(pres.charts.BAR, [{ name: "Gain", labels: lab, values: [0.084, 0.071, 0.007, 0.0] }], {
    x: MX, y: 1.9, w: 7.6, h: 4.3, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [C.violet, C.hot, "8F5634", C.dim], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.000;-0.000;0.000",
    valAxisMinVal: 0, valAxisMaxVal: 0.12, valAxisMajorUnit: 0.03, valAxisLabelFormatCode: "0.00", showLegend: false, barGapWidthPct: 45, ...chartBase, catAxisLabelFontSize: 13, objectName: nm(1) });
  txt(s, "95 % CI: DEM +0.055 to +0.118 · P4 +0.037 to +0.104 · HyTES −0.027 to +0.037", MX, 6.3, 7.6, 0.4, { size: 12, color: C.muted, g: 2 });
  card(s, 8.6, 1.95, 4.13, 2.2, { g: 3 });
  label(s, "HyTES per site", 8.85, 2.15, 3.7, { g: 3 });
  txt(s, "12 of 15 sites gain", 8.85, 2.5, 3.7, 0.5, { font: F.head, size: 22, bold: true, color: C.hot, g: 3 });
  txt(s, "Cederberg −0.094 and St Helena −0.159 lose: the two sites left out of the pooled tilt-weight fit.", 8.85, 3.05, 3.7, 1.0, { size: 13, color: C.muted, g: 3 });
  card(s, 8.6, 4.35, 4.13, 2.3, { g: 4 });
  stat(s, "+0.046", "on the other 13 HyTES sites, 780 frames", 8.85, 4.45, 3.7, { size: 36, bh: 0.7, color: C.gold, g: 4 });
  txt(s, "Thermal-UAV: 274 of 560 positions moved, none across a band.", 8.85, 5.85, 3.7, 0.6, { size: 12, color: C.dim, g: 5 });
}

// ================================================================== 05 BOARD
divider(4, "On the board", "Jetson Orin NX 16 GB at 15 W: 30 seconds per frame, 14 GB of usable memory", "(0:15) The board.");

// 35 time budget
{
  const s = newSlide({ kicker: "05 · Time", title: "14.4 s median per frame, against a 28.5 s budget", notes:
    "(1:15) Medians on the board over the first 250 dev1 frames: token search 4.1 seconds, CFOG 3.9, descriptors 1.3, about 10.1 for coarse; fine matching 4.4. Two overlaps were measured: RANSAC on a CPU thread took a candidate from 1.14 to 0.98 seconds, and matching the first candidate on a second CUDA stream while CFOG runs took a frame from 5.1 to 4.7 seconds. A running estimate of what one candidate costs, starting at 1 second and capped at 8, decides whether another candidate can still finish before 28.5 seconds." });
  const tx = MX, tw = 12.13, tt = 16;
  label(s, "Median seconds per frame, Orin NX 15 W", MX, 1.95, 8, { g: 1 });
  const seg = [[0, 4.1, C.hot, "Tokens 4.1"], [4.1, 8.0, "FF9A4A", "CFOG 3.9"], [8.0, 9.3, C.gold, "Desc 1.3"], [9.3, 10.1, C.dim, ""], [10.1, 14.5, C.violet, "Fine matching 4.4"]];
  seg.forEach(([a, b, col, t], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: tx + tw * a / tt, y: 2.35, w: tw * (b - a) / tt, h: 0.65, fill: { color: col }, line: { color: C.bg, width: 1.5 }, objectName: nm(1 + i, "w") });
    if (t) txt(s, t, tx + tw * a / tt + 0.1, 2.35, tw * (b - a) / tt - 0.12, 0.65, { size: 13, bold: true, color: C.bg, valign: "middle", g: 1 + i });
  });
  txt(s, "coarse ≈ 10.1 s", tx, 3.05, tw * 10.1 / tt, 0.3, { font: F.mono, size: 11, color: C.muted, align: "center", g: 5 });
  txt(s, "14.4 s", tx + tw * 14.5 / tt + 0.1, 2.45, 1.3, 0.45, { font: F.head, size: 20, bold: true, color: C.text, g: 6 });
  label(s, "Overlaps, measured on the board", MX, 3.65, 8, { g: 7 });
  const ov = [["RANSAC on a CPU thread (seconds per candidate)", 1.14, 0.98, 5.0], ["First match on a second CUDA stream (seconds per frame)", 5.1, 4.7, 1.2]];
  ov.forEach(([n, a, b, k], i) => {
    const y = 4.05 + i * 1.1;
    txt(s, n, MX, y, 8.8, 0.3, { size: 14, g: 8 + i });
    s.addShape(pres.shapes.RECTANGLE, { x: MX, y: y + 0.36, w: a * k, h: 0.26, fill: { color: C.dim }, line: { color: C.dim, width: 0 }, objectName: nm(8 + i, "w") });
    s.addShape(pres.shapes.RECTANGLE, { x: MX, y: y + 0.66, w: b * k, h: 0.26, fill: { color: C.hot }, line: { color: C.hot, width: 0 }, objectName: nm(8 + i, "w") });
    txt(s, `before ${a} s`, MX + a * k + 0.1, y + 0.34, 2, 0.3, { font: F.mono, size: 11, color: C.muted, g: 8 + i });
    txt(s, `after ${b} s`, MX + b * k + 0.1, y + 0.64, 2, 0.3, { font: F.mono, size: 11, color: C.hot, g: 8 + i });
  });
  card(s, 9.9, 3.65, 2.83, 2.95, { g: 11 });
  label(s, "When to stop", 10.1, 3.85, 2.5, { g: 11 });
  txt(s, "Start another candidate only if the time left exceeds t, a running cost estimate: 1 s at the start of each frame, then the measured cost, capped at 8 s.", 10.1, 4.2, 2.45, 2.3, { size: 13, color: C.muted, g: 11 });
}

// 36 what paid off
{
  const s = newSlide({ kicker: "05 · What paid off", title: "Five changes cut 12.6 seconds per frame", notes:
    "(1:00) Seconds saved per frame by each change, measured in paired board runs. The FFT cache with batching saved 6.9 seconds but costs 2.6 GB. Lean CFOG 2.7, GPU verification 1.4, the RANSAC thread 1.2, and the early first match 0.39 for 0.1 GB. Four kernel rewrites inside the fine matcher cut one window from 282 to 233 ms." });
  s.addChart(pres.charts.BAR, [{ name: "Seconds saved", labels: ["FFT cache + batching", "Lean CFOG", "GPU verification", "RANSAC thread", "Early first match"], values: [6.9, 2.7, 1.4, 1.2, 0.39] }], {
    x: MX, y: 1.9, w: 7.6, h: 4.8, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [C.hot, "FF9A4A", C.gold, C.gold, C.violet], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0#\" s\"",
    valAxisMinVal: 0, valAxisMaxVal: 8, valAxisMajorUnit: 2, showLegend: false, barGapWidthPct: 40, ...chartBase, catAxisLabelFontSize: 14, objectName: nm(1) });
  card(s, 8.6, 1.95, 4.13, 4.7, { g: 2 });
  label(s, "Kernel rewrites, per window", 8.85, 2.15, 3.7, { g: 2 });
  const k = [["Fused re-rank kernel", "52 → 12 ms"], ["Arg-max, no 46 MB copy", "37 → 27.5 ms"], ["Query-side cache", "139 → 130 ms"], ["Folded BatchNorm, fp16", "102 → 91 ms"], ["Fused encoder layers", "139 → 122 ms"]];
  k.forEach(([a, b], i) => {
    txt(s, a, 8.85, 2.55 + i * 0.55, 2.4, 0.45, { size: 13, color: C.muted, g: 2 });
    txt(s, b, 11.0, 2.55 + i * 0.55, 1.6, 0.45, { font: F.mono, size: 13, bold: true, align: "right", g: 2 });
  });
  txt(s, "282 → 233 ms", 8.85, 5.4, 3.7, 0.6, { font: F.head, size: 28, bold: true, color: C.hot, g: 3, kind: "z" });
  txt(s, "one fine-matching window, all four together", 8.85, 5.95, 3.7, 0.4, { size: 12, color: C.muted, g: 3 });
}

// 37 board runs
{
  const s = newSlide({ kicker: "05 · Measured on the board", title: "Board runs went from 24 late frames to none, at 0.997 on 250 frames", notes:
    "(1:15) Every step was run on the board in 15 W mode. The first board run scored 0.884 on dev1 with 24 frames over 30 seconds. Early fine matching brought that to 0.949 with none late. The final configuration on the first 250 dev1 frames, flown at 100 to 150 m, scored 0.997 with a 14.4 second median and 22.9 second worst case. That run is commit 06613fd with a 26 second budget; main 9cd7c2d has not yet been run on the board." });
  const runs = [["First board run", "0.884", "24.8 / 32.8 s", "24", "9.6 GB", C.dim], ["Early fine matching", "0.949", "15.2 / 27.2 s", "0", "11.1 GB", C.gold], ["Final, 250 frames", "0.997", "14.4 / 22.9 s", "0", "11.1 GB", C.hot]];
  runs.forEach(([n, sc, t, late, gb, col], i) => {
    const x = MX + i * 4.1, y = 1.95;
    card(s, x, y, 3.9, 3.9, { g: 1 + i, line: i === 2 ? C.hot : C.line });
    txt(s, n, x + 0.3, y + 0.25, 3.4, 0.4, { font: F.head, size: 17, bold: true, color: C.muted, g: 1 + i });
    txt(s, sc, x + 0.3, y + 0.7, 3.4, 1.0, { font: F.head, size: 60, bold: true, color: col, g: 1 + i, kind: "z" });
    [["median / max", t], ["over 30 s", late], ["peak RAM", gb]].forEach(([a, b], j) => {
      txt(s, a, x + 0.3, y + 1.95 + j * 0.55, 1.8, 0.4, { size: 13, color: C.muted, g: 1 + i });
      txt(s, b, x + 1.9, y + 1.95 + j * 0.55, 1.75, 0.4, { font: F.mono, size: 14, bold: true, align: "right", color: j === 1 && b !== "0" ? C.ember : C.text, g: 1 + i });
    });
  });
  txt(s, "dev1 on the Orin NX, 15 W. Final run: first 250 frames (100–150 m), commit 06613fd, 26 s budget. Main 9cd7c2d (28.5 s budget, second LoFTR) is not yet run on the board.", MX, 6.1, 12.1, 0.6, { size: 13, color: C.muted, g: 4 });
}

// 38 memory + power + bug
{
  const s = newSlide({ kicker: "05 · Memory, power, one board-only bug", title: "11.5 GB peak on all of dev1, 2.5 GB under the 14 GB cap", notes:
    "(1:15) Memory: a cache-off build uses 8.1 GB; the FFT cache adds 2.6, the descriptor bank 0.5, the second CUDA stream 0.1, which predicts 11.3; the 250-frame board run peaked at 11.1 and main on all of dev1 at 11.5. Power stayed under 13 W and the GPU under 56 degrees. And one bug only the board had: OpenCV 4.10 on the Jetson returns the inlier mask from the best random sample, before refinement, finding about 7 percent fewer inliers than OpenCV 5.0 on the server. We recount the inliers of the refined homography ourselves: 0.05 ms, plus 38 points on dev1." });
  label(s, "Peak board RAM, GB", MX, 1.95, 6, { g: 1 });
  const tw = 7.4, cap = 14;
  const parts = [[0, 8.1, C.dim, "cache off 8.1"], [8.1, 10.7, C.hot, "+2.6 FFT"], [10.7, 11.2, C.gold, ""], [11.2, 11.3, C.violet, ""]];
  parts.forEach(([a, b, col, t], i) => {
    s.addShape(pres.shapes.RECTANGLE, { x: MX + tw * a / cap, y: 2.35, w: tw * (b - a) / cap, h: 0.7, fill: { color: col }, line: { color: C.bg, width: 1 }, objectName: nm(1 + i, "w") });
    if (t) txt(s, t, MX + tw * a / cap + 0.08, 2.35, tw * (b - a) / cap, 0.7, { size: 13, bold: true, color: C.bg, valign: "middle", g: 1 + i });
  });
  s.addShape(pres.shapes.LINE, { x: MX + tw, y: 2.2, w: 0, h: 1.0, line: { color: C.ember, width: 2 }, objectName: nm(5) });
  txt(s, "14 GB cap", MX + tw - 1.3, 3.2, 1.3, 0.3, { font: F.mono, size: 11, color: C.ember, align: "right", g: 5 });
  txt(s, "+0.5 descriptor bank · +0.1 second stream = 11.3 predicted", MX, 3.2, 5.6, 0.3, { size: 12, color: C.muted, g: 4 });
  [["11.5 GB", "main, all of dev1"], ["< 13 W", "sustained power"], ["< 56 °C", "GPU temperature"]].forEach(([b, l], i) => stat(s, b, l, MX + i * 2.5, 3.85, 2.35, { size: 30, bh: 0.6, color: i ? C.text : C.hot, g: 6 + i, ssize: 13 }));
  card(s, 8.4, 1.95, 4.33, 4.7, { g: 9, line: C.ember });
  label(s, "A bug only the board had", 8.65, 2.15, 3.9, { g: 9, color: C.ember });
  txt(s, "OpenCV 4.10 on the Jetson returns RANSAC's inlier mask from the best random sample, before refinement.", 8.65, 2.55, 3.85, 1.3, { size: 14, g: 9 });
  stat(s, "−7 %", "inliers vs OpenCV 5.0 on the server, pushing correct matches under the bar", 8.65, 3.85, 3.85, { size: 32, bh: 0.6, sh: 0.7, color: C.ember, g: 10, ssize: 13 });
  txt(s, "Fix: recount the inliers of the refined homography ourselves. +0.05 ms, +38 points on dev1.", 8.65, 5.35, 3.85, 1.1, { size: 14, bold: true, color: C.mint, g: 11 });
  txt(s, "RAM from tegrastats (CPU + GPU, unified). Stacked parts from paired runs on the same frames.", MX, 6.4, 7.5, 0.3, { size: 11, color: C.dim, g: 12 });
}

// ================================================================== 06 RESULTS
divider(5, "Results", "26 cases and 5,364 frames on the production serve path, plus a test built to break it", "(0:15) Results.");

// 40 all cases
{
  const s = newSlide({ kicker: "06 · Results", title: "Eight test collections, 5,364 frames, 2 wrong answers, 0 late", notes:
    "(1:15) The final engine, main 9cd7c2d, on every collection, through the production serve entry point on the A100 server, with ground truth removed from the payload and a fixed search prior per frame. dev1 0.961, dev2 0.904, Thermal-UAV 0.954, HyTES DEM sites 0.838, P4 0.834, HyTES 15 sites 0.763, and the two collections with freshly built stores, FerraraIT 0.928 and VintageDairy 0.927. Two wrong answers in total, no late results." });
  const lab = ["dev1 (500)", "Thermal-UAV (2,350)", "FerraraIT (60)", "VintageDairy (136)", "dev2 (500)", "HyTES DEM sites (500)", "P4 (300)", "HyTES 15 sites (1,018)"];
  const val = [0.9608, 0.9535, 0.9283, 0.9265, 0.9042, 0.8384, 0.8343, 0.7632];
  s.addChart(pres.charts.BAR, [{ name: "Score", labels: lab, values: val }], {
    x: MX, y: 1.9, w: 8.4, h: 4.85, barDir: "bar", catAxisOrientation: "maxMin", chartColors: [C.hot, C.gold, C.ice, C.ice, C.hot, C.violet, C.ice, C.violet], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 1.05, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", showLegend: false, barGapWidthPct: 35, ...chartBase, catAxisLabelFontSize: 13, objectName: nm(1) });
  card(s, 9.35, 1.95, 3.38, 4.75, { g: 2 });
  label(s, "Per collection", 9.6, 2.15, 3, { g: 2 });
  const rows = [["Answered", "4,771 / 5,364"], ["Wrong (−20)", "2"], ["Late (> 30 s)", "0"], ["dev2 p95", "5.9 s"], ["HyTES p95", "7.6 s"]];
  rows.forEach(([a, b], i) => {
    txt(s, a, 9.6, 2.55 + i * 0.6, 1.7, 0.45, { size: 14, color: C.muted, g: 2 });
    txt(s, b, 11.0, 2.55 + i * 0.6, 1.55, 0.45, { font: F.mono, size: 14, bold: true, align: "right", color: i === 1 ? C.ember : C.text, g: 2 });
  });
  txt(s, "Latency on the A100 server, not the board.", 9.6, 5.65, 2.95, 0.6, { size: 12, color: C.dim, g: 3 });
  txt(s, "A100 server, production serve path, main 9cd7c2d. Search prior uniform within 5 km.", MX, 6.75, 8.5, 0.25, { size: 11, color: C.dim, g: 4 });
}

// 41 HyTES per site
{
  const s = newSlide({ kicker: "06 · HyTES", title: "HyTES: 14 of 15 sites without a wrong answer, Suffolk farmland the hard case", notes:
    "(1:00) The 15 held-out HyTES sites, up to 2,750 m, three continents. Ten sites score between 0.728 and 0.913, and 14 of 15 give no wrong answer. Suffolk, flat featureless farmland, scores 0.377: the true place ranks first in coarse search on only 62 percent of frames, the engine abstains on half of them, and it has the one wrong answer. Frames from 1 to 2 km score 0.811, above 2 km 0.773, below 1 km 0.666." });
  const sites = [["Winelands", 0.9133], ["Treviso", 0.9067], ["Cederberg", 0.8807], ["Tankwa 7a50", 0.865], ["St Helena", 0.8409], ["Theewaters 2", 0.825], ["N. Bakersfield", 0.82], ["Theewaters 1", 0.7867], ["Tankwa 131047", 0.775], ["Swartberg", 0.7283], ["De Hoop 1", 0.6733], ["Tankwa 89aa", 0.6667], ["Langebaan", 0.6317], ["De Hoop 25fe", 0.5483], ["Suffolk", 0.3767]];
  s.addChart(pres.charts.BAR, [{ name: "Score", labels: sites.map((x) => x[0]), values: sites.map((x) => x[1]) }], {
    x: MX, y: 1.85, w: 7.9, h: 5.0, barDir: "bar", catAxisOrientation: "maxMin", chartColors: sites.map((x) => (x[1] < 0.5 ? C.ember : x[1] >= 0.8 ? C.hot : "C8682A")), showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 10,
    valAxisMinVal: 0, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", showLegend: false, barGapWidthPct: 30, ...chartBase, catAxisLabelFontSize: 11, objectName: nm(1) });
  label(s, "By flying height", 8.95, 1.95, 3.7, { g: 2 });
  [["Below 1 km", 0.6657, 169], ["1–2 km", 0.8111, 208], ["≥ 2 km", 0.7733, 641]].forEach(([n, v, f], i) => {
    const y = 2.35 + i * 1.05;
    txt(s, n, 8.95, y, 1.8, 0.4, { size: 14, color: C.muted, g: 2 + i });
    txt(s, v.toFixed(3), 10.7, y - 0.08, 2.0, 0.55, { font: F.head, size: 26, bold: true, align: "right", color: i === 1 ? C.hot : C.text, g: 2 + i });
    txt(s, `${f} frames`, 8.95, y + 0.4, 1.8, 0.3, { font: F.mono, size: 11, color: C.dim, g: 2 + i });
  });
  card(s, 8.95, 5.55, 3.78, 1.15, { g: 5, line: C.ember });
  txt(s, "Suffolk: 29 of 60 answered, 1 wrong (4.7 km off). Flat fields give the matcher few points.", 9.15, 5.6, 3.45, 1.05, { size: 13, color: C.text, valign: "middle", g: 5 });
}

// 42 displaced search
{
  const s = newSlide({ kicker: "06 · Safety test", title: "With the search centre 5.5–7.5 km off, bb0 makes 6 wrong answers where s250 made 3", notes:
    "(1:15) A test built to break the engine: we move the search centre 5.5 to 7.5 km from the truth, outside the promised 5 km. Many answers are still right because coarse search reaches beyond 5 km at altitude; what counts is wrong answers. On 660 paired frames, the high-altitude matcher bb0 answers more, 341 against 294, but makes 6 wrong answers against 3: 4 new, 1 removed. The promotion test on 10 HyTES sites had found none. This is the cost of the dev2 gain, and we report it." });
  const arms = [["s250 at ≥ 1 km", "control", 294, 3, C.ice], ["bb0 at ≥ 1 km", "main 9cd7c2d", 341, 6, C.hot]];
  arms.forEach(([n, sub, ans, wr, col], i) => {
    const x = MX + i * 3.55, y = 1.95;
    card(s, x, y, 3.35, 4.7, { g: 1 + i, line: col });
    txt(s, n, x + 0.3, y + 0.25, 2.9, 0.45, { font: F.head, size: 19, bold: true, color: col, g: 1 + i });
    txt(s, sub, x + 0.3, y + 0.7, 2.9, 0.3, { font: F.mono, size: 11, color: C.muted, g: 1 + i });
    txt(s, String(wr), x + 0.3, y + 1.15, 2.9, 1.3, { font: F.head, size: 96, bold: true, color: i ? C.ember : C.text, g: 1 + i, kind: "z" });
    txt(s, "wrong answers (−20)", x + 0.3, y + 2.62, 2.9, 0.35, { size: 14, color: C.muted, g: 1 + i });
    txt(s, String(ans), x + 0.3, y + 3.2, 2.9, 0.7, { font: F.head, size: 40, bold: true, color: C.text, g: 1 + i });
    txt(s, "answered of 660", x + 0.3, y + 3.85, 2.9, 0.35, { size: 14, color: C.muted, g: 1 + i });
  });
  card(s, 7.85, 1.95, 4.88, 4.7, { g: 3 });
  label(s, "Wrong answers that differ (all ≥ 1 km)", 8.1, 2.15, 4.5, { g: 3 });
  const rows = [["FerraraIT r1_145", "1,093 m", "5.4 km off", "—"], ["FerraraIT r3_048", "1,025 m", "—", "1.4 km off"], ["P4 test_0071", "2,337 m", "7.0 km off", "+10"], ["Cederberg r0_035", "2,461 m", "4.5 km off", "—"], ["Swartberg r1_283", "2,955 m", "370 m off", "+3"]];
  txt(s, "frame", 8.1, 2.55, 1.9, 0.3, { font: F.mono, size: 10, color: C.dim, g: 3 });
  txt(s, "bb0", 10.3, 2.55, 1.0, 0.3, { font: F.mono, size: 10, color: C.hot, g: 3 });
  txt(s, "s250", 11.5, 2.55, 1.0, 0.3, { font: F.mono, size: 10, color: C.ice, g: 3 });
  rows.forEach(([f, h, a, b], i) => {
    const y = 2.9 + i * 0.62;
    txt(s, f, 8.1, y, 2.4, 0.3, { size: 13, g: 4 + i });
    txt(s, h, 8.1, y + 0.28, 2.4, 0.3, { font: F.mono, size: 10, color: C.dim, g: 4 + i });
    txt(s, a, 10.3, y + 0.05, 1.15, 0.4, { font: F.mono, size: 11, bold: a !== "—", color: a === "—" ? C.dim : C.ember, g: 4 + i });
    txt(s, b, 11.5, y + 0.05, 1.15, 0.4, { font: F.mono, size: 11, bold: b.includes("km"), color: b.includes("km") ? C.ember : C.dim, g: 4 + i });
  });
  txt(s, "— = no answer. 40 frames per case on 15 cases with ≥ 1 km frames; P4 100.", 8.1, 6.05, 4.5, 0.5, { size: 11, color: C.dim, g: 9 });
}

// 43 limitations
{
  const s = newSlide({ kicker: "06 · Limitations", title: "Where the engine is still weak", notes:
    "(1:15) These come from how the pipeline is built. Coarse search holds the answer: a place ranked below 30 is never matched. Coarse search is slow: about 8 seconds of token search and CFOG. Token search only looks within 10 degrees and 7 percent of the metadata. Repeating street grids and fields can give many consistent inliers at the wrong place. The last-answer rule is a fixed z threshold. Thermal against optical breaks down on water, haze and bare fields. And main has not yet been run on the board, and truth-masked negatives could not be rerun on the cleaned engine." });
  const lim = [
    ["Coarse holds the answer", "Ranks 1–9 first, 10–30 if time is left. A place below rank 30 is never matched."],
    ["Coarse is slow", "Token search and CFOG take about 8 s, leaving the rest of 28.5 s for fine matching."],
    ["Narrow metadata search", "±10° heading and ±7 % scale around the metadata; worse metadata is harder to recover."],
    ["Inliers can be fooled", "Repeating street grids and fields give many consistent inliers at the wrong place."],
    ["Hand-set last answer", "A fixed z ≥ 6.1 rule; the learned abstention layer did not beat it."],
    ["Not yet covered", "Main 9cd7c2d not yet run on the board; no hidden-truth test of the shipped build; HyTES frames are rendered, not from the final camera."],
  ];
  lim.forEach(([h, b], i) => {
    const x = MX + (i % 3) * 4.1, y = 1.95 + Math.floor(i / 3) * 2.4;
    card(s, x, y, 3.9, 2.2, { g: i + 1, line: i === 5 ? C.ember : C.line });
    txt(s, String(i + 1).padStart(2, "0"), x + 0.3, y + 0.22, 1, 0.4, { font: F.mono, size: 13, bold: true, color: i === 5 ? C.ember : C.hot, g: i + 1 });
    txt(s, h, x + 0.3, y + 0.6, 3.4, 0.45, { font: F.head, size: 19, bold: true, g: i + 1 });
    txt(s, b, x + 0.3, y + 1.1, 3.35, 1.0, { size: 13, color: C.muted, g: i + 1 });
  });
}

// 44 declarations
{
  const s = newSlide({ kicker: "Declared", title: "Models, data and licences", notes:
    "(0:30) What we used and under which licence. Pretrained DINOv2, BoQ, MegaLoc and MINIMA-LoFTR are used as released; only the adapters and fine-tuned checkpoints on top are ours. All datasets are public or organiser-supplied." });
  const models = [["DINOv2 ViT-B/14", "token search backbone", "Apache-2.0"], ["MINIMA-LoFTR", "fine matcher base", "Apache-2.0"], ["BoQ", "global descriptor", "MIT"], ["MegaLoc", "global descriptor", "MIT"], ["SALAD", "MegaLoc aggregation", "GPL-3.0"], ["OpenCV", "geometry, RANSAC", "Apache-2.0"]];
  const data = [["NASA HyTES L1 + L2", "training, test", "NASA open data"], ["Thermal-UAV", "training, test", "Apache-2.0; map terms"], ["NAIP, USGS 3DEP", "P4 render, HyTES maps", "Public domain"], ["Copernicus GLO-30", "terrain at run time", "Free, with notice"], ["ESA WorldCover", "terrain labels", "CC BY 4.0"], ["Sentinel-2, Landsat", "HyTES maps outside US", "Open (EU, USGS)"]];
  [[models, "Models and software"], [data, "Data"]].forEach(([rows, h], c) => {
    const x = MX + c * 6.15;
    label(s, h, x, 1.95, 5.8, { g: 1 + c });
    rows.forEach(([a, b, l], i) => {
      const y = 2.35 + i * 0.68;
      card(s, x, y, 5.95, 0.58, { g: 1 + c, fill: C.panel, transparency: 20 });
      txt(s, a, x + 0.2, y, 2.2, 0.58, { size: 13.5, bold: true, valign: "middle", g: 1 + c });
      txt(s, b, x + 2.4, y, 1.75, 0.58, { size: 11.5, color: C.muted, valign: "middle", g: 1 + c });
      txt(s, l, x + 4.0, y, 1.8, 0.58, { font: F.mono, size: 10.5, color: C.gold, align: "right", valign: "middle", g: 1 + c });
    });
  });
}

// 45 thank you
{
  const s = newSlide({ bg: "bg_section.jpg", footer: false, transition: "fade", notes: "(Q&A) Thank you. Happy to take questions." });
  frame(s, 6.4, 1.0, 6.33, 3.57, { g: 1, color: "3A2A22" });
  img(s, "d2_hero_wide.png", 6.4, 1.0, 6.33, 3.57, { g: 1 });
  txt(s, "Thank you", MX, 1.2, 5.6, 1.2, { font: F.head, size: 64, bold: true, color: C.text, g: 2 });
  txt(s, "Questions welcome", MX, 2.45, 5.6, 0.5, { size: 22, color: C.muted, g: 2 });
  [["0.961", "dev1"], ["0.904", "dev2"], ["2", "wrong in 5,364 frames"], ["0.997", "board, 250 dev1 frames"]].forEach(([b, l], i) => {
    const x = MX + i * 3.07;
    txt(s, b, x, 5.2, 2.9, 0.85, { font: F.head, size: 44, bold: true, color: i === 2 ? C.gold : C.hot, g: 3 + i, kind: "z" });
    txt(s, l, x, 6.05, 2.9, 0.4, { size: 14, color: C.muted, g: 3 + i });
  });
  txt(s, "TEAM 5709  ·  IDEAFORGE UAV VISUAL GEO-LOCALISATION", MX, 6.9, 9, 0.3, { font: F.mono, size: 11, color: C.dim, cs: 2, g: 7 });
}

pres.writeFile({ fileName: path.join(__dirname, OUT) }).then(() => {
  fs.writeFileSync(path.join(__dirname, "motion.json"), JSON.stringify(motion, null, 1));
  console.log("wrote", OUT, slideNo, "slides");
});
