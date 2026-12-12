// node build_pptx.js <capture dir> <out.pptx>  -- editable PowerPoint from the deck capture (text boxes over a text-free background)
const fs = require("fs"), path = require("path"), pptxgen = require("pptxgenjs");
const [dir, outFile] = process.argv.slice(2), D = JSON.parse(fs.readFileSync(path.join(dir, "data.json"), "utf8"));
const IN = v => +(v / 144).toFixed(4), PT = px => +(px * 0.5).toFixed(1);
const pres = new pptxgen(); pres.layout = "LAYOUT_WIDE"; pres.title = "Team 5709 · end-term"; pres.author = "Team 5709";
const hexOf = c => { if (!c) return { h: "EEF2EE", a: 1 }; if (c[0] === "#") { let h = c.slice(1); if (h.length === 3) h = h.split("").map(x => x + x).join(""); return { h: h.slice(0, 6).toUpperCase(), a: 1 }; } const m = c.match(/rgba?\(([\d.]+),\s*([\d.]+),\s*([\d.]+)(?:,\s*([\d.]+))?/); if (!m) return { h: "EEF2EE", a: 1 }; return { h: [m[1], m[2], m[3]].map(v => (+v | 0).toString(16).padStart(2, "0")).join("").toUpperCase(), a: m[4] == null ? 1 : +m[4] }; };
const face = ff => /JetBrains|mono/i.test(ff || "") ? "JetBrains Mono" : /Garamond/i.test(ff || "") ? "EB Garamond" : "Archivo";
const crops = JSON.parse(fs.readFileSync(path.join(dir, "crops.json"), "utf8"));
D.forEach(d => {
  const n = String(d.i + 1).padStart(2, "0"), s = pres.addSlide();
  s.background = { path: path.join(dir, `bg-${n}.png`) };
  (crops[n] || []).forEach((c, j) => s.addImage({ path: path.join(dir, c.file), x: IN(c.x), y: IN(c.y), w: IN(c.w), h: IN(c.h), objectName: `picture ${j + 1}` }));
  // HTML text blocks: the browser's own line breaks, spaces tidied, same-style words merged
  d.html.forEach((b, j) => {
    const lines = [[]]; b.runs.forEach(r => { if (r.br) lines.push([]); else lines[lines.length - 1].push(r); });
    const styleKey = r => [r.col, r.ca, r.size, r.wt, r.it, r.ff, r.fs, r.ls].join("|"), out = [];
    lines.forEach((ln, li) => { const m = []; ln.forEach(r => { let t = r.t; if (!m.length) t = t.replace(/^\s+/, ""); else if (/\s$/.test(m[m.length - 1].t)) t = t.replace(/^\s+/, ""); if (!t) return; const last = m[m.length - 1]; if (last && !t.trim()) { last.t += " "; return; } if (last && styleKey(last) === styleKey(r)) last.t += t; else m.push({ ...r, t }); }); if (m.length) m[m.length - 1].t = m[m.length - 1].t.replace(/\s+$/, ""); m.forEach((r, k) => { if (!r.t) return; const o = { color: r.col || "EEF2EE", fontSize: PT(r.size), bold: r.wt >= 650, italic: !!r.it, fontFace: /JetBrains|mono/i.test(r.ff || "") ? "JetBrains Mono" : /Garamond/i.test(r.ff || "") ? "EB Garamond" : (r.fs && r.fs < 97 ? "Archivo SemiCondensed" : "Archivo") }; if (r.ls) o.charSpacing = PT(r.ls); if (r.ca != null && r.ca < .95) o.transparency = Math.round((1 - r.ca) * 100); if (k === m.length - 1 && li < lines.length - 1) o.breakLine = true; out.push({ text: r.t, options: o }); }); });
    if (!out.length) return;
    const W = b.w * 1.1 + 8, X = b.ta === "right" || b.ta === "end" ? b.x + b.w - W : b.ta === "center" ? b.x + b.w / 2 - W / 2 : b.x;
    const opt = { x: IN(X), y: IN(b.y - 2), w: IN(W), h: IN(b.h + 4), margin: 0, valign: "top", align: b.ta === "right" || b.ta === "end" ? "right" : b.ta === "center" ? "center" : "left", wrap: false, fit: "none", isTextBox: true, objectName: `text ${j + 1}` };
    if (lines.length > 1 && b.lh) opt.lineSpacing = PT(b.lh);
    s.addText(out, opt);
  });
  // diagram text
  d.canvas.forEach((t, j) => {
    const c = hexOf(t.col), o = { color: c.h, fontSize: PT(t.z), bold: t.fw >= 650, fontFace: t.mono ? "JetBrains Mono" : "Archivo" }; const a = c.a * (t.alpha ?? 1); if (a < .95) o.transparency = Math.round((1 - a) * 100);
    if (t.para) { s.addText(t.s, { ...o, x: IN(t.x), y: IN(t.y), w: IN(t.w * 1.04 + 6), h: IN(t.h + 4), margin: 0, valign: "top", wrap: true, fit: "none", lineSpacing: PT(t.lh), isTextBox: true, objectName: `diagram text ${j + 1}` }); return; }
    const W = t.w * 1.12 + 8, X = t.ta === "right" ? t.x + t.w - W : t.ta === "center" ? t.x + t.w / 2 - W / 2 : t.x;
    s.addText(t.s, { ...o, x: IN(X), y: IN(t.y), w: IN(W), h: IN(t.h), margin: 0, valign: "middle", align: t.ta === "right" ? "right" : t.ta === "center" ? "center" : "left", wrap: false, fit: "none", isTextBox: true, objectName: `diagram text ${j + 1}` });
  });
  if (d.notes) s.addNotes(d.notes);
});
pres.writeFile({ fileName: outFile }).then(f => console.log("wrote", f));
