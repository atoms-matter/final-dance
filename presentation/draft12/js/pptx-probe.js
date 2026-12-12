/* Only active with ?export&pptx=...: hides text (notext) and/or pictures (noimg) for background captures,
   and collects every text block, picture and note per slide into window.PPTX_DATA for the PowerPoint export. */
(() => {
  const q = new URLSearchParams(location.search).get("pptx"); if (q == null) return;
  const doc = document, css = doc.createElement("style");
  css.textContent = (/notext/.test(q) ? ".slide, .slide *{color:transparent!important;text-shadow:none!important;caret-color:transparent!important} .slide svg text, .slide svg tspan{fill:transparent!important}" : "") + (/noimg/.test(q) ? " .slide img:not(.wstill){visibility:hidden!important}" : "");
  doc.head.appendChild(css);
  const hex = c => { const m = c.match(/rgba?\(([\d.]+),\s*([\d.]+),\s*([\d.]+)(?:,\s*([\d.]+))?/); if (!m) return null; return { hex: [m[1], m[2], m[3]].map(v => (+v | 0).toString(16).padStart(2, "0")).join("").toUpperCase(), a: m[4] == null ? 1 : +m[4] }; };
  const vis = el => { for (let e = el; e && e.nodeType === 1; e = e.parentElement) { const s = getComputedStyle(e); if (s.display === "none" || s.visibility === "hidden" || +s.opacity < .05) return false; } return true; };
  const isBlock = e => !getComputedStyle(e).display.startsWith("inline");
  function collect() {
    const out = [];
    doc.querySelectorAll(".slide").forEach((s, si) => {
      const R = s.getBoundingClientRect(), k = R.width / 1920, rel = r => ({ x: (r.left - R.left) / k, y: (r.top - R.top) / k, w: r.width / k, h: r.height / k });
      const blocks = new Set();
      const walker = doc.createTreeWalker(s, NodeFilter.SHOW_TEXT); let n;
      while ((n = walker.nextNode())) { if (!n.textContent.trim()) continue; const p = n.parentElement; if (!p || p.closest("svg, canvas, script, style")) continue; let b = p; while (b !== s && !isBlock(b)) b = b.parentElement; if (b !== s) blocks.add(b); }
      const html = [];
      blocks.forEach(b => {
        if (!vis(b)) return; const runs = [], tw = doc.createTreeWalker(b, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT); let m, lastTop = null;
        while ((m = tw.nextNode())) {
          if (m.nodeType === 1) { if (m.tagName === "BR") runs.push({ br: 1 }); continue; }
          let nb = m.parentElement; while (nb !== b && !isBlock(nb)) nb = nb.parentElement; if (nb !== b) continue;
          const st = getComputedStyle(m.parentElement), c = hex(st.color), up = st.textTransform === "uppercase", base = { col: c?.hex, ca: c?.a, size: parseFloat(st.fontSize), wt: +st.fontWeight || (st.fontWeight === "bold" ? 700 : 400), it: st.fontStyle === "italic", ff: st.fontFamily, fs: parseFloat(st.fontStretch) || 100, ls: parseFloat(st.letterSpacing) || 0 };
          // split into words and take the browser's own line breaks
          const txt = m.textContent; let pos = 0;
          for (const tok of txt.split(/(\s+)/)) { if (!tok) continue; const a0 = pos; pos += tok.length; if (/^\s+$/.test(tok)) { runs.push({ ...base, t: " " }); continue; }
            const rg2 = doc.createRange(); rg2.setStart(m, a0); rg2.setEnd(m, pos); const rr2 = rg2.getClientRects()[0]; if (rr2) { if (lastTop != null && rr2.top > lastTop + base.size * .5) runs.push({ br: 1 }); lastTop = rr2.top; }
            runs.push({ ...base, t: up ? tok.toUpperCase() : tok }); }
        }
        if (!runs.some(r => r.t && r.t.trim())) return; const tn = []; { const w2 = doc.createTreeWalker(b, NodeFilter.SHOW_TEXT); let z; while ((z = w2.nextNode())) if (z.textContent.trim()) tn.push(z); } const rg = doc.createRange(); rg.setStart(tn[0], tn[0].textContent.search(/\S/)); const last = tn[tn.length - 1]; rg.setEnd(last, last.textContent.replace(/\s+$/, "").length); const rr = rg.getBoundingClientRect(); if (!rr.width) return;
        const bs = getComputedStyle(b); html.push({ ...rel(rr), runs, ta: bs.textAlign, lh: parseFloat(bs.lineHeight) || null });
      });
      s.querySelectorAll("svg text").forEach(t => { if (!t.textContent.trim() || !vis(t)) return; const st = getComputedStyle(t), c = hex(st.fill) || hex(st.color); html.push({ ...rel(t.getBoundingClientRect()), runs: [{ t: t.textContent.trim(), col: c?.hex, ca: c?.a, size: parseFloat(st.fontSize), wt: +st.fontWeight || 400, it: st.fontStyle === "italic", ff: st.fontFamily, ls: parseFloat(st.letterSpacing) || 0 }], ta: t.getAttribute("text-anchor") === "middle" ? "center" : t.getAttribute("text-anchor") === "end" ? "right" : "left", svg: 1 }); });
      const imgs = [];
      s.querySelectorAll("img:not(.wstill)").forEach(im => { if (!vis(im)) return; let r = im.getBoundingClientRect(); const p = im.parentElement.getBoundingClientRect(); const x0 = Math.max(r.left, p.left), y0 = Math.max(r.top, p.top), x1 = Math.min(r.right, p.right), y1 = Math.min(r.bottom, p.bottom); if (x1 - x0 < 4 || y1 - y0 < 4) return; imgs.push(rel({ left: x0, top: y0, width: x1 - x0, height: y1 - y0 })); });
      const c = s.querySelector("canvas.sc"), hits = c?._hits || [];
      hits.filter(h => h.kind === "img").forEach(h => imgs.push({ x: h.x, y: h.y, w: h.w, h: h.h, canvas: 1 }));
      const docR = { x: R.left + scrollX, y: R.top + scrollY, w: R.width, h: R.height };
      out.push({ i: si, rect: docR, notes: s.dataset.notes || "", html, canvas: hits.filter(h => h.kind === "text"), imgs });
    });
    return out;
  }
  window.PPTX_COLLECT = () => JSON.stringify(collect());
})();
