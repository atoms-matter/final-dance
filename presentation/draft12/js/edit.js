/* Edit mode for the deck. Press E to switch it on or off.
   Select: click any text, picture or box (Shift+click adds more). Dashed amber = diagram text, dashed blue = diagram picture/box.
   Move: drag, or arrow keys (Shift = 10 px).   Size: + / − keys or the toolbar.   Colour: toolbar.
   Retype: double-click.   Hide: Delete (shown faint while editing).   Reset layout of the item (keeps new words): R.   Esc: clear selection.
   Edits are kept in this browser at once. Ctrl+S (or Save) downloads edits.js: put it in js/ (replacing the old one)
   so the edits stay for everyone and in the PDF export. */
(() => {
  const doc = document, slides = [...doc.querySelectorAll(".slide")], KEY = "deck5709-edits", CAN = window.EDITS_CANVAS, HTM = window.EDITS_HTML;
  const norm = v => v == null ? {} : typeof v === "string" ? { t: v } : v;
  for (const k in CAN) CAN[k] = norm(CAN[k]); for (const k in HTM) { const v = HTM[k]; HTM[k] = typeof v === "string" ? { h: v } : v; }
  const path = el => { const s = el.closest(".slide"), out = []; for (let e = el; e && e !== s; e = e.parentElement) out.unshift([...e.parentElement.children].indexOf(e)); return slides.indexOf(s) + ":" + out.join("."); };
  const find = p => { const [i, rest] = p.split(":"); let e = slides[+i]; for (const n of (rest ? rest.split(".") : [])) e = e?.children[+n]; return e; };
  const store = () => { try { localStorage.setItem(KEY, JSON.stringify({ canvas: CAN, html: HTM })); } catch {} };
  const styleEl = (e, v) => { if (!e) return; if (v.h != null && e.innerHTML !== v.h) e.innerHTML = v.h; e.style.translate = v.dx || v.dy ? `${v.dx || 0}px ${v.dy || 0}px` : ""; e.style.scale = v.k && v.k !== 1 ? String(v.k) : ""; e.style.color = v.col || ""; e.style.opacity = v.hide ? (window.EDITING ? ".25" : "0") : ""; };
  const applyHtml = () => Object.entries(HTM).forEach(([p, v]) => styleEl(find(p), v));
  if (doc.readyState === "complete") applyHtml(); else addEventListener("load", applyHtml);

  // ---- toolbar
  const bar = doc.createElement("div"); bar.id = "editbar"; bar.hidden = true;
  bar.innerHTML = '<b>EDIT</b><span id="eb-n">nothing selected</span><button data-a="smaller">A−</button><button data-a="bigger">A+</button><input type="color" id="eb-col" title="colour"><button data-a="hide">Hide</button><button data-a="text">Retype</button><button data-a="reset">Reset item</button><i></i><button data-a="save" class="hi">Save edits.js</button><button data-a="undoall">Undo all</button><button data-a="help">?</button>';
  doc.body.appendChild(bar);
  const css = doc.createElement("style"); css.textContent = `#editbar[hidden]{display:none!important}#editbar{position:fixed;left:50%;top:10px;transform:translateX(-50%);z-index:99;display:flex;gap:8px;align-items:center;background:#16201C;border:1px solid #E3B341;color:#EEF2EE;padding:7px 12px;border-radius:8px;font:13px Archivo;user-select:none}#editbar b{color:#E3B341;letter-spacing:.12em}#editbar span{min-width:150px;color:#B9C4BF}#editbar i{width:10px}#editbar button{background:#2B3537;color:#EEF2EE;border:0;border-radius:5px;padding:5px 9px;font:600 12px Archivo;cursor:pointer}#editbar button.hi{background:#E3B341;color:#07090A}#editbar input{width:30px;height:24px;border:0;background:none;cursor:pointer}body.editing .slide{cursor:default}body.editing .e-sel{outline:2px solid #E3B341!important;outline-offset:3px}body.editing .slide [contenteditable=true]{outline:2px dashed #E3B341;cursor:text}`;
  doc.head.appendChild(css);

  // ---- selection: items are {type:"html", el, p} or {type:"can", k}
  let sel = [];
  const active = () => slides.find(x => x.classList.contains("active"));
  const canvasOf = s => s?.querySelector("canvas.sc");
  const stageXY = (e, s) => { const r = s.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * 1920, (e.clientY - r.top) / r.height * 1080, r.width / 1920]; };
  function refresh() {
    doc.querySelectorAll(".e-sel").forEach(e => e.classList.remove("e-sel")); sel.filter(i => i.type === "html").forEach(i => i.el.classList.add("e-sel"));
    window.EDIT_SEL = new Set(sel.filter(i => i.type === "can").map(i => i.k));
    const n = sel.length; doc.getElementById("eb-n").textContent = n ? `${n} selected` + (n === 1 ? (sel[0].type === "can" ? ` · diagram ${sel[0].kind || "item"}` : ` · ${sel[0].el.tagName.toLowerCase()}`) : "") : "nothing selected";
  }
  const get = i => i.type === "can" ? (CAN[i.k] ||= {}) : (HTM[i.p] ||= {});
  const put = () => { sel.forEach(i => { if (i.type === "html") styleEl(i.el, HTM[i.p]); }); store(); };
  const pickHtml = t => { if (!t || t === doc.body) return null; const s = t.closest(".slide"); if (!s || t === s || t.matches("canvas") || t.closest(".chrome, .nav, #editbar")) return null; if (t.closest("svg")) return t.closest(".afc") || null; const h = t.closest("h1, h2"); if (h) return h; if (t.tagName === "IMG") return t.parentElement; if (t.classList.contains("wd") || t.classList.contains("w")) return t.parentElement; return t; };
  function hitAt(e) { const s = active(), c = canvasOf(s); if (!s || !c?._hits) return null; const [x, y] = stageXY(e, s); return [...c._hits].reverse().find(b => x >= b.x - 5 && x <= b.x + b.w + 5 && y >= b.y - 4 && y <= b.y + b.h + 4) || null; }
  function choose(e) {
    const t = e.target, h = pickHtml(t), cand = hitAt(e);
    const bigBox = el => { const r = el.getBoundingClientRect(), s = active().getBoundingClientRect(); return r.width * r.height > s.width * s.height * .25; };
    if (cand && (!h || bigBox(h))) return { type: "can", k: cand.k, kind: cand.kind };
    if (h) return { type: "html", el: h, p: path(h) };
    return null;
  }
  const same = (a, b) => a.type === b.type && (a.type === "can" ? a.k === b.k : a.el === b.el);

  // ---- mouse: select, drag
  let drag = null;
  addEventListener("pointerdown", e => {
    if (!window.EDITING || e.target.closest("#editbar") || e.target.isContentEditable || e.button) return;
    const it = choose(e); e.preventDefault(); e.stopImmediatePropagation();
    if (!it) { if (!e.shiftKey) { sel = []; refresh(); } return; }
    if (e.shiftKey) { const j = sel.findIndex(s => same(s, it)); j >= 0 ? sel.splice(j, 1) : sel.push(it); } else if (!sel.some(s => same(s, it))) sel = [it];
    refresh(); const [, , sc] = stageXY(e, active()); drag = { x: e.clientX, y: e.clientY, sc, start: sel.map(i => { const v = get(i); return [v.dx || 0, v.dy || 0]; }) };
  }, true);
  addEventListener("pointermove", e => { if (!drag) return; const dx = (e.clientX - drag.x) / drag.sc, dy = (e.clientY - drag.y) / drag.sc; sel.forEach((i, n) => { const v = get(i); v.dx = Math.round(drag.start[n][0] + dx); v.dy = Math.round(drag.start[n][1] + dy); }); put(); }, true);
  addEventListener("pointerup", e => { if (drag) { drag = null; e.stopImmediatePropagation(); } }, true);
  addEventListener("click", e => { if (window.EDITING && !e.target.closest("#editbar") && !e.target.isContentEditable) { e.preventDefault(); e.stopImmediatePropagation(); } }, true);
  addEventListener("dblclick", e => { if (!window.EDITING || e.target.closest("#editbar")) return; const it = choose(e); if (!it) return; e.preventDefault(); e.stopImmediatePropagation(); sel = [it]; refresh(); retype(it); }, true);

  function retype(it) {
    if (it.type === "can") { const c = canvasOf(active()), h = c?._hits?.find(b => b.k === it.k); if (!h || h.kind !== "text") return; const v = get(it), cur = v.t ?? it.k.slice(it.k.indexOf("|") + 1); window.EDIT_BUSY = true; const nv = prompt("Change this text:", cur); window.EDIT_BUSY = false; if (nv !== null) { v.t = nv; store(); } return; }
    const el = it.el; if (el.matches(".afc")) return; el.setAttribute("contenteditable", "true"); el.spellcheck = false; el.focus();
    const done = () => { el.removeAttribute("contenteditable"); get(it).h = el.innerHTML; store(); el.removeEventListener("blur", done); }; el.addEventListener("blur", done);
  }
  function act(a) {
    if (a === "save") return save(); if (a === "help") return alert("EDIT MODE\n\nClick: select (Shift+click: add)\nDrag or arrow keys: move (Shift = 10 px)\n+ / − : bigger / smaller\nDouble-click or Retype: change the words\nColour picker: text or outline colour\nDelete or Hide: hide (faint while editing)\nR or Reset item: undo changes to the selection\nEsc: clear selection · E: leave edit mode\nCtrl+S: save edits.js, put it in js/ to keep the edits");
    if (a === "undoall") { if (confirm("Undo every edit (this browser and js/edits.js)? Save first if unsure.")) { localStorage.removeItem(KEY); for (const k in CAN) delete CAN[k]; for (const k in HTM) delete HTM[k]; save(); location.reload(); } return; }
    if (!sel.length) return;
    sel.forEach(i => { const v = get(i); if (a === "bigger") v.k = +((v.k || 1) * 1.08).toFixed(3); if (a === "smaller") v.k = +((v.k || 1) / 1.08).toFixed(3); if (a === "hide") v.hide = !v.hide; if (a === "reset") { for (const k of ["dx", "dy", "k", "col", "hide"]) delete v[k]; } });
    if (a === "text") retype(sel[0]); put();
  }
  bar.addEventListener("click", e => { const a = e.target.dataset?.a; if (a) act(a); });
  doc.getElementById("eb-col").addEventListener("input", e => { sel.forEach(i => { get(i).col = e.target.value; }); put(); });
  function save() {
    const txt = "/* Saved deck edits. Edit mode (press E) writes a new copy of this file with Ctrl+S; put it here, replacing this one. */\nwindow.EDITS = " + JSON.stringify({ canvas: CAN, html: HTM }, null, 1) + ";\n";
    const a = doc.createElement("a"); a.href = URL.createObjectURL(new Blob([txt], { type: "text/javascript" })); a.download = "edits.js"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  function toggle(on) { window.EDITING = on; bar.hidden = !on; doc.body.classList.toggle("editing", on); if (!on) { sel = []; refresh(); doc.activeElement?.blur?.(); } applyHtml(); }
  addEventListener("keydown", e => {
    if (e.target?.isContentEditable) { if (e.key === "Escape") e.target.blur(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && window.EDITING) { e.preventDefault(); save(); return; }
    if ((e.key === "e" || e.key === "E") && !e.ctrlKey && !e.metaKey && !e.altKey && new URLSearchParams(location.search).has("edit")) { e.preventDefault(); e.stopImmediatePropagation(); toggle(!window.EDITING); return; }
    if (!window.EDITING) return;
    const nud = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (nud && sel.length) { const m = e.shiftKey ? 10 : 2; sel.forEach(i => { const v = get(i); v.dx = (v.dx || 0) + nud[0] * m; v.dy = (v.dy || 0) + nud[1] * m; }); put(); e.preventDefault(); e.stopImmediatePropagation(); return; }
    const map = { "+": "bigger", "=": "bigger", "-": "smaller", "_": "smaller", Delete: "hide", Backspace: "hide", r: "reset", R: "reset", Enter: "text" };
    if (map[e.key] && sel.length) { act(map[e.key]); e.preventDefault(); e.stopImmediatePropagation(); return; }
    if (e.key === "Escape") { sel = []; refresh(); e.preventDefault(); }
  }, true);
})();
