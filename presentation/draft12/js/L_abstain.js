/* "Abstention & Rescue" flowchart (slide 8). Draft 9: builds itself, one part every 1.9 s; → shows the rest at once, then moves on.
   At the first / last step the arrow keys fall through to the deck, so slides still move on.
   Look follows the PaperBanana (NeurIPS) diagram guide: tinted zones for stages, rounded boxes, elbow connectors,
   dashed = optional path, one colour per meaning (lime answer path, amber rescue, grey fallback), bold labels + regular detail. */
(() => {
  const root = document.querySelector(".afc"); if (!root) return;
  const W = 1700, H = 730, EXPORT = document.documentElement.classList.contains("export");
  const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const h = (tag, a = {}, kids = "") => `<${tag} ${Object.entries(a).map(([k, v]) => `${k}="${v}"`).join(" ")}>${kids}</${tag}>`;

  // nodes: x, y, w, h, title, detail, flags (dash = optional path, rs = rescue, ac = answer path)
  const N = {
    c:    [10, 0, 290, 66, "Coarse candidates", "30 places from the list"],
    last: [350, 0, 290, 66, "Coarse consensus", "z ≥ 6.1"],
    prov: [690, 0, 300, 66, "Provisional answer", "sent early", "dash soft"],
    n1:   [20, 146, 270, 86, "Top 9", "top 5 + 4 looks"],
    n2:   [340, 146, 270, 86, "Two-pass", "tight re-crop"],
    n3:   [660, 146, 270, 86, "z-rescue", "z ≥ 5.0, 20 inliers", "dash rs"],
    n4:   [980, 146, 270, 86, "List 10–30", "218 (<1 km) · 145 (≥1 km)"],
    acc:  [1330, 342, 340, 64, "Candidate accepted", "", "ac"],
    veto: [1330, 444, 340, 66, "Final ambiguity veto", "rival > 8σ, ≥ 0.5× inliers"],
    ver:  [1330, 546, 340, 64, "Verified fine match", "", "ac"],
    sup:  [1330, 648, 340, 72, "Deadline supervisor", "sends the latest answer by 28.5 s", "ac fin"],
    late: [0, 558, 320, 76, "Late z-rescue", "z ≥ 4.5, 12 inliers", "dash rs"],
    no:   [0, 668, 320, 52, "No fine match", "", "dash"],
  };
  const M = [["Map crop", "≤ 1200 px"], ["LoFTR windows", "640 × 480"], ["RANSAC", "per window"], ["Geometry gates", "shape, scale, turn"], ["Inlier bar", "218 <1 km · 145 ≥1 km"]];
  // edges: points, label, label x, label y, dashed, rescue colour, line-hops [x, y]
  const E = {
    "c-last": [[[300, 33], [350, 33]]], "last-prov": [[[640, 33], [690, 33]], "yes", 652, 22],
    "c-n1": [[[250, 66], [250, 146]]],
    "n1-n2": [[[290, 189], [340, 189]]], "n2-n3": [[[610, 189], [660, 189]], "", 0, 0, 1, 1], "n3-n4": [[[930, 189], [980, 189]], "", 0, 0, 1],
    "n1-sh": [[[155, 232], [155, 282]]], "n2-sh": [[[475, 232], [475, 282]]], "n4-sh": [[[1115, 232], [1115, 282]]],
    "sh-n3": [[[795, 282], [795, 232]], "stored fits", 808, 266, 1, 1],
    "sh-acc": [[[1250, 374], [1330, 374]], "pass", 1274, 362],
    "sh-late": [[[60, 454], [60, 558]], "none pass", 76, 520, 1, 1],
    "acc-veto": [[[1500, 406], [1500, 444]]], "veto-ver": [[[1500, 508], [1500, 546]]], "ver-sup": [[[1500, 610], [1500, 648]]],
    "veto-late": [[[1330, 490], [200, 490], [200, 558]], "vetoed", 700, 480, 1, 1],
    "late-ver": [[[320, 596], [1330, 596]], "yes, own veto", 700, 586, 0, 1],
    "late-no": [[[160, 634], [160, 668]], "no", 172, 656, 1],
    "no-sup": [[[320, 694], [1330, 694]], "no match", 700, 684, 1],
    "n3-ver": [[[795, 146], [795, 84], [1312, 84], [1312, 560], [1330, 560]], "yes, own veto", 1010, 74, 0, 1, [[1312, 374], [1312, 490]]],
    "prov-sup": [[[990, 33], [1695, 33], [1695, 684], [1670, 684]], "dropped if an ambiguity veto occurs", 1010, 22, 1],
  };

  // one → press per entry; ids are the parts that appear
  const STEPS = [
    "c lg",                                   // thirty places to judge
    "last c-last prov last-prov",             // strong coarse place goes out early
    "fz n1 c-n1",                             // step 1: the top places
    "sh n1-sh",                               // the same test for every candidate
    "acc sh-acc",                             // pass, accepted
    "veto acc-veto",                          // is the ground repeating?
    "ver veto-ver sup ver-sup",               // verified, we answer
    "n2 n1-n2 n2-sh",                         // step 2: near miss, second chance
    "n3 n2-n3 sh-n3 n3-ver",                  // step 3: edge search rescue
    "n4 n3-n4 n4-sh",                         // step 4: rest of the list
    "late sh-late no late-no no-sup late-ver",// nothing passes
    "veto-late prov-sup imp",                 // a veto beats everything
  ];
  const when = {}; STEPS.forEach((s, i) => s.split(" ").forEach(id => when[id] = i));
  const last = STEPS.length - 1;

  const defs = h("defs", {}, [["ah", "#586769"], ["ahl", "#486B19"], ["aha", "#805D0A"]].map(([i, c]) => h("marker", { id: i, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 8, markerHeight: 8, orient: "auto-start-reverse" }, h("path", { d: "M0 0 L10 5 L0 10 z", fill: c }))).join(""));
  function box(id, [x, y, w, ht, t, s, f = ""]) {
    const fl = f.split(" "), cls = ["nd", ...fl.map(k => ({ dash: "dsh", soft: "soft", rs: "rs", ac: "ac", fin: "fin" })[k])].join(" ");
    return h("g", { class: cls, "data-id": id },
      h("rect", { x, y, width: w, height: ht, rx: 9 }) + h("text", { class: "nt", x: x + w / 2, y: s ? y + ht / 2 - 3 : y + ht / 2 + 10, "font-size": 30 }, esc(t)) + (s ? h("text", { class: "ns", x: x + w / 2, y: y + ht / 2 + 25, "font-size": 22 }, esc(s)) : ""));
  }
  function path(p, hops = []) {   // elbow connector; a small hop where it crosses another line
    let d = `M${p[0].join(" ")}`;
    for (let i = 1; i < p.length; i++) {
      const [x0, y0] = p[i - 1], [x1, y1] = p[i];
      if (x0 === x1) { const dir = Math.sign(y1 - y0); hops.filter(([hx, hy]) => hx === x0 && (hy - y0) * (hy - y1) < 0).sort((a, b) => dir * (a[1] - b[1])).forEach(([, hy]) => d += ` L${x0} ${hy - 8 * dir} A8 8 0 0 ${dir > 0 ? 1 : 0} ${x0} ${hy + 8 * dir}`); }
      d += ` L${x1} ${y1}`;
    }
    return d;
  }
  function edge(id, [p, lab, lx, ly, dashed, rs, hops]) {
    const c = (dashed ? " dsh" : "") + (rs ? " rs" : "");
    return h("path", { class: "ed" + c, "data-id": id, d: path(p, hops) }) + (lab ? h("text", { class: "el" + (rs ? " rs" : ""), "data-id": id, x: lx, y: ly, "font-size": 22 }, esc(lab)) : "");
  }
  const zone = (id, x, y, w, ht, label, lx, anchor, extra = "") => h("g", { class: "nd big zone " + extra, "data-id": id }, h("rect", { x, y, width: w, height: ht, rx: 14 }) + h("text", { class: "cap", x: lx, y: y + 28, style: "text-anchor:" + anchor }, label));
  function chart() {
    let s = defs;
    s += zone("fz", 0, 100, 1270, 370, "Fine stage · abstention ladder", 1246, "end", "z1");
    s += zone("sh", 10, 282, 1250, 172, "Shared test · every candidate crop", 30, "start", "z2");
    // inner boxes live in their own group so they appear with the shared-test zone
    let inner = M.map(([t, u], i) => { const x = 20 + i * 254; return h("g", { class: "nd in", "data-id": "sh" }, h("rect", { x, y: 332, width: 214, height: 84, rx: 8 }) + h("text", { class: "nt", x: x + 107, y: 368, "font-size": 25 }, esc(t)) + h("text", { class: "ns", x: x + 107, y: 398, "font-size": i === 4 ? 18 : 21 }, esc(u))); }).join("");
    inner += [0, 1, 2, 3].map(i => h("path", { class: "ed ia", "data-id": "sh", d: `M${20 + i * 254 + 214} 374 L${20 + (i + 1) * 254} 374` })).join("");
    for (const [id, e] of Object.entries(E)) s += edge(id, e);
    s += inner;
    for (const [id, n] of Object.entries(N)) s += box(id, n);
    // legend: one colour per meaning
    s += h("g", { class: "lg", "data-id": "lg" }, [["#486B19", "answer path", 0], ["#805D0A", "rescue", 0], ["#475051", "no match, fallback", 1]].map(([c, t, d], i) => h("path", { d: `M1330 ${160 + i * 40} H1380`, stroke: c, "stroke-width": 4, "stroke-dasharray": d ? "9 7" : "0", fill: "none" }) + h("text", { x: 1398, y: 168 + i * 40, "font-size": 22 }, t)).join("") + h("text", { x: 1330, y: 124, class: "cap", style: "text-anchor:start" }, "Key"));
    // compact impact proof strip below flowchart
    const imp = [
      [0, 560, "Ambiguity veto:", "98 → 13 wrong on truth-removed (+1,717 pts)", "#486B19"],
      [584, 540, "Rescues:", "21 real frames saved (14 z-rescue · 7 two-pass)", "#805D0A"],
      [1148, 522, "dev1 + dev2:", "0 wrong answers across 1,000 flights", "#486B19"],
    ];
    s += h("g", { "data-id": "imp" }, imp.map(([x, w, k, v, col]) =>
      h("rect", { x, y: 744, width: w, height: 48, rx: 8, fill: "rgba(247,249,249,.72)", stroke: "#3F5226", "stroke-width": 1.5 }) +
      h("text", { x: x + 16, y: 774, "font-size": 18, style: `text-anchor:start;fill:${col};font-weight:700` }, esc(k)) +
      h("text", { x: x + 16 + k.length * 10.2 + 8, y: 774, "font-size": 18, style: "text-anchor:start;fill:#090C09;font-weight:400" }, esc(v))
    ).join(""));
    return s;
  }
  root.innerHTML = `<svg class="afc-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">${chart()}</svg>`;
  const svg = root.querySelector("svg");
  let step = EXPORT ? last : 0;
  function draw() { svg.querySelectorAll("[data-id]").forEach(el => { const w = when[el.dataset.id]; el.classList.toggle("hid", w > step); el.classList.toggle("hot", w === step); }); }

  const slide = root.closest(".slide"), live = () => slide.classList.contains("active");
  const FWD = ["ArrowRight", "ArrowDown", "PageDown", " ", "Enter"], BACK = ["ArrowLeft", "ArrowUp", "PageUp", "Backspace"];
  // draft 9: the chart builds itself (one part every STEP_MS); → while it builds shows it all, → again moves on
  const STEP_MS = 1900; let timer = null;
  const stop = () => { clearInterval(timer); timer = null; };
  const play = () => { stop(); timer = setInterval(() => { if (!live() || step >= last) return stop(); step++; draw(); }, STEP_MS); };
  const finish = () => { if (step >= last) return false; stop(); step = last; draw(); return true; };
  addEventListener("keydown", e => { if (!live() || e.ctrlKey || e.metaKey || e.altKey || e.target?.isContentEditable || window.EDITING) return; if (FWD.includes(e.key) && finish()) { e.preventDefault(); e.stopImmediatePropagation(); } else if (BACK.includes(e.key)) stop(); }, true);
  addEventListener("click", e => { if (live() && !window.EDITING && e.clientX > innerWidth * .25 && finish()) e.stopImmediatePropagation(); }, true);
  let was = false; new MutationObserver(() => { const on = live(); if (on && !was) { stop(); step = (EXPORT || slide.classList.contains("back")) ? last : 0; draw(); if (step < last) setTimeout(() => live() && step === 0 && play(), 700); } if (!on && was) stop(); was = on; }).observe(slide, { attributes: true, attributeFilter: ["class"] });
  draw();
})();
