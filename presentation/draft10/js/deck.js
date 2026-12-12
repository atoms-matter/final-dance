/* Deck engine. One click per slide; every slide builds itself.
   keys: → ← space · Home End · number+Enter jump · P presenter window · F full screen
   ?export  all slides in their final state, for the PDF      ?audit  words / bullets / fonts per slide */
(() => {
  const qs = new URLSearchParams(location.search), EXPORT = qs.has("export"), doc = document, $ = s => doc.querySelector(s);
  const stage = $("#stage"), wc = $("#world"), nav = $("#nav"), shut = $("#shut"), slides = [...doc.querySelectorAll(".slide")];
  const MODS = ["Data", "Preprocessing", "Coarse", "Fine", "Abstention", "Correction", "Edge", "Map tuning", "Results", "Backup"];
  const LONG = ["Data", "Preprocessing", "Coarse retrieval", "Fine matching", "Abstention + rescue", "Answer correction", "Edge · Jetson Orin NX", "Fine-tuning on the given map", "Results", "Backup"], BK = MODS.length;
  if (EXPORT) doc.documentElement.classList.add("export");

  // --- chrome, page numbers, word masks: generated, so slides can move freely
  slides.forEach((s, i) => {
    const m = s.dataset.mod | 0; s.mod = m;
    if (!s.classList.contains("s-title")) s.insertAdjacentHTML("afterbegin", `<div class="chrome"><span class="iflogo"><img src="assets/ideaforge_logo.png" alt="ideaForge"></span><span>${s.dataset.hud ? `<span class="hud"><img src="assets/d2_warp.png" alt=""><span class="hs">${["Prepare", "Coarse", "Fine", "Checks", "Position"].map((n, j) => `<i class="${j < (+s.dataset.step) ? "done" : j == s.dataset.step ? "on" : ""}">${n}</i>`).join("")}</span><b>${s.dataset.hud}</b></span>` : ""}<span class="pg">${String(i + 1).padStart(2, "0")}</span></span></div>`);
    s.querySelectorAll("h2, .s-title h1").forEach(h => {
      h.removeAttribute("data-r"); let k = 0;
      const wrap = (n, em) => [...n.childNodes].map(c => c.nodeType === 3 ? c.textContent.split(/([ \n]+)/).map(w => w.trim() ? `<span class="wd" style="--i:${k++}"><i${em ? ' style="color:var(--lime)"' : ""}>${w}</i></span>` : w).join("") : c.tagName === "BR" ? "<br>" : wrap(c, true)).join("");
      h.innerHTML = wrap(h, false);
    });
  });
  const steps = MODS.map((_, i) => slides.filter(s => s.mod === i + 1));
  const navHTML = cur => MODS.map((n, i) => { const g = steps[i], k = g.indexOf(slides[cur]), m = slides[cur].mod; return `<span class="${m === i + 1 ? "on" : ""}" style="--p:${m > i + 1 ? 1 : m === i + 1 ? (k + 1) / g.length : 0}">${n}</span>`; }).join("");
  nav.innerHTML = MODS.map(n => `<span>${n}</span>`).join("");
  const setNav = i => { const t = doc.createElement("div"); t.innerHTML = navHTML(i); [...t.children].forEach((c, k) => { nav.children[k].className = c.className; nav.children[k].style.setProperty("--p", c.style.getPropertyValue("--p")); }); nav.classList.toggle("off", slides[i].classList.contains("s-title")); };

  // --- 3D world
  let world = null; const need3d = slides.some(s => s.dataset.shot);
  if (need3d && !qs.has("still")) { try { world = window.World.make(wc); } catch (e) { console.warn("no WebGL: the 3D slides use still pictures", e); } }
  // no WebGL (or ?still): show the pre-rendered picture of each 3D slide instead
  if (!world && !EXPORT) slides.forEach(s => { if (!s.dataset.shot) return; const im = new Image(); im.className = "wstill"; im.src = `assets/still_${s.dataset.shot}.jpg`; im.style.zIndex = "-1"; s.style.isolation = "isolate"; s.prepend(im); });
  let scale = 1;
  function fit() {
    if (EXPORT) return;
    scale = Math.min(innerWidth / 1920, innerHeight / 1080); stage.style.transform = `translate(-50%, -50%) scale(${scale})`;
    const k = Math.min(scale * devicePixelRatio, 1.25); world?.size(Math.round(1920 * k), Math.round(1080 * k));
  }
  const place = (s, o) => s.querySelectorAll("[data-at]").forEach(e => { const p = o[e.dataset.at]; if (p) { e.style.left = p[0] + "px"; e.style.top = p[1] + "px"; } });
  const liveText = (s, o) => s.querySelectorAll("[data-live]").forEach(e => { const a = o.s.alt * 100; e.textContent = e.dataset.live === "alt" ? `${(Math.round(a / 10) * 10).toLocaleString("en")} m` : a * 1.58 >= 1000 ? (a * 1.58 / 1000).toFixed(1) + " km" : Math.round(a * 1.58 / 10) * 10 + " m"; });

  // --- canvas scenes: draw(ctx, t)
  const cv = new Map();
  slides.forEach(s => { if (!s.dataset.scene) return; const c = doc.createElement("canvas"); c.className = "sc"; c.width = c.height = 2; s.insertBefore(c, s.querySelector("h2")); cv.set(s, c); });
  function paint(s, t, k) { const c = cv.get(s), w = Math.round(1920 * k), h = Math.round(1080 * k); if (c.width !== w) { c.width = w; c.height = h; } const x = c.getContext("2d"); x.setTransform(k, 0, 0, k, 0, 0); x.clearRect(0, 0, 1920, 1080); window.EDIT_SLIDE = slides.indexOf(s); const hits = []; window.SCENE_HITS?.(hits); window.SCENES[s.dataset.scene](x, t); window.SCENE_HITS?.(null); c._hits = hits; }

  // --- pixel formations: "0:photo|...@@2.6:ground" = at 0 s form the photo, at 2.6 s lie on the ground
  const forms = s => s.fm ||= (s.dataset.form || "0:dust").split("@@").map(x => { const i = x.indexOf(":"); return [+x.slice(0, i), x.slice(i + 1)]; });
  // --- navigation
  let cur = -1, t0 = 0, pending = null, build = 0;
  let sceneFrom = 0, sceneTo = 0, sceneStarted = 0;
  const sceneDuration = 1900;
  function currentSceneTime(now) {
    const p = Math.min(Math.max((now - sceneStarted) / sceneDuration, 0), 1);
    const eased = 1 - Math.pow(1 - p, 3);
    return sceneFrom + (sceneTo - sceneFrom) * eased;
  }
  function setBuild(n) {
    const s = slides[cur]; if (!s) return;
    const max = parseInt(s.dataset.builds || "0", 10);
    build = Math.max(0, Math.min(max, n));
    if (s.classList.contains("fm-second")) {
      const target = [0, 0, 2.8, 6.5][build], now = performance.now();
      sceneFrom = s.classList.contains("active") ? currentSceneTime(now) : target;
      sceneTo = target;
      sceneStarted = now;
    }
    s.classList.remove("build-0", "build-1", "build-2", "build-3", "build-4", "build-5");
    s.classList.add("build-" + build);
  }
  function next() {
    const max = parseInt(slides[cur]?.dataset.builds || "0", 10);
    if (build < max) setBuild(build + 1); else go(cur + 1);
  }
  function previous() {
    if (build > 0) setBuild(build - 1); else go(cur - 1);
  }
  function frame(now) {
    requestAnimationFrame(frame); if (cur < 0) return; const s = slides[cur], t = (now - t0) / 1000;
    if (s.dataset.scene) {
      const sceneTime = s.classList.contains("fm-second") ? currentSceneTime(now) : Math.max(t - (parseFloat(s.dataset.sceneDelay) || 0), 0);
      paint(s, sceneTime, Math.min(Math.max(scale * devicePixelRatio, .75), 1.5));
    }
    if (world && s.dataset.shot) { const o = world.tick(); place(s, o); liveText(s, o); }
  }
  function show(i, mode, back) {
    const a = slides[cur], b = slides[i];
    slides.forEach(s => s.classList.remove("leaving", "thru", "fadein", "back"));
    if (a) { a.classList.remove("active"); a.querySelectorAll("video").forEach(v => v.pause()); if (mode !== "cut") { a.classList.add("leaving", mode); if (back) a.classList.add("back"); clearTimeout(a.tm); a.tm = setTimeout(() => a.classList.remove("leaving"), 720); } }
    cur = i; setBuild(back ? parseInt(b.dataset.builds || "0", 10) : 0); void b.offsetWidth; b.classList.add("active"); if (mode !== "cut") b.classList.add(mode); if (back) b.classList.add("back");
    t0 = performance.now() + (mode === "cut" ? 350 : 150);
    if (world) { wc.classList.add("on"); const A = a?.dataset.shot, Z = b.dataset.shot; wc.style.filter = Z === "stack" ? "brightness(1.7) contrast(1.12) saturate(1.15)" : ""; clearTimeout(show.tm); if (Z) { const jump = A && ["stack", "straight", "relief", "d3", "d7"].some(k => k === A || k === Z) && !(A === "d2" && Z === "stack"); if (jump) { wc.style.opacity = 0; show.tm = setTimeout(() => { world.shot(Z, true); wc.style.opacity = 1; }, 320); t0 += 320; } else { wc.style.opacity = 1; world.shot(Z, !A); } } }
    b.querySelectorAll("[data-count]").forEach(countUp); setNav(i); history.replaceState(null, "", "#" + (i + 1)); present();
  }
  function go(i) {
    if (pending) { clearTimeout(pending.id); const p = pending; pending = null; shut.classList.remove("go"); show(p.i, "cut"); }
    i = Math.max(0, Math.min(slides.length - 1, i)); if (i === cur) return;
    const a = slides[cur], b = slides[i], back = i < cur;
    show(i, "thru", back);
  }
  function countUp(el) {
    const v = parseFloat(el.dataset.count), d = (el.dataset.count.split(".")[1] || "").length, s = performance.now(), dl = 700;
    const f = t => { const x = Math.min(Math.max((t - s - dl) / 1500, 0), 1); el.textContent = (v * (1 - Math.pow(1 - x, 4))).toFixed(d); if (x < 1 && el.closest(".active")) requestAnimationFrame(f); else el.textContent = v.toFixed(d); };
    el.textContent = (0).toFixed(d); requestAnimationFrame(f);
  }
  // --- presenter window: notes, next slide, clock
  let pw = null, start = 0;
  function present() {
    if (!pw || pw.closed) return; const h = i => slides[i] ? (slides[i].querySelector("h1,h2")?.innerText || "").replace(/\s+/g, " ") : "End", d = pw.document;
    d.getElementById("n").textContent = `${cur + 1} / ${slides.length}`; d.getElementById("h").textContent = h(cur); d.getElementById("t").textContent = slides[cur].dataset.notes || ""; d.getElementById("x").textContent = h(cur + 1);
  }
  function key(e) {
    if (e.target?.isContentEditable || window.EDIT_BUSY) return;
    if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(e.key)) { e.preventDefault(); next(); }
    else if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(e.key)) { e.preventDefault(); previous(); }
    else if (e.key === "Home") go(0); else if (e.key === "End") go(slides.length - 1);
    else if (/^\d$/.test(e.key)) key.n = (key.n || "") + e.key;
    else if (e.key === "Enter") { if (key.n) go(key.n - 1); else next(); key.n = ""; }
    else if (e.key === "o" || e.key === "Escape") { if (e.key === "o" || !menu.hidden) toggleMenu(); }
    else if (e.key === "f") doc.documentElement.requestFullscreen?.();
    else if (e.key === "p") {
      pw = open("", "notes", "width=900,height=640"); if (!pw) return; start = Date.now();
      pw.document.body.innerHTML = `<style>body{background:#07090A;color:#EEF2EE;font:28px/1.45 Archivo;padding:30px 40px}#h{font-size:40px;font-weight:800;margin:14px 0 22px}.g{color:#8C9A98;font-size:22px}b{float:right;color:#8CC63F}</style><div class="g"><span id="n"></span><b id="c">0:00</b></div><div id="h"></div><div id="t"></div><p class="g">Next: <span id="x"></span></p>`;
      pw.onkeydown = key; setInterval(() => { if (pw && !pw.closed) { const s = (Date.now() - start) / 1000 | 0; pw.document.getElementById("c").textContent = `${s / 60 | 0}:${String(s % 60).padStart(2, "0")}`; } }, 500); present();
    }
  }
  addEventListener("keydown", key);
  // drag turns the 3D view; a plain click moves on
  let dn = null, moved = 0; addEventListener("pointerdown", e => { dn = [e.clientX, e.clientY]; moved = 0; });
  addEventListener("pointermove", e => { if (!dn) return; const dx = e.clientX - dn[0], dy = e.clientY - dn[1]; moved += Math.abs(dx) + Math.abs(dy); dn = [e.clientX, e.clientY]; if (moved > 8) world?.drag(dx, dy, true); });
  addEventListener("pointerup", () => { dn = null; world?.drag(0, 0, false); });
  const menu = doc.createElement("div"); menu.id = "menu"; menu.hidden = true; doc.body.append(menu);
  function toggleMenu() { menu.hidden = !menu.hidden; if (!menu.hidden) { menu.innerHTML = slides.map((s, i) => `<a data-i="${i}" class="${s.classList.contains("s-div") ? "d" : ""}${i === cur ? " c" : ""}"><i>${i + 1}</i>${(s.querySelector("h1,h2")?.textContent || "").trim()}</a>`).join(""); } }
  menu.addEventListener("click", e => { e.stopPropagation(); const a = e.target.closest("a"); if (a) { menu.hidden = true; go(+a.dataset.i); } });
  addEventListener("click", e => { if (moved <= 8) e.clientX > innerWidth * .25 ? next() : previous(); });
  addEventListener("hashchange", () => go((parseInt(location.hash.slice(1), 10) || 1) - 1));

  (async () => {
    await doc.fonts.ready;
    await Promise.all(["800 40px Archivo", "400 40px Archivo"].map(f => doc.fonts.load(f).catch(() => 0)));
    await Promise.all([world?.ready, window.SCENES_READY]);
    if (EXPORT) {
      world?.size(1920, 1080); if (world) { world.still("title", 9); world.still("title", 9); }
      slides.forEach((s, i) => {
        s.classList.add("active");
        if (s.dataset.scene) paint(s, 60 + parseFloat(s.dataset.still || 0), 1);
        if (s.dataset.shot && world) { const o = world.still(s.dataset.shot, parseFloat(s.dataset.t || 9)); place(s, o); liveText(s, o); const im = new Image(); im.className = "wstill"; im.src = wc.toDataURL("image/jpeg", .9); s.prepend(im); }
      });
      doc.title = "ready"; 
    } else { fit(); addEventListener("resize", fit); show((parseInt(location.hash.slice(1), 10) || 1) - 1, "fadein"); requestAnimationFrame(frame); }
    if (qs.has("audit")) { const pre = $("#audit"); pre.textContent = JSON.stringify(slides.map((s, i) => { const els = [...s.querySelectorAll("h1,h2,h3,p,li,div,span,b")].filter(e => !e.closest(".chrome,#nav") && !e.children.length && e.textContent.trim()); return [i + 1, els.reduce((a, e) => a + e.textContent.trim().split(/\s+/).length, 0), s.querySelectorAll("li").length, Math.min(...els.map(e => parseFloat(getComputedStyle(e).fontSize)))]; })); pre.hidden = false; }
  })();
})();
