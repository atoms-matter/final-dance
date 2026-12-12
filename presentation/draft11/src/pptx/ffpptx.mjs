// node ffx.mjs pdf <url> <out.pdf> | node ffx.mjs shots <url> <outprefix> <slide:t,...>   (Firefox headless, WebDriver BiDi)
import { spawn } from "child_process"; import fs from "fs";
const [mode, url, out, list] = process.argv.slice(2), port = 9500 + (process.pid % 90);
const S = "/tmp/claude-1000/-home-obliviontrek-Desktop-Nadir/9a2ac247-2426-4a36-8349-34dba6e8b316/scratchpad", prof = `${S}/ffp${port}`;
fs.rmSync(prof, { recursive: true, force: true }); fs.mkdirSync(prof, { recursive: true });
fs.writeFileSync(`${prof}/user.js`, 'user_pref("webgl.force-enabled", true);\nuser_pref("gfx.webrender.software", true);\nuser_pref("layout.css.devPixelsPerPx", "1.0");\n');
const ch = spawn("/usr/bin/firefox", ["--headless", "--no-remote", "--profile", prof, `--remote-debugging-port=${port}`, "--width=1920", "--height=1080"], { stdio: ["ignore", "ignore", fs.openSync(`${S}/fflog.txt`, "w")] });
const sl = ms => new Promise(r => setTimeout(r, ms));
let ws; for (let i = 0; i < 80 && !ws; i++) { await sl(400); try { const w = new WebSocket(`ws://127.0.0.1:${port}/session`); await new Promise((r, j) => { w.onopen = r; w.onerror = j; }); ws = w; } catch {} }
let id = 0; const P = new Map(), errs = [];
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && P.has(d.id)) P.get(d.id)(d); else if (d.method === "log.entryAdded" && d.params.level === "error") errs.push((d.params.text || "").slice(0, 300)); };
const cmd = (method, params = {}) => new Promise(r => { P.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
await cmd("session.new", { capabilities: {} }); await cmd("session.subscribe", { events: ["log.entryAdded"] });
const ctx = (await cmd("browsingContext.create", { type: "tab" })).result.context;
await cmd("browsingContext.setViewport", { context: ctx, viewport: { width: 1920, height: 1080 }, devicePixelRatio: 1 });
const ev = async e => (await cmd("script.evaluate", { expression: e, target: { context: ctx }, awaitPromise: true })).result?.result?.value;
await cmd("browsingContext.navigate", { context: ctx, url, wait: "complete" });
if (mode === "pptx") {
  const waitReady = async () => { for (let i = 0; i < 600; i++) { await sl(500); if (await ev("document.title") === "ready") break; } await sl(2000); };
  for (const [q, tag] of [["data", "data"], ["notext", "fg"], ["notext,noimg", "bg"]]) {
    await cmd("browsingContext.navigate", { context: ctx, url: url + "&pptx=" + q, wait: "complete" }); await waitReady();
    const data = JSON.parse(await ev("window.PPTX_COLLECT()"));
    if (tag === "data") { fs.writeFileSync(out + "/data.json", JSON.stringify(data)); console.log("slides", data.length); continue; }
    const r = await cmd("browsingContext.print", { context: ctx, background: true, page: { width: 50.8, height: 28.575 }, margin: { top: 0, bottom: 0, left: 0, right: 0 }, shrinkToFit: false });
    fs.writeFileSync(`${out}/${tag}.pdf`, Buffer.from(r.result.data, "base64"));
    console.log("shots", tag);
  }
} else if (mode === "pdf") {
  for (let i = 0; i < 600; i++) { await sl(500); const ti = await ev("document.title"); if (i % 20 == 0) console.log(i, ti); if (ti === "ready") break; }
  await sl(1500);
  const r = await cmd("browsingContext.print", { context: ctx, background: true, page: { width: 50.8, height: 28.575 }, margin: { top: 0, bottom: 0, left: 0, right: 0 }, shrinkToFit: false });
  fs.writeFileSync(out, Buffer.from(r.result.data, "base64"));
} else {
  await sl(5000); let L = null, T = 0;
  for (const it of list.split(",")) { const [n, t] = it.split(":"); if (L !== n) { await ev(`location.hash="#${n}"`); L = n; T = 0; } await sl((+t - T) * 1000 + 300); T = +t; const r = await cmd("browsingContext.captureScreenshot", { context: ctx }); fs.writeFileSync(`${out}${n}_${t}.png`, Buffer.from(r.result.data, "base64")); }
}
console.log("errors:", JSON.stringify([...new Set(errs)].slice(0, 12)));
await cmd("session.end"); ch.kill(); process.exit(0);
