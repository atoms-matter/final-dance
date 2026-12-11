// node cdp.mjs pdf <url> <out.pdf> | node cdp.mjs shots <url> <outprefix> <slide:t,...>
import { spawn } from "child_process"; import fs from "fs";
const [mode, url, out, list] = process.argv.slice(2), port = 9300 + (process.pid % 90);
const S = "/tmp/claude-1000/-home-obliviontrek-Desktop-Nadir/9a2ac247-2426-4a36-8349-34dba6e8b316/scratchpad";
const ch = spawn("/opt/vivaldi/vivaldi-bin", ["--headless=new", "--no-first-run", "--use-angle=gl", "--enable-unsafe-swiftshader", "--hide-scrollbars", "--remote-allow-origins=*", `--remote-debugging-port=${port}`, `--user-data-dir=${S}/vp${port}`, "--window-size=1920,1080", "about:blank"], { stdio: "ignore" });
const sl = ms => new Promise(r => setTimeout(r, ms));
let v; for (let i = 0; i < 60 && !v; i++) { await sl(300); try { v = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(); } catch {} }
const ws = new WebSocket(v.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
let id = 0, sid; const P = new Map(), errs = [];
ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id) P.get(d.id)?.(d.result || d.error); else if (d.method === "Runtime.exceptionThrown") errs.push(d.params.exceptionDetails.exception?.description?.slice(0, 300) || d.params.exceptionDetails.text); else if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errs.push(d.params.args.map(a => a.value || a.description).join(" ").slice(0, 300)); };
const cmd = (m, a = {}, s = sid) => new Promise(r => { P.set(++id, r); ws.send(JSON.stringify({ id, method: m, params: a, ...(s ? { sessionId: s } : {}) })); });
const ev = async e => (await cmd("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true })).result?.value;
const tid = (await cmd("Target.createTarget", { url: "about:blank" }, null)).targetId;
await sl(1500); sid = (await cmd("Target.attachToTarget", { targetId: tid, flatten: true }, null)).sessionId;
await cmd("Runtime.runIfWaitingForDebugger"); await cmd("Runtime.enable"); await cmd("Page.enable");
await cmd("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
await cmd("Page.navigate", { url });
if (mode === "pdf") {
  for (let i = 0; i < 600; i++) { await sl(500); const ti = await ev("document.title"); if (i % 20 == 0) console.log(i, ti); if (ti === "ready") break; }
  await sl(1500);
  const r = await cmd("Page.printToPDF", { preferCSSPageSize: true, printBackground: true });
  fs.writeFileSync(out, Buffer.from(r.data, "base64"));
} else {
  await sl(5000);
  for (const it of list.split(",")) { const [n, t] = it.split(":"); await ev(`location.hash="#${n}"`); await sl(+t * 1000 + 500); fs.writeFileSync(`${out}${n}.png`, Buffer.from((await cmd("Page.captureScreenshot", { format: "png" })).data, "base64")); }
}
console.log("errors:", JSON.stringify([...new Set(errs)].slice(0, 12)));
ch.kill(); process.exit(0);
