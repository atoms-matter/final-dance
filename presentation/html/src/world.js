// The deck's 3D world: the real dev2 Cartosat-3 map. Every frame is a function of time
// (shot + seconds since the slide opened), so the PDF stills and the live show agree.
// Units: 1 = 100 m. x east, z south, y up. Build: see ../README.md
import * as T from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";

const W = window.WORLD, LIME = new T.Color("#8CC63F"), BG = new T.Color("#07090A");
const cl = (x, a = 0, b = 1) => Math.min(Math.max(x, a), b);
const ss = (t, a, d) => { const x = cl((t - a) / d); return x * x * x * (x * (6 * x - 15) + 10); };
const mix = (a, b, f) => a + (b - a) * f;
const V = (x, y, z) => new T.Vector3(x, y, z);
const m3 = (a, b, f) => a.map((v, i) => mix(v, b[i], f));
const YAW = -0.8, TX = 0.79, TY = 0.633; // camera half-angle tangents from the frame's intrinsics
const DISC = [-12, -27, 50];            // an example search centre; the drone is inside it

// ---------------------------------------------------------------- terrain
const DEM = W.dem, EX = 8;
function elev(x, z) {
  const u = cl((x * 100 + DEM.half) / (2 * DEM.half) * DEM.n - .5, 0, DEM.n - 1.001), v = cl((z * 100 + DEM.half) / (2 * DEM.half) * DEM.n - .5, 0, DEM.n - 1.001);
  const i = u | 0, j = v | 0, a = u - i, b = v - j, g = (p, q) => DEM.z[q * DEM.n + p];
  const h = mix(mix(g(i, j), g(i + 1, j), a), mix(g(i, j + 1), g(i + 1, j + 1), a), b);
  const r = Math.hypot(x, z); return h / 100 * EX * cl((r - 3) / 12);
}

// ---------------------------------------------------------------- state: every animated number
const S0 = { cx: 4, cy: 2.4, cz: 4.4, tx: 0, ty: .45, tz: 0, fov: 36, sh: 0, alt: 1.07, ds: .5, tilt: 0, drone: 1, beam: 1, foot: 1, decal: 0,
  disc: 0, sweep: 0, peaks: 0, looks: 0, nadir: 0, ray: 0, off: 0, fog: 70, lum: 1.15, gm: 0, dx: 0, dz: 0, spin: 0 };
const orbit = (t, r, h, a0, w) => { const a = a0 + t * w; return { cx: Math.sin(a) * r, cz: Math.cos(a) * r, cy: h }; };
const lg = (a, b, f) => Math.exp(mix(Math.log(a), Math.log(b), f));

const SHOTS = {
  title: t => ({ ...orbit(t, 5, 2.1, .25, .045), ty: .5, sh: .22, decal: ss(t, 1.2, 1.8), fog: 24 }),
  task: t => { const f = ss(t, 1.6, 3.2); return { cx: mix(3, -12, f), cy: lg(2.2, 146, f), cz: mix(4.4, 88, f), tx: mix(0, -12, f), ty: mix(.4, 0, f), tz: mix(0, -20, f), lum: 1.4,
    sh: .22, decal: 1 - f, beam: 1 - f, ds: lg(.5, 5, f), alt: mix(1.07, 5, f), disc: ss(t, 3.6, 1.6), fog: mix(24, 260, f), foot: 1 - f }; },
  climb: t => { const f = ss(t, 1.2, 4.2), a = lg(1, 30, f); return { alt: a, cx: mix(2.6, -10, f), cy: lg(3, 100, f), cz: mix(4.6, 88, f), tx: mix(0, -14, f), tz: mix(0, -24, f), dx: mix(0, -14, f), dz: mix(0, -28, f), lum: 1.4, ty: a * .55, sh: .2, ds: lg(.5, 9, f), fog: lg(24, 260, f), decal: 0 }; },
  d1: t => ({ ...orbit(t, 6.5, 3.4, 5.6, .03), sh: .2, fog: 26, beam: .4, foot: 0, lum: .75 }),
  d2: t => ({ ...orbit(t, 4, 1.2, 4.2, .04), sh: .2, fog: 20, beam: .4, foot: 0, lum: .55, ty: .7 }),
  d3: t => ({ cx: -12, cy: 140, cz: 96, tx: -12, ty: 0, tz: -24, sh: .22, disc: 1, sweep: 1, fog: 240, drone: 0, beam: 0, foot: 0, lum: .8, spin: t }),
  d4: t => ({ ...orbit(t, 2.6, 3.4, .4, .05), ty: 0, sh: .2, decal: 1, fog: 16, lum: .65, drone: 0, beam: 0, foot: 0 }),
  d5: t => ({ ...orbit(t, 5.2, 1.3, .9, .03), sh: .2, fog: 24, tilt: .32 * Math.sin(t * .9), foot: 0, lum: .6 }),
  d6: t => ({ cx: 1, cy: 1.8, cz: 1.9, tx: 0, ty: 1.0, tz: 0, sh: .31, ds: .62, fog: 18, beam: .5, foot: 0, lum: .5 }),
  d7: t => ({ ...orbit(t, 70, 46, 5.4, .02), tz: -20, sh: .2, fog: 150, drone: 0, beam: 0, foot: 0, lum: 1.1, peaks: 1 }),
  peaks: t => { const f = ss(t, 5.2, 2.4); return { cx: mix(6, .5, f), cy: lg(44, 9, f), cz: lg(62, 6, f), tx: mix(8, 0, f), ty: mix(1, 0, f), tz: mix(-2, 0, f), sh: .16, drone: 0, beam: 0, foot: 0,
    peaks: ss(t, 1, 3) , looks: ss(t, 7, 1), fog: lg(150, 34, f), lum: 1.3 }; },
  ground: t => ({ ...orbit(t, 3.6, 2.7, .35, .02), ty: .25, sh: .2, decal: ss(t, .8, 2), fog: 20, ray: ss(t, 2.6, .8), gm: ss(t, 3.1, .6), beam: .5, tilt: .1, foot: 0 }),
  tilt: t => { const a = ss(t, 1.2, 1.6) * .36; return { cx: .25, cy: .95, cz: 4.1, tx: .12, ty: .52, tz: 0, sh: .17, tilt: a, ray: 1, gm: 1, nadir: ss(t, 3, 1), off: ss(t, 4, 1), fog: 20, foot: 0, beam: .7, decal: 0, yaw: 0 }; },
  end: t => ({ ...orbit(t, 6.5, 2.4, 3.2, .04), ty: .5, sh: .2, decal: 1, fog: 26 }),
};

// ---------------------------------------------------------------- scene
function make(canvas) {
  const R = new T.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" });
  const scene = new T.Scene(); scene.background = BG;
  const cam = new T.PerspectiveCamera(36, 16 / 9, .05, 600);
  scene.add(new T.HemisphereLight(0xffffff, 0x334422, 1.1)); const sun = new T.DirectionalLight(0xffffff, 1.3); sun.position.set(3, 6, 4); scene.add(sun);
  const comp = new EffectComposer(R, new T.WebGLRenderTarget(1920, 1080, { samples: 4, type: T.HalfFloatType }));
  comp.addPass(new RenderPass(scene, cam)); comp.addPass(new UnrealBloomPass(new T.Vector2(960, 540), .38, .5, .72)); comp.addPass(new OutputPass());

  const U = { uT: { value: 0 }, uLime: { value: V(.549, .776, .247) }, uBg: { value: V(.0275, .0353, .0392) }, uC: { value: V(0, 0, 0) }, uFog: { value: 70 }, uLum: { value: 1 }, uDisc: { value: new T.Vector4(...DISC, 0) }, uSweep: { value: new T.Vector2() },
    uFoot: { value: new T.Vector4() }, uFootX: { value: new T.Vector4() }, uPx: { value: 1 } };
  const load = []; const tex = u => new Promise(r => new T.TextureLoader().load(u, t => { t.anisotropy = 8; t.colorSpace = T.NoColorSpace; r(t); }, undefined, () => r(null)));
  const ground = (k, i) => {
    const half = W[k].half / 100, n = i ? 60 : 140, g = new T.PlaneGeometry(2 * half, 2 * half, n, n); g.rotateX(-Math.PI / 2);
    const p = g.attributes.position; for (let q = 0; q < p.count; q++) p.setY(q, elev(p.getX(q), p.getZ(q)));
    const m = new T.ShaderMaterial({ transparent: true, depthTest: false, depthWrite: false, uniforms: { ...U, uMap: { value: null }, uFirst: { value: i ? 0 : 1 } },
      vertexShader: "varying vec2 vU; varying vec3 vP; void main(){ vU=uv; vP=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }",
      fragmentShader: `varying vec2 vU; varying vec3 vP; uniform sampler2D uMap; uniform vec3 uLime,uBg,uC; uniform float uT,uFog,uLum,uFirst,uPx; uniform vec4 uDisc,uFoot,uFootX; uniform vec2 uSweep;
      void main(){ float g=texture2D(uMap,vU).r; vec3 c=mix(uBg,vec3(.60,.67,.63),pow(g,1.5)*.85)*uLum; if(g<.07) c=uBg;
        vec2 d=vP.xz-uDisc.xy; float r=length(d), a=atan(d.y,d.x);
        c*=mix(1., r<uDisc.z?1.:.28, uDisc.w);
        float dash=step(.35,fract(a*28.)); float lw=max(uPx*2.2,.02); float edge=(1.-smoothstep(lw*.6,lw,abs(r-uDisc.z)))*dash*step(a, -3.1416+6.2832*uDisc.w);
        float sw=mod(a-uSweep.x,6.28318)/6.28318; if(r<uDisc.z) c+=uLime*uSweep.y*pow(sw,10.)*.5;
        c=mix(c,uLime*1.3,edge*step(.01,uDisc.w));
        vec2 q=vP.xz-uFoot.xy; q=vec2(q.x*uFootX.x+q.y*uFootX.y,-q.x*uFootX.y+q.y*uFootX.x)/uFoot.zw; float b=max(abs(q.x),abs(q.y)); float fw=fwidth(b)*2.4;
        c=mix(c,uLime,uFootX.z*min(1.,step(b,1.)*.13+(1.-smoothstep(fw*.5,fw,abs(b-1.)))));
        float f=1.-smoothstep(uFog*.35,uFog,length(vP.xz-uC.xz)); c=mix(uBg,c,f);
        vec2 e=min(vU,1.-vU); float al=mix(smoothstep(0.,.12,min(e.x,e.y)),1.,uFirst); gl_FragColor=vec4(pow(clamp(c,0.,1.),vec3(2.2)),al); }` });
    load.push(tex(W[k].uri).then(t => { m.uniforms.uMap.value = t; }));
    const o = new T.Mesh(g, m); o.renderOrder = i - 10; scene.add(o);
  };
  ["wide", "mid", "near"].forEach(ground);

  // drone: a quadcopter with a camera underneath
  const dr = new T.Group(), dark = new T.MeshStandardMaterial({ color: 0x66716e, roughness: .5, metalness: .2 }), light = new T.MeshStandardMaterial({ color: 0x7f8b87, roughness: .6 }), glow = new T.MeshBasicMaterial({ color: LIME });
  const add = (g, m, x, y, z, ry = 0) => { const o = new T.Mesh(g, m); o.position.set(x, y, z); o.rotation.y = ry; dr.add(o); return o; };
  const body = add(new T.CapsuleGeometry(.13, .26, 6, 16), light, 0, 0, 0); body.rotation.x = Math.PI / 2; body.scale.set(1, 1, .55);
  add(new T.BoxGeometry(.11, .03, .3), dark, 0, .075, 0); add(new T.SphereGeometry(.06, 20, 14), dark, 0, -.09, .05); add(new T.CylinderGeometry(.03, .03, .03, 20), glow, 0, -.145, .05);
  const rot = [];
  for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const a = add(new T.BoxGeometry(.5, .03, .045), dark, x * .19, .02, z * .19, -Math.atan2(z, x));
    add(new T.CylinderGeometry(.035, .045, .08, 14), dark, x * .37, .05, z * .37); add(new T.SphereGeometry(.018, 10, 8), glow, x * .37, 0, z * .37);
    const ro = new T.Group(); ro.position.set(x * .37, .1, z * .37); ro.add(new T.Mesh(new T.BoxGeometry(.4, .006, .03), dark));
    const dk = new T.Mesh(new T.RingGeometry(.17, .2, 40), new T.MeshBasicMaterial({ color: 0xaab6b0, transparent: true, opacity: .28, side: 2 })); dk.rotation.x = -Math.PI / 2; ro.add(dk); dr.add(ro); rot.push(ro);
  }
  dr.traverse(o => { if (o.isMesh) { o.renderOrder = 3; o.material.transparent = true; } });
  scene.add(dr);

  // beam (4 faces) and reusable tubes
  const bg = new T.BufferGeometry(); bg.setAttribute("position", new T.BufferAttribute(new Float32Array(36), 3));
  const bm = new T.MeshBasicMaterial({ color: LIME, transparent: true, opacity: .1, side: 2, depthWrite: false, blending: T.AdditiveBlending }), beam = new T.Mesh(bg, bm); beam.frustumCulled = false; scene.add(beam);
  const tubeG = new T.CylinderGeometry(1, 1, 1, 8, 1, true); tubeG.translate(0, .5, 0); tubeG.rotateX(Math.PI / 2);
  const tube = (col, op = 1) => { const o = new T.Mesh(tubeG, new T.MeshBasicMaterial({ color: col, transparent: true, opacity: op, depthTest: false })); o.renderOrder = 5; scene.add(o);
    o.set = (a, b, px, f = 1, k = op) => { o.visible = f > .002 && k > .002; if (!o.visible) return; const e = a.clone().lerp(b, f), r = px * U.uPx.value; o.position.copy(a); o.lookAt(e); o.scale.set(r, r, Math.max(a.distanceTo(e), 1e-4)); o.material.opacity = k; }; return o; };
  const bE = [0, 1, 2, 3].map(() => tube(LIME, .7)), ray = tube(0xffffff), nad = tube(LIME), off = tube(LIME);
  const ball = col => { const o = new T.Mesh(new T.SphereGeometry(1, 20, 14), new T.MeshBasicMaterial({ color: col, depthTest: false })); o.renderOrder = 6; scene.add(o); o.set = (p, px, f) => { o.visible = f > .01; o.position.copy(p); o.scale.setScalar(px * U.uPx.value * f + 1e-5); }; return o; };
  const bG = ball(0xffffff), bP = ball(LIME);

  // thermal frame, laid by its fitted homography
  const K = W.thermal.k, tg = new T.PlaneGeometry(1, 1, K, K), tm = new T.MeshBasicMaterial({ transparent: true, depthTest: false, side: 2 }), dec = new T.Mesh(tg, tm); dec.renderOrder = 1; dec.frustumCulled = false; scene.add(dec);
  load.push(tex(W.thermal.uri).then(t => { t.colorSpace = T.SRGBColorSpace; tm.map = t; tm.needsUpdate = true; }));

  // the 20 logged token-search peaks; height shows rank
  const pk = W.peaks.map(([e, n], i) => { const one = i === 0, o = new T.Mesh(new T.CylinderGeometry(.42, .42, 1, 24).translate(0, .5, 0), new T.MeshBasicMaterial({ color: one ? LIME : 0x93a19c, transparent: true, opacity: one ? .95 : .55 }));
    o.position.set(e / 100, elev(e / 100, -n / 100), -n / 100); o.hh = one ? 13 : 7 * Math.pow(.9, i); scene.add(o); return o; });
  const lk = W.looks.slice(1).map(([e, n]) => { const o = new T.Mesh(new T.RingGeometry(.28, .36, 4).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ color: LIME, depthTest: false, transparent: true })); o.position.set(e / 100, .05, -n / 100); o.renderOrder = 4; scene.add(o); return o; });

  const out = {};
  function render(s, t) {
    cam.position.set(s.cx, s.cy, s.cz); cam.fov = s.fov; const w = R.domElement.width, h = R.domElement.height; cam.setViewOffset(w, h, -s.sh * w, 0, w, h); cam.lookAt(s.tx, s.ty, s.tz); cam.updateMatrixWorld();
    const dist = cam.position.distanceTo(V(s.tx, s.ty, s.tz)); U.uPx.value = dist * .00062; U.uT.value = t; U.uC.value.set(s.tx, 0, s.tz); U.uFog.value = s.fog; U.uLum.value = s.lum; U.uDisc.value.w = s.disc; U.uSweep.value.set(t * -1.1 % 6.28318, s.sweep);
    const Q = new T.Quaternion().setFromAxisAngle(V(0, 0, 1), s.tilt), yw = new T.Quaternion().setFromAxisAngle(V(0, 1, 0), YAW);
    const D = V(s.dx, s.alt + (s.ds < 1 ? Math.sin(t * 1.3) * .012 : 0), s.dz); dr.position.copy(D); dr.quaternion.copy(Q).multiply(yw); dr.scale.setScalar(s.ds * s.drone + 1e-5); dr.visible = s.drone > .01; rot.forEach((r, i) => r.rotation.y = t * 26 * (i % 2 ? 1 : -1));
    const eye = V(0, -.14 * s.ds, 0).applyQuaternion(Q).add(D);
    const hit = (u, v) => { const d = V(u, -1, v).applyQuaternion(yw).applyQuaternion(Q); return eye.clone().addScaledVector(d, -eye.y / Math.min(d.y, -.15)); };
    const c4 = [hit(-TX, -TY), hit(TX, -TY), hit(TX, TY), hit(-TX, TY)], pa = bg.attributes.position; c4.forEach((c, i) => { const n = c4[(i + 1) % 4]; [eye, c, n].forEach((p, j) => pa.setXYZ(i * 3 + j, p.x, p.y, p.z)); }); pa.needsUpdate = true;
    const bo = s.beam * s.drone; beam.visible = bo > .01; bm.opacity = .075 * bo; bE.forEach((e, i) => e.set(eye, c4[i], 1.4, 1, .65 * bo));
    U.uFoot.value.set(s.dx, s.dz, s.alt * TX, s.alt * TY); U.uFootX.value.set(Math.cos(YAW), -Math.sin(YAW), s.foot, 0);
    const G = hit(0, 0), Pn = V(s.dx, 0, s.dz); ray.set(eye, G, 2, s.ray); nad.set(eye, Pn, 2.6, s.nadir); off.set(G, Pn, 3.4, s.off); bG.set(G, 9, s.gm); bP.set(Pn, 11, s.nadir > .95 ? 1 : 0);
    dec.visible = s.decal > .01; if (dec.visible) { const p = tg.attributes.position, f = s.decal; W.thermal.grid.forEach(([e, n], i) => { const x = e / 100, z = -n / 100; p.setXYZ(i, mix(x * .08, x, f), mix(eye.y - .12, .004, f), mix(z * .08, z, f)); }); p.needsUpdate = true; tm.opacity = cl(f * 3); }
    pk.forEach((o, i) => { const f = cl(s.peaks * 1.9 - (19 - i) / 19 * .9); const e = f * f * (3 - 2 * f); o.visible = e > .01 && !(i && s.looks > .99); o.scale.set(mix(1, .18, s.looks), Math.max(o.hh * e * mix(1, .12, s.looks), .001), mix(1, .18, s.looks)); });
    lk.forEach((o, i) => { const f = cl(s.looks * 4 - i * .7); o.visible = f > .01; o.scale.setScalar(f); });
    comp.render();
    const pr = (k, p) => { const v = p.clone().project(cam); out[k] = [(v.x + 1) * 960, (1 - v.y) * 540]; };
    pr("G", G); pr("P", Pn); pr("drone", D); pr("top", V(0, s.alt + s.ds * .4, 0)); pr("off", G.clone().lerp(Pn, .5)); pr("p1", V(pk[0].position.x, pk[0].hh * mix(1, .12, s.looks), pk[0].position.z)); pr("disc", V(DISC[0], 0, DISC[1] - DISC[2])); pr("mid", eye.clone().lerp(Pn, .5)); pr("rmid", eye.clone().lerp(G, .45));
    out.s = s; return out;
  }
  let cur = { ...S0 }, from = null, name = null, t0 = 0;
  const at = (n, t) => ({ ...S0, ...SHOTS[n](t) });
  return {
    ready: Promise.all(load),
    size(w, h) { R.setPixelRatio(1); R.setSize(w, h, false); comp.setPixelRatio(1); comp.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); },
    shot(n) { from = name ? { ...cur } : null; name = n; t0 = performance.now(); },
    tick() { const t = (performance.now() - t0) / 1000; let s = at(name, t); if (from) { const f = ss(t, 0, 1.6); if (f < 1) for (const k in s) s[k] = mix(from[k] ?? s[k], s[k], f); else from = null; } cur = s; return render(s, t); },
    still(n, t) { return render(at(n, t), t); },
  };
}
window.World = { make };
