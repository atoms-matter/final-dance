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
  disc: 0, sweep: 0, peaks: 0, looks: 0, nadir: 0, ray: 0, off: 0, fog: 70, lum: 1.15, gm: 0, dx: 0, dz: 0, relief: 0, layers: 0, hov: 0, threads: 0, pa: 1, flights: 0, wt: 0, wo: 0, spin: 0 };
const orbit = (t, r, h, a0, w) => { const a = a0 + t * w; return { cx: Math.sin(a) * r, cz: Math.cos(a) * r, cy: h }; };
const lg = (a, b, f) => Math.exp(mix(Math.log(a), Math.log(b), f));

const AMB = (a0, r, h, tz = 0, x = {}) => t => ({ ...orbit(t, r, h, a0, .012), tz, drone: 0, beam: 0, foot: 0, lum: .17, fog: r * 4, ...x });
const SHOTS = {
  open: t => ({ ...orbit(t, 7.5, 2.2, .2, .03), ty: .9, drone: 0, beam: 0, foot: 0, lum: .5 * ss(t, 1, 3), fog: 24 }),
  photo: t => ({ ...orbit(t, 9, 3, .4, .02), ty: .9, drone: 0, beam: 0, foot: 0, lum: .16, fog: 24 }),
  find: t => ({ cx: -8, cy: 150, cz: 36, tx: -8, ty: 0, tz: -16, sh: .12, drone: 0, beam: 0, foot: 0, lum: 1.5, fog: 400 }),
  reveal: t => { const f = ss(t, .3, 4); return { cx: mix(-8, 1.1, f), cy: lg(150, 3.1, f), cz: mix(36, 2.6, f), tx: mix(-8, 0, f), tz: mix(-16, 0, f), ty: 0, sh: .17, drone: 0, beam: 0, foot: 0, lum: 1.2, fog: lg(400, 16, f) }; },
  stack: t => { const f = ss(t, .8, 3); return { ...orbit(0, mix(60, 124, f), mix(48, 66, f), .62, 0), ty: 23 * f, sh: .29, layers: f, drone: 0, beam: 0, foot: 0, lum: mix(1, .22, f), fog: mix(150, 190, f) }; },
  meet: t => ({ ...orbit(t, 4.6, 2.6, .5, .03), ty: .5, sh: .2, decal: ss(t, 1.2, 1.8), fog: 20 }),
  straight: t => ({ ...orbit(0, 9, 3, .4, 0), drone: 0, beam: 0, foot: 0, lum: 0, fog: .02, wt: t, wo: 1 }),
  relief: t => { const f = ss(t, 1.4, 3), g = ss(t, 5.5, 3); return { ...orbit(t, lg(36, 13, g), lg(22, 4.6, g), .5, .02), ty: mix(.5, 2.5, g), sh: .17, relief: f, drone: 0, beam: 0, foot: 0, lum: mix(1.2, .5, f), fog: mix(120, 60, g) }; },
  lock: t => { const f = ss(t, 5.2, 1.8); return { ...orbit(t, mix(4.6, 3.4, f), mix(2.3, 2.6, f), .45, .02), ty: mix(.55, .1, f), sh: .2, decal: 1, hov: 1 - f, threads: ss(t, 1.2, 3) * (1 - .75 * f), drone: 0, beam: 0, foot: 0, fog: 18 }; },
  flights: t => ({ cx: mix(60, 44, ss(t, 0, 9)), cy: mix(60, 40, ss(t, 0, 9)), cz: mix(40, 22, ss(t, 0, 9)), tx: -10, ty: 6, tz: -48, sh: .1, drone: 0, beam: 0, foot: 0, lum: .8, fog: 260, flights: ss(t, .8, 4) }),
  replay: t => { // the whole method in one take
    if (t < 4) { const f = ss(t, .2, 1.4); return { ...orbit(t, 5.2, 2.2, .5, .02), ty: .5, sh: .19, decal: ss(t, .6, 1.4), fog: 24 }; }
    if (t < 9.5) { const f = ss(t, 4, 2), g = ss(t, 5.6, 1.8); return { ...orbit(t, lg(5.2, 15, f), lg(2.2, 6, f), .5, .02), ty: mix(.5, 2.2, f), sh: .19, decal: 1 - f, relief: g, drone: 1 - f, beam: 1 - f, foot: 1 - f, lum: mix(1.15, .6, f), fog: lg(24, 110, f) }; }
    if (t < 15) { const f = ss(t, 9.5, 2), k = ss(t, 13, 1.2); return { ...orbit(t, lg(15, 4.6, f), lg(6, 2.4, f), .5, .02), ty: mix(2.2, .5, f), sh: .22, relief: 1 - f, decal: f, hov: 1 - k, threads: ss(t, 11, 1.6) * (1 - k), drone: 0, beam: 0, foot: 0, lum: mix(.6, 1.15, f), fog: lg(110, 18, f) }; }
    const f = ss(t, 15, 1.8), a = ss(t, 16, 1) * .3; return { cx: mix(2, .25, f), cy: mix(2.4, 1, f), cz: mix(3.7, 4.2, f), tx: .1, ty: .5, tz: 0, sh: mix(.22, .17, f), decal: 1 - f, hov: 0, tilt: a, ray: ss(t, 16, .8), gm: ss(t, 16.6, .4), nadir: ss(t, 17.4, .8), off: ss(t, 18, .8), drone: f, beam: f * .7, foot: 0, fog: 20 }; },
  a0: AMB(.3, 30, 20, -10), a1: AMB(1.1, 24, 16, -6), a2: AMB(4.4, 10, 5), a3: AMB(2.2, 46, 34, -16), a4: AMB(.4, 4.5, 3.2), a5: AMB(1.2, 7, 3), a6: AMB(3.4, 14, 9, -3), a7: AMB(5.2, 50, 30, -20),
  title: t => ({ ...orbit(t, 5, 2.1, .25, .045), ty: .5, sh: .22, decal: ss(t, 1.2, 1.8), fog: 24, foot: 0 }),
  task: t => { const f = ss(t, 1.6, 3.2); return { cx: mix(3, -12, f), cy: lg(2.2, 146, f), cz: mix(4.4, 88, f), tx: mix(0, -12, f), ty: mix(.4, 0, f), tz: mix(0, -20, f), lum: 1.4,
    sh: .22, decal: 1 - f, beam: 1 - f, ds: lg(.5, 5, f), alt: mix(1.07, 5, f), disc: ss(t, 3.6, 1.6), fog: mix(24, 260, f), foot: 1 - f }; },
  climb: t => { const f = ss(t, 1.2, 4.2), a = lg(1, 30, f); return { alt: a, cx: mix(2.6, -10, f), cy: lg(3, 100, f), cz: mix(4.6, 88, f), tx: mix(0, -14, f), tz: mix(0, -24, f), dx: mix(0, -14, f), dz: mix(0, -28, f), lum: 1.4, ty: a * .55, sh: .2, ds: lg(.5, 9, f), fog: lg(24, 260, f), decal: 0 }; },
  d1: t => ({ ...orbit(t, 6.5, 3.4, 5.6, .03), sh: .2, fog: 26, beam: .4, foot: 0, lum: .75 }),
  d2: t => ({ ...orbit(t, 46, 40, .62, .02), sh: .2, drone: 0, beam: 0, foot: 0, lum: 1, fog: 150 }),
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
    const half = W[k].half / 100, n = [60, 140, 60, 60][i], g = new T.PlaneGeometry(2 * half, 2 * half, n, n); g.rotateX(-Math.PI / 2);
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
    const o = new T.Mesh(g, m); o.renderOrder = i - 20; scene.add(o);
  };
  ["far", "wide", "mid", "near"].forEach(ground);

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

  // The fitted frame has transparent padding. Use the hull of its valid pixels.
  const { hull, qw, qh } = W.match;
  const bg = new T.BufferGeometry(); bg.setAttribute("position", new T.BufferAttribute(new Float32Array(hull.length * 9), 3));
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
  // Sample the same triangles and UVs used by the thermal mesh.
  const hullSamples = hull.map(([u, v]) => {
    const x = (u + .5) / qw * K, y = (v + .5) / qh * K;
    const col = Math.floor(x), row = Math.floor(y);
    const dx = x - col, dy = y - row, topLeft = row * (K + 1) + col;
    const bottomLeft = topLeft + K + 1;
    return dx + dy <= 1
      ? [[topLeft, 1 - dx - dy], [topLeft + 1, dx], [bottomLeft, dy]]
      : [[topLeft + 1, 1 - dy], [bottomLeft, 1 - dx], [bottomLeft + 1, dx + dy - 1]];
  });
  // The rectified photo is rotated in texture space. Its four tips are the
  // left, top, right and bottom extrema of the visible footprint.
  const rayTips = [[0, -1], [1, -1], [0, 1], [1, 1]].map(([axis, sign]) =>
    hull.reduce((best, point, i) => sign * (point[axis] - hull[best][axis]) > 0 ? i : best, 0));
  const edgeGeo = new T.BufferGeometry();
  edgeGeo.setAttribute("position", new T.BufferAttribute(new Float32Array(hull.length * 3), 3));
  const edgeMat = new T.LineBasicMaterial({ color: LIME, transparent: true, opacity: 0, depthTest: false, depthWrite: false });
  const frameEdge = new T.LineLoop(edgeGeo, edgeMat);
  frameEdge.renderOrder = 5; frameEdge.frustumCulled = false; scene.add(frameEdge);

  // the 20 logged token-search peaks; height shows rank
  const pk = W.peaks.map(([e, n], i) => { const one = i === 0, o = new T.Mesh(new T.CylinderGeometry(.42, .42, 1, 24).translate(0, .5, 0), new T.MeshBasicMaterial({ color: one ? LIME : 0x93a19c, transparent: true, opacity: one ? .95 : .55 }));
    o.position.set(e / 100, elev(e / 100, -n / 100), -n / 100); o.hh = one ? 13 : 7 * Math.pow(.9, i); scene.add(o); return o; });
  const lk = W.looks.slice(1).map(([e, n]) => { const o = new T.Mesh(new T.RingGeometry(.28, .36, 4).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ color: LIME, depthTest: false, transparent: true })); o.position.set(e / 100, .05, -n / 100); o.renderOrder = 4; scene.add(o); return o; });

  // ---------------------------------------------------------------- the photo's 81,920 pixels
  const N = 320 * 256, b2 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)), HC = b2(W.pix.col), GR = new Float32Array(b2(W.pix.ground).buffer);
  const pg = new T.BufferGeometry(), A = { a: new Float32Array(N * 4), b: new Float32Array(N * 4), ca: new Float32Array(N * 3), cb: new Float32Array(N * 3), sd: new Float32Array(N * 2) };
  let sv = 7; const rnd = () => (sv = (sv * 16807) % 2147483647) / 2147483647; const R1 = Float32Array.from({ length: N * 3 }, rnd); for (let i = 0; i < N; i++) { A.sd[i * 2] = rnd(); A.sd[i * 2 + 1] = rnd(); }
  // a point is x, y, z, size. size > 0: screen pixels (z ignored). size < 0: world, |size| in units
  pg.setAttribute("position", new T.BufferAttribute(new Float32Array(N * 3), 3)); for (const [k, n] of [["a", 4], ["b", 4], ["ca", 3], ["cb", 3], ["sd", 2]]) pg.setAttribute(k, new T.BufferAttribute(A[k], n));
  const PU = { uM: { value: 1 }, uT: { value: 0 }, uH: { value: 1080 }, uO: { value: 1 }, uFl: { value: 1 } };
  const pm = new T.ShaderMaterial({ uniforms: PU, transparent: true, depthTest: false, depthWrite: false,
    vertexShader: `attribute vec4 a,b; attribute vec3 ca,cb; attribute vec2 sd; uniform float uM,uT,uH,uFl; varying vec3 vC; varying float vA;
      vec3 pr(vec4 q){ if(q.w>0.) return vec3(q.x/960.-1., 1.-q.y/540., q.w*uH/1080.); vec4 c=projectionMatrix*modelViewMatrix*vec4(q.xyz,1.); float w=max(c.w,.02); return vec3(c.xy/w, c.w<.05?0.:-q.w*projectionMatrix[1][1]*uH*.5/w); }
      void main(){ float m=clamp(uM*1.7-sd.x*.7,0.,1.); m=m*m*m*(m*(6.*m-15.)+10.); vec3 A=pr(a),B=pr(b); float k=sin(3.14159*m); vec2 p=mix(A.xy,B.xy,m);
        float an=sd.y*6.283+m*4.; p+=k*(.05+.16*sd.x)*vec2(cos(an),sin(an)*1.6); p+=uFl*.0005*vec2(sin(uT*1.3+sd.x*40.),cos(uT*1.1+sd.y*40.));
        gl_Position=vec4(p,0.,1.); gl_PointSize=clamp(mix(A.z,B.z,m)+k*.8,0.,60.); vC=mix(ca,cb,m); vA=gl_PointSize<.6?gl_PointSize/.6:1.; if(gl_PointSize<.6) gl_PointSize=.6; }`,
    fragmentShader: "varying vec3 vC; varying float vA; uniform float uO; void main(){ gl_FragColor=vec4(pow(vC,vec3(2.2)),vA*uO); }" });
  const pts = new T.Points(pg, pm); pts.frustumCulled = false; pts.visible = false; pts.renderOrder = 7; scene.add(pts);
  const LM = [.549, .776, .247], heat = (c, i, k = 1) => { for (let j = 0; j < 3; j++) c[i * 3 + j] = HC[i * 3 + j] / 255 * k; }, flat = (c, i, v) => { c[i * 3] = v[0]; c[i * 3 + 1] = v[1]; c[i * 3 + 2] = v[2]; };
  function sample(draw) { const c = document.createElement("canvas"); c.width = 960; c.height = 540; const x = c.getContext("2d", { willReadFrequently: true }); x.scale(.5, .5); x.fillStyle = "#fff"; draw(x); const d = x.getImageData(0, 0, 960, 540).data, o = []; for (let i = 0; i < 518400; i++) if (d[i * 4 + 3] > 120) o.push(i); return o; }
  const FORMS = {
    photo: (q, c, cx = 960, cy = 540, h = 800) => { const u = h / 256; for (let i = 0; i < N; i++) { q.set([cx + (i % 320 - 159.5) * u, cy + ((i / 320 | 0) - 127.5) * u, 0, u + .6], i * 4); heat(c, i); } },
    ground: (q, c) => { for (let i = 0; i < N; i++) { q.set([GR[i * 2] / 100, .006, -GR[i * 2 + 1] / 100, -.0105], i * 4); heat(c, i); } },
    swarm: (q, c) => { for (let i = 0; i < N; i++) { const r = Math.pow(R1[i * 3], .5) * 13 + .5, a = R1[i * 3 + 1] * 6.283; q.set([Math.sin(a) * r, R1[i * 3 + 2] * 5 - .4, Math.cos(a) * r, -.011], i * 4); heat(c, i); } },
    dust: (q, c) => { for (let i = 0; i < N; i++) { const on = i % 22 === 0; q.set([(R1[i * 3] * 1.1 - .05) * 1920, (R1[i * 3 + 1] * 1.1 - .05) * 1080, 0, on ? 1.6 : .04], i * 4); heat(c, i, .55); } },
    disc: (q, c) => { for (let i = 0; i < N; i++) { const r = Math.sqrt(R1[i * 3]) * DISC[2], a = R1[i * 3 + 1] * 6.283; q.set([DISC[0] + Math.sin(a) * r, .3, DISC[1] + Math.cos(a) * r, -.11], i * 4); heat(c, i, .9); } },
    gone: (q, c) => { for (let i = 0; i < N; i++) { const a = R1[i * 3] * 6.283, r = 1200 + R1[i * 3 + 1] * 900; q.set([960 + Math.cos(a) * r, 540 + Math.sin(a) * r, 0, 1], i * 4); heat(c, i); } },
    flights: (q, c) => { const n = W.fl.length; for (let i = 0; i < N; i++) { const [e, nn, al] = W.fl[i % n], k = (i / n | 0) / (N / n), hd = k > .86; q.set([e / 100 + (hd ? (R1[i * 3] - .5) * .5 : 0), hd ? al / 100 + (R1[i * 3 + 1] - .5) * .5 : al / 100 * k / .86, -nn / 100 + (hd ? (R1[i * 3 + 2] - .5) * .5 : 0), hd ? -.09 : -.04], i * 4); hd ? heat(c, i, 1.1) : flat(c, i, LM.map(v => v * (.25 + .6 * k))); } },
    text: (q, c, str, cx, cy, sz, col = "heat", st = "85") => { const o = sample(x => { x.font = `800 ${sz}px Archivo`; x.fontStretch = "semi-condensed"; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(str, +cx, +cy); }), s = Math.max(1.7, Math.sqrt(o.length * 4 / N) * 1.6);
      for (let i = 0; i < N; i++) { const k = o[(i * 48271 + (R1[i * 3] * 97 | 0)) % o.length]; q.set([(k % 960) * 2 + R1[i * 3 + 1] * 2, (k / 960 | 0) * 2 + R1[i * 3 + 2] * 2, 0, s], i * 4); if (col === "heat") { const j = (k / 960 | 0) * 2, w = Math.max(0, Math.min(N - 1, ((j - cy + sz * .5) / sz * 255 | 0) * 320 + (k % 960) / 3 | 0)); heat(c, i, 1); const l = .35 * HC[w * 3] / 255; c[i * 3] = Math.min(1, c[i * 3] + .25 + l); c[i * 3 + 1] += .12; } else flat(c, i, col === "lime" ? LM.map(v => v * (.75 + .35 * R1[i * 3])) : [.93, .95, .93].map(v => v * (.8 + .2 * R1[i * 3]))); } },
    // bars: list of x,y,w,h,colour on the 1920 x 1080 stage; pixels are shared out by area
    bars: (q, c, list) => { const B = list.split(";").map(b => b.split(",")), ar = B.map(b => b[2] * b[3]), tot = ar.reduce((x, y) => x + y, 0); let i = 0; B.forEach((b, k) => { const n = k === B.length - 1 ? N - i : Math.round(N * ar[k] / tot), [x, y, w, h] = b.map(Number), cols = Math.max(1, Math.round(Math.sqrt(n * w / h))), rws = Math.ceil(n / cols), px = Math.max(w / cols, h / rws); for (let j = 0; j < n; j++, i++) { q.set([x + ((j % cols) + .5) * w / cols, y + ((j / cols | 0) + .5) * h / rws, 0, px * .86], i * 4); b[4] === "heat" ? heat(c, i) : flat(c, i, (b[4] === "lime" ? LM : [.42, .48, .46]).map(v => v * (.78 + .3 * R1[i * 3]))); } }); },
  };
  let fm = null, fT = 0, fD = 2.2;
  function form(spec, now, t = 0) { return;
    if (spec === fm) return; const first = fm === null; fm = spec; const [k, ...r] = spec.split("|");
    if (!first && !now) { const M = PU.uM.value; for (let i = 0; i < N; i++) { let m = cl(M * 1.7 - A.sd[i * 2] * .7); m = m * m * m * (m * (6 * m - 15) + 10); const j = i * 4, jb = A.b[j + 3], ja = A.a[j + 3]; if (m > .5) { for (let n = 0; n < 4; n++) A.a[j + n] = A.b[j + n]; } for (let n = 0; n < 3; n++) A.ca[i * 3 + n] = mix(A.ca[i * 3 + n], A.cb[i * 3 + n], m); } }
    FORMS[k](A.b, A.cb, ...r.map((v, i) => (k === "text" && !i) || isNaN(v) || /[;,]/.test(v) ? v : +v)); if (first || now) { A.a.set(A.b); A.ca.set(A.cb); }
    for (const n of ["a", "b", "ca", "cb"]) pg.attributes[n].needsUpdate = true; PU.uM.value = now || first ? 1 : 0; fT = performance.now();
  }
  // ---------------------------------------------------------------- the map rises where it looks like the photo (real scores)
  const SM = W.sim, rg = new T.PlaneGeometry(1, 1, 522, 522), RU = { uS: { value: null }, uMap: { value: null }, uR: { value: 0 }, uO: { value: 0 } };
  { const q = rg.attributes.position, n = 523; for (let i = 0; i < q.count; i++) { const x = i % n, y = i / n | 0; q.setXYZ(i, mix(SM.x0, SM.x1, x / 522) / 100, 0, mix(SM.z0, SM.z1, y / 522) / 100); rg.attributes.uv.setXY(i, x / 522, 1 - y / 522); } rg.computeBoundingSphere(); }
  const rm = new T.Mesh(rg, new T.ShaderMaterial({ uniforms: RU, transparent: true, vertexShader: "uniform sampler2D uS; uniform float uR; varying float vS; varying vec2 vU,vP; void main(){ vU=uv; float s=texture2D(uS,uv).r; float o=1./522.; s=max(s,max(max(texture2D(uS,uv+vec2(o,0.)).r,texture2D(uS,uv-vec2(o,0.)).r),max(texture2D(uS,uv+vec2(0.,o)).r,texture2D(uS,uv-vec2(0.,o)).r))*.8); vS=s; vP=position.xz; vec3 p=position; p.y=.02+uR*5.5*pow(s,1.45); gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); }",
    fragmentShader: "uniform sampler2D uMap; uniform float uR,uO; varying float vS; varying vec2 vU,vP; void main(){ vec2 m=vec2((vP.x+20.)/40.,1.-(vP.y+20.)/40.); float g=texture2D(uMap,m).r; vec3 b=vec3(.60,.67,.63)*pow(g,1.5)*.6; vec3 c=mix(b,vec3(.549,.776,.247),smoothstep(.22,.6,vS)); c+=vec3(.35,.4,.2)*smoothstep(.75,1.,vS); if(g<.07) c=vec3(.0275,.0353,.0392); gl_FragColor=vec4(pow(c,vec3(2.2)),uO*smoothstep(0.,.04,min(min(vU.x,1.-vU.x),min(vU.y,1.-vU.y)))); }" }));
  rm.renderOrder = 1; rm.frustumCulled = false; scene.add(rm); load.push(tex(SM.uri).then(t => { t.minFilter = t.magFilter = T.LinearFilter; t.generateMipmaps = false; RU.uS.value = t; })); load.push(tex(W.mid.uri).then(t => { RU.uMap.value = t; }));
  // Show the same square on each sheet, above the no-data strip in the source rasters.
  const layerGeometry = new T.PlaneGeometry(40, 40).rotateX(-Math.PI / 2);
  const layerUV = layerGeometry.attributes.uv;
  for (let i = 0; i < layerUV.count; i++) {
    layerUV.setXY(i, .12 + .76 * layerUV.getX(i), .23 + .76 * layerUV.getY(i));
  }
  const LY = [W.mid.uri, W.elev, W.edge, W.tok].map((uri, i) => {
    const material = new T.MeshBasicMaterial({
      transparent: true, side: T.DoubleSide, depthWrite: false,
      color: [0x9aa8a2, 0xb8c4be, 0xffffff, 0xcfd6d2][i],
    });
    const sheet = new T.Mesh(layerGeometry, material);
    sheet.renderOrder = 2 + i * .1;
    scene.add(sheet);
    load.push(tex(uri).then(texture => {
      texture.colorSpace = T.SRGBColorSpace;
      material.map = texture;
      material.needsUpdate = true;
    }));
    return sheet;
  });
  // ---------------------------------------------------------------- matched points: photo above, map below
  const HV = [-.75, .95, .3], IN = W.inl, thg = new T.BufferGeometry(); thg.setAttribute("position", new T.BufferAttribute(new Float32Array(IN.length * 6), 3)); const thr = new T.LineSegments(thg, new T.LineBasicMaterial({ color: LIME, transparent: true, depthTest: false, blending: T.AdditiveBlending })); thr.frustumCulled = false; thr.renderOrder = 4; scene.add(thr);
  // ---------------------------------------------------------------- photo preparation: the real frame through every step
  const XE = window.EX, MS = XE.mesh, nx = 41, ny = 33, wg = new T.BufferGeometry(), wu = { uA: { value: null }, uB: { value: null }, uS: { value: 0 }, uG: { value: 0 }, uO: { value: 0 }, uW: { value: 9999 } };
  wg.setAttribute("position", new T.BufferAttribute(new Float32Array(nx * ny * 3), 3)); wg.setAttribute("uv", new T.BufferAttribute(Float32Array.from({ length: nx * ny * 2 }, (_, i) => i % 2 ? 1 - ((i / 2 | 0) / nx | 0) / (ny - 1) : ((i / 2 | 0) % nx) / (nx - 1)), 2));
  { const ix = []; for (let y = 0; y < ny - 1; y++) for (let x = 0; x < nx - 1; x++) { const a = y * nx + x; ix.push(a, a + nx, a + 1, a + 1, a + nx, a + nx + 1); } wg.setIndex(ix); }
  const scr = "varying vec2 vU,vX; void main(){ vU=uv; vX=position.xy; gl_Position=vec4(position.x/960.-1.,1.-position.y/540.,0.,1.); }";
  const wm = new T.Mesh(wg, new T.ShaderMaterial({ uniforms: wu, side: 2, transparent: true, depthTest: false, depthWrite: false, vertexShader: scr, fragmentShader: "uniform sampler2D uA,uB; uniform float uS,uG,uO,uW; varying vec2 vU,vX; void main(){ if(vX.x>uW) discard; vec3 c=mix(texture2D(uA,vU).rrr,texture2D(uB,vU).rgb,uS); vec2 g=abs(fract(vU*vec2(10.,8.)+.5)-.5)/fwidth(vU*vec2(10.,8.)); float l=1.-smoothstep(.6,1.6,min(g.x,g.y)); c=mix(c,vec3(1.),l*uG*.75); gl_FragColor=vec4(pow(c*.8,vec3(2.2)),uO); }" })); wm.frustumCulled = false; wm.renderOrder = 9; scene.add(wm);
  const pq = new T.BufferGeometry(); pq.setAttribute("position", new T.BufferAttribute(new Float32Array(12), 3)); pq.setAttribute("uv", new T.BufferAttribute(new Float32Array(8), 2)); pq.setIndex([0, 2, 1, 1, 2, 3]); const pu = { uM: { value: null }, uO: { value: 0 } };
  const pm2 = new T.Mesh(pq, new T.ShaderMaterial({ uniforms: pu, side: 2, transparent: true, depthTest: false, depthWrite: false, vertexShader: scr, fragmentShader: "uniform sampler2D uM; uniform float uO; varying vec2 vU,vX; void main(){ float g=texture2D(uM,vU).r; gl_FragColor=vec4(pow(vec3(.86,.9,.87)*pow(g,1.15)*.85,vec3(2.2)),uO); }" })); pm2.frustumCulled = false; pm2.renderOrder = 8; scene.add(pm2);
  load.push(tex(XE.flat).then(t => { wu.uA.value = t; }), tex(XE.str).then(t => { wu.uB.value = t; }), tex(W.near.uri).then(t => { pu.uM.value = t; }));
  function prep(t, on) {
    wm.visible = on > .02; pm2.visible = wm.visible; if (!wm.visible) return; const e1 = ss(t, 4, 1.6), e2 = ss(t, 6.8, 1.4), e3 = ss(t, 9.2, 1.8), e4 = ss(t, 12, 1.6), sc = mix(4, 2.25, ss(t, 3.8, 2)), cx = 1330, cy = 625, th = MS.ang * e3, ca = Math.cos(th), sa = Math.sin(th), q = wg.attributes.position;
    for (let i = 0; i < nx * ny; i++) { let x = mix(MS.raw[0][i], MS.und[0][i], e1), y = mix(MS.raw[1][i], MS.und[1][i], e1); x = mix(x, MS.lev[0][i], e2); y = mix(y, MS.lev[1][i], e2); let X = x * ca - y * sa, Y = x * sa + y * ca; X = mix(X, MS.map[0][i], e4); Y = mix(Y, MS.map[1][i], e4); q.setXYZ(i, cx + X * sc, cy + Y * sc, 0); } q.needsUpdate = true;
    wu.uO.value = ss(t, .3, .6) * on; wu.uS.value = ss(t, 1.8, 1.2); wu.uG.value = ss(t, 3.3, .5) * (1 - ss(t, 11.4, .6));
    const hw = 150, pp = pq.attributes.position, uu = pq.attributes.uv; [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([a, b], i) => { pp.setXYZ(i, cx + a * hw * sc, cy + b * hw * sc, 0); uu.setXY(i, .5 + a * hw / 1040, .5 - b * hw / 1040); }); pp.needsUpdate = uu.needsUpdate = true; pu.uO.value = e4 * on;
    // finally, wipe back and forth between photo and map
    wu.uW.value = t < 14 ? 9999 : cx + 250 * Math.cos(Math.max(0, t > 40 ? 1.571 : (t - 14) * .9));
  }
  const out = {};
  function render(s, t) {
    cam.position.set(s.cx, s.cy, s.cz); cam.fov = s.fov; const w = R.domElement.width, h = R.domElement.height; cam.setViewOffset(w, h, -s.sh * w, 0, w, h); cam.lookAt(s.tx, s.ty, s.tz); cam.updateMatrixWorld();
    const dist = cam.position.distanceTo(V(s.tx, s.ty, s.tz)); U.uPx.value = dist * .00062; U.uT.value = t; U.uC.value.set(s.tx, 0, s.tz); U.uFog.value = s.fog; U.uLum.value = s.lum; U.uDisc.value.w = s.disc; U.uSweep.value.set(t * -1.1 % 6.28318, s.sweep);
    const Q = new T.Quaternion().setFromAxisAngle(V(0, 0, 1), s.tilt), yw = new T.Quaternion().setFromAxisAngle(V(0, 1, 0), YAW);
    const D = V(s.dx, s.alt + (s.ds < 1 ? Math.sin(t * 1.3) * .012 : 0), s.dz); dr.position.copy(D); dr.quaternion.copy(Q).multiply(yw); dr.scale.setScalar(s.ds * s.drone + 1e-5); dr.visible = s.drone > .01; rot.forEach((r, i) => r.rotation.y = t * 26 * (i % 2 ? 1 : -1));
    const eye = V(0, -.14 * s.ds, 0).applyQuaternion(Q).add(D);
    const hit = (u, v) => { const d = V(u, -1, v).applyQuaternion(yw).applyQuaternion(Q); return eye.clone().addScaledVector(d, -eye.y / Math.min(d.y, -.15)); };
    dec.visible = s.decal > .01;
    const photo = tg.attributes.position;
    if (dec.visible) {
      const f = s.decal;
      const y = mix(eye.y - .12, .004, f) + HV[1] * s.hov;
      const scale = mix(.08, 1, f) / 100;
      W.thermal.grid.forEach(([e, n], i) => {
        photo.setXYZ(i, e * scale + HV[0] * s.hov, y, -n * scale + HV[2] * s.hov);
      });
      photo.needsUpdate = true;
      tm.opacity = cl(f * 3);
    }

    const nominal = [hit(-TX, -TY), hit(TX, -TY), hit(TX, TY), hit(-TX, TY)];
    const outline = dec.visible ? hullSamples.map(sample => {
      const point = V(0, 0, 0);
      for (const [index, weight] of sample) {
        point.x += photo.getX(index) * weight;
        point.y += photo.getY(index) * weight;
        point.z += photo.getZ(index) * weight;
      }
      return point;
    }) : nominal;
    const bo = s.beam * s.drone * (dec.visible ? tm.opacity : 1);
    const pa = bg.attributes.position;
    outline.forEach((corner, i) => {
      const next = outline[(i + 1) % outline.length];
      [eye, corner, next].forEach((point, j) => pa.setXYZ(i * 3 + j, point.x, point.y, point.z));
    });
    bg.setDrawRange(0, outline.length * 3);
    pa.needsUpdate = true;
    beam.visible = bo > .01; bm.opacity = .075 * bo;
    const tips = dec.visible ? rayTips.map(i => outline[i]) : nominal;
    bE.forEach((edge, i) => edge.set(eye, tips[i], 1.4, 1, .65 * bo));

    U.uFoot.value.set(s.dx, s.dz, s.alt * TX, s.alt * TY);
    U.uFootX.value.set(Math.cos(YAW), -Math.sin(YAW), dec.visible ? 0 : s.foot, 0);
    frameEdge.visible = dec.visible && Math.max(bo, s.foot * tm.opacity) > .01;
    if (frameEdge.visible) {
      const ep = edgeGeo.attributes.position;
      outline.forEach((point, i) => ep.setXYZ(i, point.x, point.y, point.z));
      ep.needsUpdate = true;
      edgeMat.opacity = cl(Math.max(bo, s.foot * tm.opacity));
    }
    const G = hit(0, 0), Pn = V(s.dx, 0, s.dz); ray.set(eye, G, 2, s.ray); nad.set(eye, Pn, 2.6, s.nadir); off.set(G, Pn, 3.4, s.off); bG.set(G, 9, s.gm); bP.set(Pn, 11, s.nadir > .95 ? 1 : 0);
    pk.forEach((o, i) => { const f = cl(s.peaks * 1.9 - (19 - i) / 19 * .9); const e = f * f * (3 - 2 * f); o.visible = e > .01 && !(i && s.looks > .99); o.scale.set(mix(1, .18, s.looks), Math.max(o.hh * e * mix(1, .12, s.looks), .001), mix(1, .18, s.looks)); });
    lk.forEach((o, i) => { const f = cl(s.looks * 4 - i * .7); o.visible = f > .01; o.scale.setScalar(f); });
    PU.uM.value = Math.max(PU.uM.value, Math.min(1, (performance.now() - fT) / 1000 / fD)); PU.uT.value = t; PU.uH.value = h; PU.uO.value = s.pa;
    prep(s.wt, s.wo);
    rm.visible = s.relief > .01; RU.uR.value = s.relief; RU.uO.value = cl(s.relief * 3);
    LY.forEach((o, i) => { o.visible = s.layers > .01; o.position.y = .1 + i * 12 * s.layers; o.material.opacity = cl(s.layers * 3); });
    thr.visible = s.threads > .01; if (thr.visible) { const q = thg.attributes.position; IN.forEach(([e, n], i) => { const x = e / 100, z = -n / 100, f = cl(s.threads * 2.2 - i / IN.length * 1.2); const a = [x + HV[0] * s.hov, HV[1] * s.hov + .004, z + HV[2] * s.hov]; q.setXYZ(i * 2, ...a); q.setXYZ(i * 2 + 1, mix(a[0], x, f), mix(a[1], .004, f), mix(a[2], z, f)); }); q.needsUpdate = true; thr.material.opacity = .5; }
    comp.render();
    const pr = (k, p) => { const v = p.clone().project(cam); out[k] = [(v.x + 1) * 960, (1 - v.y) * 540]; };
    pr("G", G); pr("P", Pn); pr("drone", D); pr("top", V(0, s.alt + s.ds * .4, 0)); pr("off", G.clone().lerp(Pn, .5)); pr("p1", V(pk[0].position.x, pk[0].hh * mix(1, .12, s.looks), pk[0].position.z)); pr("disc", V(DISC[0], 0, DISC[1] - DISC[2])); pr("mid", eye.clone().lerp(Pn, .5)); LY.forEach((o, i) => pr("l" + i, V(-20, o.position.y, 20).applyAxisAngle(V(0, 1, 0), 0))); pr("needle", V(-.05, 5.7 * s.relief, -.12)); pr("hov", V(HV[0], HV[1] * s.hov, HV[2])); pr("truth", V(0, 0, 0)); pr("rmid", eye.clone().lerp(G, .45));
    out.s = s; return out;
  }
  let cur = { ...S0 }, from = null, name = null, t0 = 0;
  let yaw = 0, pit = 0, dragging = false; const orb = s => { yaw *= dragging ? 1 : .94; pit *= dragging ? 1 : .94; if (Math.abs(yaw) + Math.abs(pit) < .002) return s; const c = new T.Spherical().setFromVector3(V(s.cx - s.tx, s.cy - s.ty, s.cz - s.tz)); c.theta += yaw; c.phi = cl(c.phi + pit, .05, 1.5); const v = V(0, 0, 0).setFromSpherical(c); return { ...s, cx: s.tx + v.x, cy: s.ty + v.y, cz: s.tz + v.z }; };
  const at = (n, t) => ({ ...S0, ...SHOTS[n](t) });
  return {
    ready: Promise.all(load),
    size(w, h) { R.setPixelRatio(1); R.setSize(w, h, false); comp.setPixelRatio(1); comp.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); },
    form, drag(dx, dy, on) { dragging = on; yaw -= dx * .005; pit -= dy * .004; },
    shot(n, cut) { if (n === name && !cut) return; from = name && !cut ? { ...cur } : null; name = n; t0 = performance.now(); },
    tick() { const t = (performance.now() - t0) / 1000; let s = at(name, t); if (from) { const f = ss(t, 0, 2.2); if (f < 1) { const A = from, B = { ...s }; for (const k in s) s[k] = k === "wt" ? B.wt : mix(A[k] ?? B[k], B[k], f); const sp = o => new T.Spherical().setFromVector3(V(o.cx - o.tx, o.cy - o.ty, o.cz - o.tz)), a = sp(A), b = sp(B); let dt = ((b.theta - a.theta + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI; const r = lg(a.radius, b.radius, f), g = Math.abs(b.radius / a.radius - 1) < .05 ? f : cl((r - a.radius) / (b.radius - a.radius)), v = V(0, 0, 0).setFromSpherical(new T.Spherical(r, mix(a.phi, b.phi, f), a.theta + dt * f)); s.tx = mix(A.tx, B.tx, g); s.ty = mix(A.ty, B.ty, g); s.tz = mix(A.tz, B.tz, g); s.cx = s.tx + v.x; s.cy = s.ty + v.y; s.cz = s.tz + v.z; for (const k of ["fog", "ds", "alt"]) s[k] = lg(Math.max(A[k], .01), Math.max(B[k], .01), f); } else from = null; } cur = s; return render(orb(s), t); },
    still(n, t) { return render(at(n, t), t); },
  };
}
window.World = { make };
