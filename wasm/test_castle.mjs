// Node test: tracks the castle RGB-D sequence (data/castle) with wasm/visp_mbt.js in three modes.
// Usage: node wasm/test_castle.mjs [maxProjErrDeg]
import { readFileSync, readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import createViSP from './visp_mbt.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const DATA = join(HERE, '..', 'data', 'castle');
const MAX_ERR = Number(process.argv[2] ?? 30); // degrees; fail above this (ViSP's projection error, 0..90)
const DUMP = process.env.DUMP_DIR; // if set, write PGM overlays (model lines + ME sites) of frames 0, 15, 29

function dumpOverlay(file, img, model, feats) {
  const o = Uint8Array.from(img.data, (v) => v >> 1);
  const put = (x, y, v) => { x |= 0; y |= 0; if (x >= 0 && y >= 0 && x < img.w && y < img.h) o[y * img.w + x] = v; };
  const L = model.lines;
  for (let k = 0; k < L.length; k += 4) {
    const n = Math.ceil(Math.hypot(L[k + 2] - L[k], L[k + 3] - L[k + 1])) + 1;
    for (let s = 0; s <= n; s++) put(L[k] + (L[k + 2] - L[k]) * s / n, L[k + 1] + (L[k + 3] - L[k + 1]) * s / n, 255);
  }
  const E = feats.edges;
  for (let k = 0; k < E.length; k += 3) if (E[k + 2] === 0) put(E[k], E[k + 1], 200);
  writeFileSync(file, Buffer.concat([Buffer.from(`P5\n${img.w} ${img.h}\n255\n`), Buffer.from(o)]));
}

// Minimal PNG decoder: 8-bit greyscale (colour type 0), non-interlaced — what data/castle uses.
function decodeGrayPng(buf) {
  if (buf.readUInt32BE(0) !== 0x89504e47) throw new Error('not a PNG');
  let off = 8, w = 0, h = 0;
  const idat = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.toString('ascii', off + 4, off + 8);
    const body = buf.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      w = body.readUInt32BE(0); h = body.readUInt32BE(4);
      if (body[8] !== 8 || body[9] !== 0 || body[12] !== 0) throw new Error('only 8-bit grey non-interlaced PNG');
    } else if (type === 'IDAT') idat.push(body);
    else if (type === 'IEND') break;
    off += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (w + 1)], src = y * (w + 1) + 1, dst = y * w;
    for (let x = 0; x < w; x++) {
      const a = x > 0 ? out[dst + x - 1] : 0;
      const b = y > 0 ? out[dst - w + x] : 0;
      const c = x > 0 && y > 0 ? out[dst - w + x - 1] : 0;
      let v = raw[src + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) {
        const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
        v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      out[dst + x] = v & 255;
    }
  }
  return { w, h, data: out };
}

const man = JSON.parse(readFileSync(join(DATA, 'manifest.json'), 'utf8'));
const pad = (i) => String(i).padStart(4, '0');
const frames = [];
for (let i = 0; i < man.frames; i++) {
  const img = decodeGrayPng(readFileSync(join(DATA, man.color.dir, `${pad(i)}.${man.color.ext}`)));
  const d = readFileSync(join(DATA, man.depth.dir, `${pad(i)}.${man.depth.ext}`));
  const depth = new Uint16Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength));
  frames.push({ img, depth });
}

const V = await createViSP();
// Copy model + configs into the Emscripten FS.
const modelDir = join(DATA, man.model.dir);
V.FS.mkdirTree('/castle/chateau_parts');
for (const f of [man.model.cao, man.model.config_color, man.model.config_depth])
  V.FS.writeFile(`/castle/${f}`, readFileSync(join(modelDir, f)));
for (const f of readdirSync(join(modelDir, man.model.parts_dir)))
  V.FS.writeFile(`/castle/chateau_parts/${f}`, readFileSync(join(modelDir, man.model.parts_dir, f)));

const flat = (m) => m.flat();
const c = man.color, dc = man.depth;

function run(name, types) {
  const t = new V.MbtTracker();
  const ok = (r, what) => { if (!r) throw new Error(`${what}: ${t.getLastError()}`); };
  ok(t.setTrackerType(...types), 'setTrackerType');
  ok(t.loadConfigXml(`/castle/${man.model.config_color}`, `/castle/${man.model.config_depth}`), 'loadConfigXml');
  t.setCamera(c.fx, c.fy, c.cx, c.cy);
  if (t.hasDepth()) {
    t.setDepthCamera(dc.fx, dc.fy, dc.cx, dc.cy, dc.width, dc.height);
    ok(t.setDepthMcolor(flat(man.depth_M_color)), 'setDepthMcolor');
  }
  ok(t.loadModel(`/castle/${man.model.cao}`), 'loadModel');
  ok(t.initFromPose(frames[0].img.data, c.width, c.height, flat(man.init_cMo)), 'initFromPose');

  console.log(`\n=== ${name} ===`);
  console.log('frame  projErr(deg)   tx       ty       tz      |dt|mm  ms   nbEdge nbKlt nbDepth');
  let prev = null, maxErr = 0, maxStep = 0, total = 0, lines = 0;
  for (let i = 0; i < frames.length; i++) {
    const { img, depth } = frames[i];
    const t0 = performance.now();
    const r = t.hasDepth()
      ? t.trackRGBD(img.data, img.w, img.h, depth, dc.width, dc.height, dc.scale_to_m)
      : t.track(img.data, img.w, img.h);
    const ms = performance.now() - t0;
    ok(r, `track frame ${i}`);
    const P = t.getPose(), err = t.getProjectionError(), n = t.getNbFeatures();
    const tr = [P[3], P[7], P[11]];
    const step = prev ? Math.hypot(tr[0] - prev[0], tr[1] - prev[1], tr[2] - prev[2]) * 1000 : 0;
    prev = tr;
    if (i > 0) total += ms; // frame 0 includes warm-up
    maxErr = Math.max(maxErr, err); maxStep = Math.max(maxStep, step);
    const model = t.getModelForDisplay(img.w, img.h, false);
    lines = model.lines.length / 4;
    if (DUMP && (i === 0 || i === 15 || i === frames.length - 1)) {
      mkdirSync(DUMP, { recursive: true });
      dumpOverlay(join(DUMP, `${name.replace(/\W+/g, '_')}_${pad(i)}.pgm`), img, model, t.getFeaturesForDisplay());
    }
    console.log(`${pad(i)}   ${err.toFixed(3).padStart(7)}     ${tr.map((v) => v.toFixed(4).padStart(7)).join('  ')}  ${step.toFixed(2).padStart(6)}  ${ms.toFixed(1).padStart(5)}  ${String(n.edge).padStart(5)} ${String(n.klt).padStart(5)} ${String(n.depthDense + n.depthNormal).padStart(6)}`);
  }
  const f = t.getFeaturesForDisplay();
  const avg = total / (frames.length - 1);
  console.log(`summary ${name}: maxProjErr=${maxErr.toFixed(3)} deg, max inter-frame |dt|=${maxStep.toFixed(2)} mm, avg ${avg.toFixed(1)} ms/frame, last frame: ${lines} model lines, ${f.edges.length / 3} ME sites, ${f.klt.length / 3} KLT points`);
  t.delete();
  return { name, maxErr, maxStep, avg };
}

const results = [
  run('edge', [true, false, false, false]),
  run('edge+klt', [true, true, false, false]),
  run('edge+klt+depthDense', [true, true, false, true]),
  run('edge+klt+depthNormal', [true, true, true, false]),
];
console.log('\n' + results.map((r) => `${r.name.padEnd(22)} maxErr ${r.maxErr.toFixed(3)} deg  max|dt| ${r.maxStep.toFixed(2)} mm  ${r.avg.toFixed(1)} ms/frame`).join('\n'));
const bad = results.filter((r) => !(r.maxErr < MAX_ERR) || !(r.maxStep < 20));
if (bad.length) { console.error('FAIL:', bad.map((r) => r.name).join(', ')); process.exit(1); }
console.log('PASS');
