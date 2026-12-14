// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: tracks the rendered toy-brick square sequence (data/bricks) with wasm/visp_mbt.js and
// compares the estimated cMo with the ground truth (gt_poses.json).
// Needs ffmpeg on PATH (decodes frames/*.jpg to 8-bit grey).
// Usage: node wasm/test_bricks.mjs [maxTransErrMm]      DUMP_DIR=... also writes PGM overlays
// (gt_*.pgm: model drawn with the ground-truth pose; <mode>_*.pgm: tracked pose + moving-edge sites)
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import createViSP from './visp_mbt.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const DATA = join(HERE, '..', 'data', 'bricks');
const MAX_T = Number(process.argv[2] ?? 10); // mm; fail above this
const DUMP = process.env.DUMP_DIR;

const man = JSON.parse(readFileSync(join(DATA, 'manifest.json'), 'utf8'));
const gt = JSON.parse(readFileSync(join(DATA, 'gt_poses.json'), 'utf8')).cMo;
const c = man.color, W = c.width, H = c.height, N = man.frames;

const raw = execFileSync('ffmpeg', ['-v', 'error', '-start_number', '0', '-i', join(DATA, c.dir, '%04d.jpg'),
  '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], { maxBuffer: W * H * N + 1024 });
if (raw.length !== W * H * N) throw new Error(`decoded ${raw.length} bytes, expected ${W * H * N}`);
const frames = Array.from({ length: N }, (_, i) => new Uint8Array(raw.buffer, raw.byteOffset + i * W * H, W * H));

const V = await createViSP();
const md = join(DATA, man.model.dir);
V.FS.mkdirTree(`/bricks/${man.model.parts_dir}`);
for (const f of [man.model.cao, man.model.config_color]) V.FS.writeFile(`/bricks/${f}`, readFileSync(join(md, f)));
for (const f of man.model.parts)
  V.FS.writeFile(`/bricks/${man.model.parts_dir}/${f}`, readFileSync(join(md, man.model.parts_dir, f)));

function poseErr(P, G) { // P: 16 row-major, G: 4x4 -> [|dt| mm, rot deg, |dt along line of sight| mm]
  const dt = Math.hypot(P[3] - G[0][3], P[7] - G[1][3], P[11] - G[2][3]) * 1000;
  const gn = Math.hypot(G[0][3], G[1][3], G[2][3]);
  const dlos = Math.abs(((P[3] - G[0][3]) * G[0][3] + (P[7] - G[1][3]) * G[1][3] + (P[11] - G[2][3]) * G[2][3]) / gn) * 1000;
  let tr = 0; // trace(R_P * R_G^T)
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) tr += P[r * 4 + k] * G[r][k];
  return [dt, Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) * 180 / Math.PI, dlos];
}

function dumpOverlay(file, img, model, feats) {
  const o = Uint8Array.from(img, (v) => v >> 1);
  const put = (x, y, v) => { x = Math.round(x); y = Math.round(y); if (x >= 0 && y >= 0 && x < W && y < H) o[y * W + x] = v; };
  const L = model.lines;
  for (let k = 0; k < L.length; k += 4) {
    const n = Math.ceil(Math.hypot(L[k + 2] - L[k], L[k + 3] - L[k + 1])) + 1;
    for (let s = 0; s <= n; s++) put(L[k] + (L[k + 2] - L[k]) * s / n, L[k + 1] + (L[k + 3] - L[k + 1]) * s / n, 255);
  }
  if (feats) for (let k = 0; k < feats.edges.length; k += 3) if (feats.edges[k + 2] === 0) put(feats.edges[k], feats.edges[k + 1], 200);
  writeFileSync(file, Buffer.concat([Buffer.from(`P5\n${W} ${H}\n255\n`), Buffer.from(o)]));
}

function make(types, scanline) {
  const t = new V.MbtTracker();
  const ok = (r, what) => { if (!r) throw new Error(`${what}: ${t.getLastError()}`); };
  ok(t.setTrackerType(...types), 'setTrackerType');
  ok(t.loadConfigXml(`/bricks/${man.model.config_color}`, ''), 'loadConfigXml');
  t.setCamera(c.fx, c.fy, c.cx, c.cy);
  ok(t.loadModel(`/bricks/${man.model.cao}`), 'loadModel');
  ok(t.setScanLineVisibilityTest(scanline), 'scanline');
  return { t, ok };
}

// 1) ground-truth overlays: model projected with the gt pose (checks the .cao and the renderer agree)
if (DUMP) {
  mkdirSync(DUMP, { recursive: true });
  for (const i of [0, Math.floor(N / 3), Math.floor(2 * N / 3), N - 1]) {
    const { t, ok } = make([true, false, false, false], true);
    ok(t.initFromPose(frames[i], W, H, gt[i].flat()), 'initFromPose');
    dumpOverlay(join(DUMP, `gt_${String(i).padStart(4, '0')}.pgm`), frames[i], t.getModelForDisplay(W, H, false));
    t.delete();
  }
}

// 2) tracking from the frame-0 gt pose
function run(name, types, scanline) {
  const { t, ok } = make(types, scanline);
  ok(t.initFromPose(frames[0], W, H, gt[0].flat()), 'initFromPose');
  let sumT = 0, sumL = 0, maxT = 0, sumR = 0, maxR = 0, ms = 0, maxPE = 0, first = -1;
  for (let i = 0; i < N; i++) {
    const t0 = performance.now();
    ok(t.track(frames[i], W, H), `track ${i}`);
    if (i > 0) ms += performance.now() - t0;
    const [dt, dr, dl] = poseErr(t.getPose(), gt[i]);
    sumL += dl;
    if (first < 0 && dt > 5) first = i;
    sumT += dt; sumR += dr; maxT = Math.max(maxT, dt); maxR = Math.max(maxR, dr);
    maxPE = Math.max(maxPE, t.getProjectionError());
    if (DUMP && (i === N - 1 || i === Math.floor(N / 2)))
      dumpOverlay(join(DUMP, `${name.replace(/\W+/g, '_')}_${String(i).padStart(4, '0')}.pgm`), frames[i],
        t.getModelForDisplay(W, H, false), t.getFeaturesForDisplay());
  }
  const n = t.getNbFeatures();
  t.delete();
  const r = { name, meanT: sumT / N, meanL: sumL / N, maxT, meanR: sumR / N, maxR, maxPE, ms: ms / (N - 1), n };
  console.log(`${name.padEnd(26)} t err mean ${r.meanT.toFixed(2)} max ${r.maxT.toFixed(2)} mm (mean along line of sight ${r.meanL.toFixed(2)}) | R err mean ${r.meanR.toFixed(2)} max ${r.maxR.toFixed(2)} deg | maxProjErr ${maxPE.toFixed(1)} deg | ${r.ms.toFixed(1)} ms/frame | last: ${n.edge} edges ${n.klt} klt | first >5 mm: ${first < 0 ? 'none' : 'frame ' + first}`);
  return r;
}

const res = [];
for (const sl of [false, true]) {
  res.push(run(`edge${sl ? ' +scanline' : ''}`, [true, false, false, false], sl));
  res.push(run(`edge+klt${sl ? ' +scanline' : ''}`, [true, true, false, false], sl));
}
// Pass/fail only on the recommended mode (edge+KLT with scan-line visibility); edge-only is reported
// for information: on this small, studded object it drifts in depth (see data/bricks/README.md).
const ref = res.find((r) => r.name === 'edge+klt +scanline');
if (!(ref.maxT < MAX_T) || !(ref.maxR < 6)) { console.error(`FAIL: ${ref.name}`); process.exit(1); }
console.log('PASS');
