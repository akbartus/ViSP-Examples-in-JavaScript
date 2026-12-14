// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: KeypointDetector (vpKeyPoint, ORB) + MbtTracker on the rendered box sequence (data/box):
// learn from the reference views, detect the box in frame 0 with no initial pose, track, declare it
// lost when the projection error exceeds LOST_DEG or tracking fails, detect again; compare with the
// ground truth. Needs ffmpeg on PATH (decodes JPEGs to grey).
// Usage: node wasm/test_box.mjs [maxMeanTransErrMm]       VERBOSE=1 prints every frame
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import createViSP from './visp_mbt.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const DATA = join(HERE, '..', 'data', 'box');
const MAX_T = Number(process.argv[2] ?? 10);
const LOST_DEG = 30, MIN_INLIERS = 15;

const man = JSON.parse(readFileSync(join(DATA, 'manifest.json'), 'utf8'));
const gt = JSON.parse(readFileSync(join(DATA, 'gt_poses.json'), 'utf8')).cMo;
const c = man.color, W = c.width, H = c.height, N = man.frames;
const gray = (pattern, n, start = []) => {
  const raw = execFileSync('ffmpeg', ['-v', 'error', ...start, '-i', pattern, '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
    { maxBuffer: W * H * n + 1024 });
  if (raw.length !== W * H * n) throw new Error(`decoded ${raw.length} bytes, expected ${W * H * n}`);
  return Array.from({ length: n }, (_, i) => new Uint8Array(raw.buffer, raw.byteOffset + i * W * H, W * H));
};
const frames = gray(join(DATA, c.dir, '%04d.jpg'), N, ['-start_number', '0']);

const V = await createViSP();
V.FS.mkdirTree('/box');
for (const f of [man.model.cao, man.model.config_color]) V.FS.writeFile(`/box/${f}`, readFileSync(join(DATA, man.model.dir, f)));

function poseErr(P, G) {
  const dt = Math.hypot(P[3] - G[0][3], P[7] - G[1][3], P[11] - G[2][3]) * 1000;
  let tr = 0;
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) tr += P[r * 4 + k] * G[r][k];
  return [dt, Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) * 180 / Math.PI];
}

let fail = false;
const check = (cond, msg) => { if (!cond) { console.log('FAIL: ' + msg); fail = true; } };

// ---- learning
const kp = new V.KeypointDetector();
const E = (k, d) => (process.env[k] !== undefined ? Number(process.env[k]) : d);
kp.setOrbParams(E('ORB_MAX', 1000), E('ORB_LEVELS', 8), E('ORB_SCALE', 1.2), E('ORB_FAST', 20));
kp.setMatchingRatio(E('RATIO', 0.8));
kp.setRansac(E('R_ITER', 1000), E('R_THR', 0.005), E('R_PCT', 50), E('R_MIN', MIN_INLIERS));
const cam = [c.fx, c.fy, c.cx, c.cy];
for (const ref of man.reference) {
  const [img] = gray(join(DATA, ref.image), 1);
  const r = kp.learn(img, W, H, ref.cMo.flat(), cam, '/box/' + man.model.cao);
  console.log(`learn ${ref.image}: ok ${r.ok}, ${r.nbDetected} ORB keypoints, ${r.nbKeypoints} on the box, ${r.ms.toFixed(0)} ms ${r.error}`);
  check(r.ok && r.nbKeypoints > 100, 'learning ' + ref.image);
}
check(kp.getReferenceKeypoints(-1).length === 2 * kp.getNbReferencePoints(), 'getReferenceKeypoints');
check(kp.getReferencePoints3D().length === 3 * kp.getNbReferencePoints(), 'getReferencePoints3D');
// bad input is reported, not thrown
check(!kp.learn(new Uint8Array(10), W, H, new Array(16).fill(0), cam, '/box/none.cao').ok, 'bad learn input must fail');

// ---- detect -> track -> lost -> detect
const tracker = new V.MbtTracker();
tracker.setTrackerType(E('EDGE', 1) > 0, E('KLT', 1) > 0, false, false);
tracker.loadConfigXml('/box/' + man.model.config_color, '');
tracker.setCamera(c.fx, c.fy, c.cx, c.cy);
tracker.loadModel('/box/' + man.model.cao);
kp.setCamera(c.fx, c.fy, c.cx, c.cy);

let state = 'DETECTING';
const log = [], detMs = [], trkMs = [];
let tracked = 0, sumT = 0, sumR = 0, maxT = 0, firstTrack = -1, reacquired = -1;
const [o0, o1] = man.box_out_of_view.frames;
for (let i = 0; i < N; i++) {
  const img = frames[i];
  let note = '';
  if (state !== 'TRACKING') {
    const d = kp.detect(img, W, H);
    detMs.push(d.ms);
    note = `det ${d.nbMatches}/${d.nbInliers} ${d.ms.toFixed(1)}ms`;
    // accept a detection when the tracker, started from it, fits this frame's edges (projection error)
    const accepted = d.ok && d.nbInliers >= MIN_INLIERS && tracker.initFromPose(img, W, H, d.cMo) &&
      tracker.track(img, W, H) && tracker.getProjectionError() < LOST_DEG;
    if (accepted) {
      const [dt] = poseErr(d.cMo, gt[i]);
      note += ` det err ${dt.toFixed(1)}mm, after track ${poseErr(tracker.getPose(), gt[i])[0].toFixed(1)}mm`;
      state = 'TRACKING';
      if (firstTrack < 0) firstTrack = i;
      if (i > o1 && reacquired < 0) reacquired = i;
      log.push(`${i}: detected (${d.nbInliers} inliers)`);
      const [t, r] = poseErr(tracker.getPose(), gt[i]);
      tracked++; sumT += t; sumR += r; maxT = Math.max(maxT, t);
      if (process.env.VERBOSE) console.log(i, state, note);
      continue;
    } else state = state === 'LOST' || state === 'DETECTING' ? 'DETECTING' : state;
  } else {
    const t0 = performance.now();
    const ok = tracker.track(img, W, H);
    trkMs.push(performance.now() - t0);
    const err = tracker.getProjectionError();
    if (!ok || !(err < LOST_DEG)) {
      state = 'DETECTING';
      log.push(`${i}: lost (${ok ? `projection error ${err.toFixed(1)}°` : tracker.getLastError()})`);
    } else {
      const [t, r] = poseErr(tracker.getPose(), gt[i]);
      tracked++; sumT += t; sumR += r; maxT = Math.max(maxT, t);
      note = `trk err ${err.toFixed(1)}° ${t.toFixed(1)}mm ${r.toFixed(2)}°`;
    }
  }
  if (process.env.VERBOSE) console.log(i, state, note);
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
console.log(log.join('\n'));
console.log(`tracked or detected ${tracked}/${N} frames; box out of view in frames ${o0}..${o1}`);
console.log(`pose error mean ${(sumT / tracked).toFixed(2)} mm (max ${maxT.toFixed(1)}), ${(sumR / tracked).toFixed(2)}°`);
console.log(`detection ${mean(detMs).toFixed(1)} ms/frame (${detMs.length} calls), tracking ${mean(trkMs).toFixed(1)} ms/frame`);
check(firstTrack === 0, `first detection at frame ${firstTrack}, expected 0`);
check(log.some((l) => /lost/.test(l) && +l.split(':')[0] >= o0 - 15 && +l.split(':')[0] <= o1), 'tracking lost while the box is out of view');
check(reacquired > o1 && reacquired <= o1 + 20, `re-detected at frame ${reacquired}, expected within 20 frames after ${o1}`);
check(sumT / tracked < MAX_T, `mean position error ${(sumT / tracked).toFixed(2)} mm >= ${MAX_T}`);
kp.delete();
tracker.delete();
console.log(fail ? 'FAILED' : 'PASS');
process.exit(fail ? 1 : 0);
