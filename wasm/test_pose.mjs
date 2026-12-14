// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: Pose (vpPose) of wasm/visp_mbt.js. Synthetic 3D points are projected with a known
// pose and camera, pixel noise is added, and every method is compared with the truth.
// Usage: node wasm/test_pose.mjs
import createViSP from './visp_mbt.js';

const V = await createViSP();
let failed = 0;
const check = (cond, msg) => { if (!cond) { failed++; console.log('  FAIL', msg); } };

let seed = 7;
const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

const cam = { px: 600, py: 600, u0: 320, v0: 240 };
// pose from translation + theta-u rotation vector (Rodrigues), row-major 4x4
function pose(tx, ty, tz, rx, ry, rz) {
  const th = Math.hypot(rx, ry, rz), k = th > 0 ? [rx / th, ry / th, rz / th] : [1, 0, 0];
  const c = Math.cos(th), s = Math.sin(th), C = 1 - c, [x, y, z] = k;
  return [c + x * x * C, x * y * C - z * s, x * z * C + y * s, tx,
    y * x * C + z * s, c + y * y * C, y * z * C - x * s, ty,
    z * x * C - y * s, z * y * C + x * s, c + z * z * C, tz, 0, 0, 0, 1];
}
const xf = (M, X) => [0, 1, 2].map((r) => M[4 * r] * X[0] + M[4 * r + 1] * X[1] + M[4 * r + 2] * X[2] + M[4 * r + 3]);
function poseErr(A, B) { // translation error (mm), rotation error (deg)
  const dt = Math.hypot(A[3] - B[3], A[7] - B[7], A[11] - B[11]) * 1000;
  let tr = 0; // trace(Ra^T Rb)
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) tr += A[4 * r + c] * B[4 * r + c];
  return [dt, Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180 / Math.PI];
}

const truth = pose(0.05, -0.03, 0.6, 0.3, -0.4, 0.2);
const METHODS = ['LAGRANGE', 'DEMENTHON', 'VIRTUAL_VS', 'DEMENTHON_VIRTUAL_VS', 'LAGRANGE_VIRTUAL_VS',
  'DEMENTHON_LAGRANGE_VIRTUAL_VS', 'RANSAC'];

function scenario(name, obj, noisePx, outliers, limits) {
  const n = obj.length / 3, img = [];
  for (let i = 0; i < n; i++) {
    const Xc = xf(truth, obj.slice(3 * i, 3 * i + 3));
    let u = cam.px * Xc[0] / Xc[2] + cam.u0 + noisePx * gauss(), v = cam.py * Xc[1] / Xc[2] + cam.v0 + noisePx * gauss();
    if (i < outliers) { u += 40 + 40 * rnd(); v -= 30 + 40 * rnd(); }
    img.push(u, v);
  }
  console.log(`${name}: ${n} points, noise ${noisePx} px, ${outliers} outliers`);
  const p = new V.Pose();
  p.setCamera(cam.px, cam.py, cam.u0, cam.v0);
  check(p.setPoints(obj, img, true), 'setPoints ' + p.getLastError());
  p.setInitialPose(pose(0.08, 0.0, 0.7, 0.2, -0.3, 0.3)); // rough guess for VIRTUAL_VS
  p.setRansac(2.5 / cam.px, Math.max(4, n - outliers - 2), 2000);
  for (const m of METHODS) {
    const reps = 20;
    let r, ms = 0;
    for (let k = 0; k < reps; k++) { r = p.compute(m); ms += r.ms; }
    const [dt, dr] = r.ok ? poseErr(r.cMo, truth) : [NaN, NaN];
    console.log(`  ${m.padEnd(30)} ${r.ok ? 'ok ' : 'ERR'} dt ${dt.toFixed(2).padStart(7)} mm  dR ${dr.toFixed(3).padStart(7)} deg  ` +
      `rms ${r.rmsPx.toFixed(3).padStart(8)} px  ${(ms / reps).toFixed(3)} ms` +
      (m === 'RANSAC' ? `  inliers ${r.inliers.length}` : '') + (r.ok ? '' : '  ' + r.error));
    const lim = limits[m];
    if (lim) check(r.ok && dt < lim[0] && dr < lim[1], `${name} ${m}: dt ${dt.toFixed(2)} mm, dR ${dr.toFixed(3)} deg over ${lim}`);
  }
  p.delete();
}

// Non-planar: 12 points in a 20 cm box.
const box = [];
for (let i = 0; i < 12; i++) box.push((rnd() - 0.5) * 0.2, (rnd() - 0.5) * 0.2, (rnd() - 0.5) * 0.2);
// Limits [mm, deg]: linear methods loose; the non-linear ones must reach the noise floor (with 0.5 px
// noise on a 20 cm target at 0.6 m that is a few mm and a few tenths of a degree).
const tight = { LAGRANGE: [15, 3], DEMENTHON: [15, 3], VIRTUAL_VS: [5, 1], DEMENTHON_VIRTUAL_VS: [5, 1],
  LAGRANGE_VIRTUAL_VS: [5, 1], DEMENTHON_LAGRANGE_VIRTUAL_VS: [5, 1], RANSAC: [5, 1] };
scenario('non-planar', box, 0.5, 0, tight);
// Planar: 3x3 grid on a 20 cm square (Lagrange switches to its planar solver).
const plane = [];
for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) plane.push(-0.1 + 0.1 * i, -0.1 + 0.1 * j, 0);
scenario('planar', plane, 0.5, 0, { LAGRANGE: [15, 3], VIRTUAL_VS: [5, 1], LAGRANGE_VIRTUAL_VS: [5, 1], RANSAC: [5, 1] });
// Outliers: 20 non-planar points, 4 grossly wrong; only RANSAC must be accurate.
const box2 = [];
for (let i = 0; i < 20; i++) box2.push((rnd() - 0.5) * 0.2, (rnd() - 0.5) * 0.2, (rnd() - 0.5) * 0.2);
scenario('outliers', box2, 0.5, 4, { RANSAC: [5, 1] });

// error path
const q = new V.Pose();
check(!q.setPoints([0, 0, 0], [0, 0, 0], false), 'mismatched sizes rejected');
check(!q.compute('NOPE').ok, 'unknown method rejected');
q.delete();

console.log(failed ? `FAILED (${failed})` : 'OK');
process.exit(failed ? 1 : 0);
