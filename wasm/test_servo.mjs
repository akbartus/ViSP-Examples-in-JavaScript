// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: Servo (vpServo simulator core) of wasm/visp_mbt.js. 4-point IBVS and PBVS from the
// initial/desired poses of ViSP's tutorial-ibvs-4pts.cpp; the error norm must drop below 1e-3 within a
// few hundred iterations and the final pose must reach the desired pose.
// Usage: node wasm/test_servo.mjs
import createViSP from './visp_mbt.js';

const V = await createViSP();
let failed = 0;
const check = (cond, msg) => { if (!cond) { failed++; console.log('  FAIL', msg); } };

const DT = 0.04, MAX = 500, EPS = 1e-3;
// cdMo = (0, 0, 0.75, 0, 0, 0) is the binding's default; check final pose against it.
function poseDiff(A, B) {
  const dt = Math.hypot(A[3] - B[3], A[7] - B[7], A[11] - B[11]);
  let tr = 0;
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) tr += A[4 * r + c] * B[4 * r + c];
  return [dt * 1000, Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2))) * 180 / Math.PI];
}

const cases = [
  ['IBVS', 'CURRENT', ['const', 1.0]],
  ['IBVS', 'DESIRED', ['const', 1.0]],
  ['IBVS', 'MEAN', ['const', 1.0]],
  ['IBVS', 'CURRENT', ['adaptive', 4, 0.4, 30]],
  ['PBVS', 'CURRENT', ['const', 1.0]],
  ['PBVS', 'DESIRED', ['adaptive', 4, 0.4, 30]],
];
for (const [mode, L, gain] of cases) {
  const s = new V.Servo();
  check(s.setMode(mode) && s.setInteractionMatrixType(L), s.getLastError());
  if (gain[0] === 'const') s.setLambda(gain[1]); else s.setAdaptiveLambda(gain[1], gain[2], gain[3]);
  const t0 = performance.now();
  let it = 0, e0 = 0, last;
  for (; it < MAX; it++) {
    last = s.step(DT);
    if (!last) { check(false, `${mode} step: ${s.getLastError()}`); break; }
    if (it === 0) e0 = last.errorNorm;
    if (last.errorNorm < EPS) break;
  }
  const ms = performance.now() - t0;
  const [dt, dr] = poseDiff(s.getPose(), s.getDesiredPose());
  const pts = s.getImagePoints();
  const pe = Math.max(...pts.current.map((x, i) => Math.abs(x - pts.desired[i])));
  const g = gain[0] === 'const' ? `lambda ${gain[1]}` : `adaptive(${gain.slice(1).join(', ')})`;
  console.log(`${mode} L=${L.padEnd(7)} ${g.padEnd(20)} |e| ${e0.toFixed(4)} -> ${last?.errorNorm.toExponential(2)} ` +
    `in ${it} iterations (${(ms / Math.max(1, it)).toFixed(3)} ms/it); final pose error ${dt.toFixed(3)} mm, ` +
    `${dr.toFixed(4)} deg; max image-point error ${pe.toExponential(2)}; last v [${[...last.v].map((x) => x.toExponential(1)).join(' ')}]`);
  check(last && last.errorNorm < EPS && it < MAX, `${mode}/${L}: no convergence (${last?.errorNorm})`);
  check(dt < 2 && dr < 0.2, `${mode}/${L}: final pose ${dt.toFixed(2)} mm ${dr.toFixed(3)} deg off`);
  s.delete();
}

// run() helper in C++ (same loop), custom points/poses, computeControlLaw without moving
{
  const s = new V.Servo();
  s.setPoints([-0.05, -0.05, 0, 0.05, -0.05, 0, 0.05, 0.05, 0, -0.05, 0.05, 0.02]);
  const id = (x, y, z) => [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1];
  s.setPose(id(0.05, 0.03, 0.8));
  s.setDesiredPose(id(0, 0, 0.5));
  s.setLambda(1);
  const v = s.computeControlLaw();
  check(v && v.length === 6 && s.getError().length === 8, 'computeControlLaw / getError sizes');
  const r = s.run(DT, MAX, EPS);
  console.log(`run(): custom 4 points, ${r.iterations} iterations, |e| ${r.errorNorm.toExponential(2)}, converged ${r.converged}`);
  check(r.converged, 'run() converged');
  check(!s.setMode('XYZ'), 'bad mode rejected');
  s.delete();
}

console.log(failed ? `FAILED (${failed})` : 'OK');
process.exit(failed ? 1 : 0);
