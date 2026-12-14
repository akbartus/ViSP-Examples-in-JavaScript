// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: TemplateTracker of wasm/visp_mbt.js. A synthetic textured plane is warped by known
// homographies (or affine maps); a rectangle (two triangles) is tracked and its tracked corners are
// compared with the true warped corners (must stay below 1 px).
// Usage: node wasm/test_tt.mjs
import createViSP from './visp_mbt.js';

const V = await createViSP();
const W = 320, H = 240, N = 25;
let failed = 0;
const check = (cond, msg) => { if (!cond) { failed++; console.log('  FAIL', msg); } };

// Continuous texture: two octaves of value noise with smoothstep interpolation (deterministic).
let seed = 12345;
const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
const octave = (cell) => {
  const gw = Math.ceil(W * 2 / cell) + 2, gh = Math.ceil(H * 2 / cell) + 2, g = new Float64Array(gw * gh).map(rnd);
  return (x, y) => {
    x = x / cell + gw / 4; y = y / cell + gh / 4;
    const i = Math.max(0, Math.min(gw - 2, Math.floor(x))), j = Math.max(0, Math.min(gh - 2, Math.floor(y)));
    const s = (t) => t * t * (3 - 2 * t), fx = s(Math.min(1, Math.max(0, x - i))), fy = s(Math.min(1, Math.max(0, y - j)));
    const a = g[j * gw + i], b = g[j * gw + i + 1], c = g[(j + 1) * gw + i], d = g[(j + 1) * gw + i + 1];
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
  };
};
const o1 = octave(18), o2 = octave(7);
const tex = (x, y) => 30 + 140 * o1(x, y) + 70 * o2(x, y);

const apply = (M, u, v) => { const w = M[6] * u + M[7] * v + M[8]; return [(M[0] * u + M[1] * v + M[2]) / w, (M[3] * u + M[4] * v + M[5]) / w]; };
function inv3(m) {
  const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d].map((x) => x / det);
}
// current image = texture seen through H (reference pixel -> current pixel)
function render(Hm) {
  const Hi = inv3(Hm), img = new Uint8Array(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const [x, y] = apply(Hi, u, v);
    img[v * W + u] = Math.round(tex(x, y));
  }
  return img;
}
// Smooth motion about the image centre: rotation, scale, translation (+ perspective for homographies).
function motion(k, persp) {
  const t = k / N, ang = 0.25 * t, sc = 1 + 0.15 * Math.sin(2 * t), tx = 18 * t, ty = -10 * t;
  const cu = 160, cv = 120, c = Math.cos(ang) * sc, s = Math.sin(ang) * sc;
  const g = persp ? 4e-4 * t : 0, h = persp ? -3e-4 * t : 0;
  // A = T(c + t) * [R*s] * T(-c), then perspective row about the centre
  const A = [c, -s, cu + tx - c * cu + s * cv, s, c, cv + ty - s * cu - c * cv, 0, 0, 1];
  const P = [1, 0, 0, 0, 1, 0, g, h, 1 - g * cu - h * cv];
  const m = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) for (let k2 = 0; k2 < 3; k2++) m[r * 3 + q] += P[r * 3 + k2] * A[k2 * 3 + q];
  return m.map((x) => x / m[8]);
}

const rect = [110, 70, 210, 70, 210, 170, 110, 170]; // u, v of the 4 corners
const tri = [110, 70, 210, 70, 210, 170, 210, 170, 110, 170, 110, 70]; // as two triangles
const I0 = render([1, 0, 0, 0, 1, 0, 0, 0, 1]);

for (const [type, warp] of [['SSD_INVERSE_COMPOSITIONAL', 'HOMOGRAPHY'], ['SSD_FORWARD_COMPOSITIONAL', 'HOMOGRAPHY'],
  ['ZNCC_INVERSE_COMPOSITIONAL', 'HOMOGRAPHY'], ['SSD_INVERSE_COMPOSITIONAL', 'AFFINE'], ['ZNCC_INVERSE_COMPOSITIONAL', 'AFFINE']]) {
  const persp = warp === 'HOMOGRAPHY';
  const t = new V.TemplateTracker();
  check(t.setType(type, warp), 'setType ' + t.getLastError());
  t.setSampling(2, 2);
  t.setLambda(0.001);
  t.setIterationMax(200);
  t.setPyramidal(2, 1);
  let ok = t.init(I0, W, H, tri, false);
  check(ok, `${type}/${warp} init: ${t.getLastError()}`);
  let worst = 0, total = 0, iters = 0;
  for (let k = 1; k <= N && ok; k++) {
    const Hm = motion(k, persp), img = render(Hm);
    const t0 = performance.now();
    if (!t.track(img, W, H)) { check(false, `${type}/${warp} frame ${k}: ${t.getLastError()}`); ok = false; break; }
    total += performance.now() - t0;
    iters += t.getNbIteration();
    const c = t.getCorners();
    for (let i = 0; i < 4; i++) {
      const [u, v] = apply(Hm, rect[2 * i], rect[2 * i + 1]);
      worst = Math.max(worst, Math.hypot(c[2 * i] - u, c[2 * i + 1] - v));
    }
  }
  const Hest = t.getHomography(), Htrue = motion(N, persp);
  console.log(`${type.padEnd(27)} ${warp.padEnd(10)} params ${t.getNbParam()}  worst corner error ${worst.toFixed(3)} px  ` +
    `${(total / N).toFixed(1)} ms/frame  ${(iters / N).toFixed(1)} it/frame  ` +
    `H[0..2] est ${[...Hest].slice(0, 3).map((x) => x.toFixed(3)).join(',')} true ${Htrue.slice(0, 3).map((x) => x.toFixed(3)).join(',')}`);
  check(ok && worst < 1, `${type}/${warp}: corner error ${worst.toFixed(3)} px >= 1`);
  t.delete();
}

console.log(failed ? `FAILED (${failed})` : 'OK');
process.exit(failed ? 1 : 0);
