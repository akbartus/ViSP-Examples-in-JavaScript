// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: blob tracker DotBlob (vpDot2) of wasm/visp_mbt.js on synthetic frames: dark disks on a
// light background, one tracked while it moves; then automatic blob search.
// Usage: node wasm/test_blob.mjs
import createViSP from './visp_mbt.js';

const V = await createViSP();
const W = 320, H = 240, N = 30, BG = 210, FG = 30;
let failed = 0;
const check = (cond, msg) => { if (!cond) { failed++; console.log('  FAIL', msg); } };

// disks: [{u, v, r}] drawn anti-aliased, pixel (u, v) sampled at integer coordinates (vpDot2 reports
// centres of gravity in that convention).
function render(disks) {
  const img = new Uint8Array(W * H).fill(BG);
  for (const { u: cu, v: cv, r } of disks)
    for (let v = Math.max(0, Math.floor(cv - r - 2)); v < Math.min(H, cv + r + 2); v++)
      for (let u = Math.max(0, Math.floor(cu - r - 2)); u < Math.min(W, cu + r + 2); u++) {
        const c = Math.min(1, Math.max(0, 0.5 - (Math.hypot(u - cu, v - cv) - r)));
        img[v * W + u] = Math.min(img[v * W + u], Math.round(BG + (FG - BG) * c));
      }
  return img;
}

// ---- tracking --------------------------------------------------------------------------------------
console.log('DotBlob tracking');
const R = 12;
const moving = (k) => ({ u: 80 + 3 * k + 0.3, v: 70 + 2 * k + 0.7, r: R });
const fixed = [{ u: 250, v: 60, r: R }, { u: 250, v: 190, r: R }, { u: 60, v: 200, r: R }];
const d = new V.DotBlob();
const m0 = moving(0);
let ok = d.initTracking(render([m0, ...fixed]), W, H, m0.u, m0.v, 0);
check(ok, 'initTracking: ' + d.getLastError());
let worst = 0, worstArea = 0;
for (let k = 1; k < N && ok; k++) {
  const m = moving(k);
  const t0 = performance.now();
  if (!d.track(render([m, ...fixed]), W, H)) { check(false, `frame ${k}: ${d.getLastError()}`); break; }
  const ms = performance.now() - t0;
  const c = d.getCog(), a = d.getArea(), bb = d.getBBox();
  const e = Math.hypot(c.u - m.u, c.v - m.v), ea = Math.abs(a - Math.PI * R * R) / (Math.PI * R * R);
  worst = Math.max(worst, e); worstArea = Math.max(worstArea, ea);
  if (k % 10 === 0 || k === N - 1)
    console.log(`  frame ${k}: cog (${c.u.toFixed(2)},${c.v.toFixed(2)}) true (${m.u.toFixed(1)},${m.v.toFixed(1)}) ` +
      `err ${e.toFixed(3)} px, area ${a.toFixed(1)} (true ${(Math.PI * R * R).toFixed(1)}), ` +
      `bbox ${bb.left},${bb.top} ${bb.width}x${bb.height}, ${ms.toFixed(2)} ms`);
}
const mo = d.getMoments(), gl = d.getGrayLevels();
console.log(`  moments n20 ${mo.n20.toFixed(2)} n11 ${mo.n11.toFixed(2)} n02 ${mo.n02.toFixed(2)} ` +
  `(disk of the measured area: r^2/4 = ${(d.getArea() / Math.PI / 4).toFixed(2)}), gray levels ${gl.min}..${gl.max} mean ${gl.mean.toFixed(1)}, ` +
  `${d.getEdges().length / 2} contour points`);
check(worst < 0.5, `cog error ${worst.toFixed(3)} px >= 0.5`);
// vpDot2's area is that of the contour polygon through the border pixels (binary segmentation by gray
// level), i.e. about pi (R - 0.5)^2 for an anti-aliased disk of radius R.
check(worstArea < 0.15, `area error ${(100 * worstArea).toFixed(1)} % >= 15 %`);
const rEff = Math.sqrt(d.getArea() / Math.PI);
check(Math.abs(mo.n20 - rEff * rEff / 4) < 1 && Math.abs(mo.n02 - rEff * rEff / 4) < 1 && Math.abs(mo.n11) < 1,
  'moments of a disk (n20 = n02 = r^2/4, n11 = 0)');
console.log(`  worst cog error ${worst.toFixed(3)} px, worst area error ${(100 * worstArea).toFixed(2)} %`);

// ---- search: similar blobs to the tracked one ------------------------------------------------------
console.log('DotBlob searchDotsInArea');
const last = moving(N - 1), img = render([last, ...fixed]);
const t0 = performance.now();
const found = d.searchDotsInArea(img, W, H, 0, 0, 0, 0);
console.log(`  learned from tracked blob: ${found.length} found in ${(performance.now() - t0).toFixed(1)} ms: ` +
  found.map((f) => `(${f.u.toFixed(1)},${f.v.toFixed(1)}) area ${f.area.toFixed(0)}`).join(' '));
const near = (list, p) => list.some((f) => Math.hypot(f.u - p.u, f.v - p.v) < 1);
check(fixed.every((p) => near(found, p)), 'all three other disks found');
d.delete();

// ---- search with an explicit model (no tracked blob), sub-area --------------------------------------
const s = new V.DotBlob();
s.setModel(2 * R, 2 * R, Math.PI * R * R, 0, 120);
s.setPrecision(0.8, 0.65, 0.65);
const all = s.searchDotsInArea(img, W, H, 0, 0, 0, 0);
const right = s.searchDotsInArea(img, W, H, 200, 0, 120, 240);
console.log(`  model search: whole image ${all.length}, right part ${right.length}` + (s.getLastError() ? ' ' + s.getLastError() : ''));
check(all.length === 4 && [last, ...fixed].every((p) => near(all, p)), 'model search finds the four disks');
check(right.length === 2, 'sub-area search finds two disks');
s.delete();

console.log(failed ? `FAILED (${failed})` : 'OK');
process.exit(failed ? 1 : 0);
