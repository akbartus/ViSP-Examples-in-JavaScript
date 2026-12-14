// SPDX-License-Identifier: GPL-3.0-or-later
// Node test: moving-edges line (MeLine) and ellipse (MeEllipse) trackers of wasm/visp_mbt.js on
// synthetic frames (dark shape on a light background, moving a few pixels per frame).
// Usage: node wasm/test_me.mjs
import createViSP from './visp_mbt.js';

const V = await createViSP();
const W = 320, H = 240, N = 30, BG = 200, FG = 40;
let failed = 0;
const check = (cond, msg) => { if (!cond) { failed++; console.log('  FAIL', msg); } };

// Anti-aliased rendering: coverage = clamp(0.5 - signedDistance, 0, 1), sampled at the pixel centre
// (pixel u spans [u, u+1)). With this convention ViSP's moving-edge positions match the drawn
// geometry; sampling at integer coordinates instead shifts the results by about +0.5 px.
function render(sd) {
  const img = new Uint8Array(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const c = Math.min(1, Math.max(0, 0.5 - sd(u + 0.5, v + 0.5)));
    img[v * W + u] = Math.round(BG + (FG - BG) * c);
  }
  return img;
}

// ---- line: a 4-px-wide dark band through (cu, cv) with direction angle a --------------------------
{
  console.log('MeLine');
  const lineAt = (k) => ({ cu: 160 + 2 * k, cv: 120 + 1 * k, a: (30 + 0.5 * k) * Math.PI / 180 });
  const frame = ({ cu, cv, a }) => {
    const nu = -Math.sin(a), nv = Math.cos(a);
    return render((u, v) => Math.abs((u - cu) * nu + (v - cv) * nv) - 2);
  };
  const t = new V.MeLine();
  t.setMe(15, 20, 5, 5);
  // init on one edge of the band (the band's upper edge, offset 2 px along the normal)
  const L0 = lineAt(0), nu0 = -Math.sin(L0.a), nv0 = Math.cos(L0.a), du = Math.cos(L0.a), dv = Math.sin(L0.a);
  const eu = L0.cu - 2 * nu0, ev = L0.cv - 2 * nv0;
  const ok = t.init(frame(L0), W, H, eu - 80 * du, ev - 80 * dv, eu + 80 * du, ev + 80 * dv);
  check(ok, 'init: ' + t.getLastError());
  let worst = 0, worstAng = 0;
  for (let k = 1; k < N && ok; k++) {
    const L = lineAt(k);
    const t0 = performance.now();
    const tr = t.track(frame(L), W, H);
    const ms = performance.now() - t0;
    if (!tr) { check(false, `frame ${k}: ${t.getLastError()}`); break; }
    const r = t.getLine();
    const nu = -Math.sin(L.a), nv = Math.cos(L.a);
    // distance of both tracked extremities to the true upper edge
    const d = (u, v) => Math.abs((u - L.cu) * nu + (v - L.cv) * nv + 2);
    const e = Math.max(d(r.u1, r.v1), d(r.u2, r.v2));
    let ang = Math.abs(Math.atan2(r.v2 - r.v1, r.u2 - r.u1) - L.a) % Math.PI;
    ang = Math.min(ang, Math.PI - ang) * 180 / Math.PI;
    worst = Math.max(worst, e); worstAng = Math.max(worstAng, ang);
    if (k % 5 === 0 || k === N - 1)
      console.log(`  frame ${k}: rho ${r.rho.toFixed(2)} theta ${(r.theta * 180 / Math.PI).toFixed(2)} deg, ` +
        `ends (${r.u1.toFixed(1)},${r.v1.toFixed(1)})-(${r.u2.toFixed(1)},${r.v2.toFixed(1)}), ` +
        `edge dist ${e.toFixed(2)} px, angle err ${ang.toFixed(2)} deg, ${r.nbPoints} sites, ${ms.toFixed(1)} ms`);
  }
  const sites = t.getSites();
  check(sites.length >= 3 * 10 && sites.length % 3 === 0, `sites array ${sites.length}`);
  check(worst < 0.75, `line edge distance ${worst.toFixed(2)} px >= 1`);
  check(worstAng < 1.0, `line angle error ${worstAng.toFixed(2)} deg >= 1`);
  console.log(`  worst edge distance ${worst.toFixed(3)} px, worst angle error ${worstAng.toFixed(3)} deg`);
  t.delete();
}

// ---- ellipse: filled dark ellipse, centre moving, axes and orientation changing ------------------
{
  console.log('MeEllipse');
  const elAt = (k) => ({ uc: 140 + 2 * k, vc: 110 + 1.5 * k, a: 70 + 0.3 * k, b: 45 - 0.2 * k, e: (20 + k) * Math.PI / 180 });
  const sdEl = ({ uc, vc, a, b, e }) => (u, v) => {
    const x = (u - uc) * Math.cos(e) + (v - vc) * Math.sin(e), y = -(u - uc) * Math.sin(e) + (v - vc) * Math.cos(e);
    const r = Math.hypot(x / a, y / b);
    return (r - 1) * Math.min(a, b) * (r > 0 ? 1 : 0); // approx. signed distance, exact enough at the edge
  };
  const t = new V.MeEllipse();
  t.setMe(15, 20, 5, 5);
  const E0 = elAt(0);
  const pts = [];
  for (let i = 0; i < 5; i++) {
    const th = i * 2 * Math.PI / 5 + 0.3;
    const x = E0.a * Math.cos(th), y = E0.b * Math.sin(th);
    pts.push(E0.uc + x * Math.cos(E0.e) - y * Math.sin(E0.e), E0.vc + x * Math.sin(E0.e) + y * Math.cos(E0.e));
  }
  const ok = t.init(render(sdEl(E0)), W, H, pts, false);
  check(ok, 'init: ' + t.getLastError());
  let worstC = 0, worstAx = 0;
  for (let k = 1; k < N && ok; k++) {
    const E = elAt(k);
    const t0 = performance.now();
    if (!t.track(render(sdEl(E)), W, H)) { check(false, `frame ${k}: ${t.getLastError()}`); break; }
    const ms = performance.now() - t0;
    const r = t.getEllipse();
    const ec = Math.hypot(r.uc - E.uc, r.vc - E.vc);
    const ea = Math.max(Math.abs(r.a - E.a), Math.abs(r.b - E.b));
    worstC = Math.max(worstC, ec); worstAx = Math.max(worstAx, ea);
    if (k % 5 === 0 || k === N - 1)
      console.log(`  frame ${k}: centre (${r.uc.toFixed(2)},${r.vc.toFixed(2)}) true (${E.uc.toFixed(1)},${E.vc.toFixed(1)}), ` +
        `a ${r.a.toFixed(2)}/${E.a.toFixed(1)} b ${r.b.toFixed(2)}/${E.b.toFixed(1)} e ${(r.e * 180 / Math.PI).toFixed(1)}/${(E.e * 180 / Math.PI).toFixed(1)} deg, ` +
        `n20 ${r.n20.toFixed(1)} n11 ${r.n11.toFixed(1)} n02 ${r.n02.toFixed(1)}, ${r.nbPoints} sites, ${ms.toFixed(1)} ms`);
  }
  check(t.getSites().length > 30, 'ellipse sites');
  check(worstC < 0.75, `ellipse centre error ${worstC.toFixed(2)} px >= 1`);
  check(worstAx < 0.75, `ellipse axis error ${worstAx.toFixed(2)} px >= 1`);
  console.log(`  worst centre error ${worstC.toFixed(3)} px, worst axis error ${worstAx.toFixed(3)} px`);
  t.delete();
}

console.log(failed ? `FAILED (${failed})` : 'OK');
process.exit(failed ? 1 : 0);
