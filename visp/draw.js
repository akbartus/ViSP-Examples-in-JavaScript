/*
 * Canvas 2D drawing helpers: model wireframe, visible / hidden edges, object frame axes.
 * Follows the conventions of ViSP's vpMbTracker::display() and vpDisplay::displayFrame()
 * (https://github.com/lagadic/visp): x axis red, y axis green, z axis blue.
 * Copyright (C) 2026 Akbar S, GNU GPL v3 or later (see LICENSE).
 */

import { vpMeterPixelConversion } from './camera.js';

/** Draw an image (HTMLImageElement / ImageBitmap / canvas) to fill the context's canvas. */
export function drawImage(ctx, img) {
  ctx.drawImage(img, 0, 0, ctx.canvas.width, ctx.canvas.height);
}

function segment(ctx, u1, v1, u2, v2) {
  ctx.beginPath();
  ctx.moveTo(u1, v1);
  ctx.lineTo(u2, v2);
  ctx.stroke();
}

/**
 * Draw the model edges. Call model.computeVisibility(cMo, cam, w, h) first.
 * @param {CanvasRenderingContext2D} ctx
 * @param {import('./model.js').vpMbEdgeModel} model
 * @param {object} opts {visibleColor='#00e000', hiddenColor='rgba(255,60,60,.75)', lineWidth=2,
 *                       showHidden=true, hiddenDash=[4, 4]}
 * @returns {{visible: number, hidden: number}} number of drawn segments
 */
export function drawModelEdges(ctx, model, cMo, cam, width, height, opts = {}) {
  const o = { visibleColor: '#00e000', hiddenColor: 'rgba(255,60,60,0.75)', lineWidth: 2, showHidden: true, hiddenDash: [4, 4], ...opts };
  const edges = model.getProjectedEdges(cMo, cam, width, height, o.showHidden);
  const count = { visible: 0, hidden: 0 };
  ctx.save();
  ctx.lineCap = 'round';
  // hidden first so visible edges are on top
  for (const pass of [false, true]) {
    ctx.strokeStyle = pass ? o.visibleColor : o.hiddenColor;
    ctx.lineWidth = pass ? o.lineWidth : Math.max(1, o.lineWidth - 1);
    ctx.setLineDash(pass ? [] : o.hiddenDash);
    for (const e of edges) {
      if (e.visible !== pass) continue;
      segment(ctx, e.u1, e.v1, e.u2, e.v2);
      count[pass ? 'visible' : 'hidden']++;
    }
  }
  ctx.restore();
  return count;
}

/** Draw every polygon outline (clipped) regardless of visibility, in one colour. */
export function drawWireframe(ctx, model, cMo, cam, color = '#ffd400', lineWidth = 1) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  for (const poly of model.faces.getPolygon()) {
    const roi = poly.getRoiClipped(cam, cMo);
    if (roi.length < 2) continue;
    ctx.beginPath();
    ctx.moveTo(roi[0].u, roi[0].v);
    for (let i = 1; i < roi.length; i++) ctx.lineTo(roi[i].u, roi[i].v);
    if (roi.length > 2) ctx.closePath();
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * vpDisplay::displayFrame(): object frame axes of length `size` (metres) at pose cMo.
 * Axes behind the camera (Z <= near) are skipped.
 */
export function drawFrame(ctx, cMo, cam, size = 0.05, lineWidth = 2, near = 1e-3) {
  const o = cMo.applyToPoint([0, 0, 0]);
  if (o[2] <= near) return;
  const proj = (P) => vpMeterPixelConversion.convertPoint(cam, P[0] / P[2], P[1] / P[2]);
  const ip0 = proj(o);
  const axes = [[[size, 0, 0], '#ff2020', 'x'], [[0, size, 0], '#20d020', 'y'], [[0, 0, size], '#2060ff', 'z']];
  ctx.save();
  ctx.lineWidth = lineWidth;
  ctx.font = '12px sans-serif';
  for (const [a, color, label] of axes) {
    const P = cMo.applyToPoint(a);
    if (P[2] <= near) continue;
    const ip = proj(P);
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    segment(ctx, ip0.u, ip0.v, ip.u, ip.v);
    const ang = Math.atan2(ip.v - ip0.v, ip.u - ip0.u);
    ctx.beginPath();
    ctx.moveTo(ip.u, ip.v);
    ctx.lineTo(ip.u - 8 * Math.cos(ang - 0.4), ip.v - 8 * Math.sin(ang - 0.4));
    ctx.lineTo(ip.u - 8 * Math.cos(ang + 0.4), ip.v - 8 * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.fillText(label, ip.u + 4, ip.v - 4);
  }
  ctx.restore();
}

/** Draw image points [{u, v}] as small crosses. */
export function drawPoints(ctx, pts, color = '#00c8ff', size = 3) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  for (const p of pts) {
    segment(ctx, p.u - size, p.v, p.u + size, p.v);
    segment(ctx, p.u, p.v - size, p.u, p.v + size);
  }
  ctx.restore();
}
