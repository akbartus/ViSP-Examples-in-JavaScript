/*
 * ViSP, open source Visual Servoing Platform software.
 * Copyright (C) 2005 - 2026 by Inria. All rights reserved.
 *
 * This software is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 * See the file LICENSE.txt at the root directory of this source
 * distribution for additional information about the GNU GPL.
 *
 * For using ViSP with software that can not be combined with the GNU
 * GPL, please contact Inria about acquiring a ViSP Professional
 * Edition License.
 *
 * See https://visp.inria.fr for more information.
 *
 * This software was developed at:
 * Inria Rennes - Bretagne Atlantique
 * Campus Universitaire de Beaulieu
 * 35042 Rennes Cedex
 * France
 *
 * If you have questions regarding the use of this file, please contact
 * Inria at visp@inria.fr
 *
 * This file is provided AS IS with NO WARRANTY OF ANY KIND, INCLUDING THE
 * WARRANTY OF DESIGN, MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE.
 *
 * Description:
 * Model polygons and lines in the object frame: back-face visibility with hysteresis, near/far/FOV
 * clipping and projection of the visible edges.
 *
 * Ported to JavaScript from ViSP (https://github.com/lagadic/visp):
 *   modules/core/src/tools/geometry/vpPolygon3D.cpp
 *   modules/tracker/mbt/src/vpMbtPolygon.cpp
 *   modules/tracker/mbt/include/visp3/mbt/vpMbHiddenFaces.h
 *   modules/tracker/mbt/src/edge/vpMbtDistanceLine.cpp (buildFrom, addPolygon, getModelForDisplay)
 *   modules/tracker/mbt/src/edge/vpMbEdgeTracker.cpp (addLine, initFaceFromCorners, initFaceFromLines,
 *     visibleFace, line visibility rule of initMovingEdge)
 *   modules/tracker/mbt/src/vpMbTracker.cpp (addPolygon clipping setup, samePoint)
 *
 * JavaScript port Copyright (C) 2026 Akbar S; derived work, GPL-3.0-or-later. Changes: translated to JavaScript.
 * Other changes: no Ogre or scan-line visibility, no multi-scale line lists, no moving edges /
 * interaction matrices (those come from the tracker); vpMbEdgeModel gathers the model-holding part of
 * vpMbTracker/vpMbEdgeTracker; vpPoint keeps only oX..oZ, X..Z, x, y.
 */

import { vpMath } from './math.js';
import { vpMeterPixelConversion } from './camera.js';

// ---------------------------------------------------------------------------------------------------------
// vpPoint (only what the model needs): object frame oX..oZ, camera frame X..Z, normalised x, y.
// ---------------------------------------------------------------------------------------------------------

export class vpPoint {
  constructor(oX = 0, oY = 0, oZ = 0) {
    this.oX = oX; this.oY = oY; this.oZ = oZ;
    this.X = 0; this.Y = 0; this.Z = 0;
    this.x = 0; this.y = 0;
  }
  static from(p) { return new vpPoint(p[0], p[1], p[2]); }
  clone() { return Object.assign(new vpPoint(), this); }
  setWorldCoordinates(oX, oY, oZ) { this.oX = oX; this.oY = oY; this.oZ = oZ; }
  /** cP = cMo * oP */
  changeFrame(cMo) {
    const d = cMo.data;
    this.X = d[0] * this.oX + d[1] * this.oY + d[2] * this.oZ + d[3];
    this.Y = d[4] * this.oX + d[5] * this.oY + d[6] * this.oZ + d[7];
    this.Z = d[8] * this.oX + d[9] * this.oY + d[10] * this.oZ + d[11];
  }
  /** Perspective projection x = X/Z, y = Y/Z. */
  projection() { this.x = this.X / this.Z; this.y = this.Y / this.Z; }
}

// ---------------------------------------------------------------------------------------------------------
// vpPolygon3D
// ---------------------------------------------------------------------------------------------------------

export class vpPolygon3D {
  static NO_CLIPPING = 0;
  static NEAR_CLIPPING = 1;
  static FAR_CLIPPING = 2;
  static LEFT_CLIPPING = 4;
  static RIGHT_CLIPPING = 8;
  static UP_CLIPPING = 16;
  static DOWN_CLIPPING = 32;
  static FOV_CLIPPING = 60;
  static ALL_CLIPPING = 63;

  constructor() {
    this.nbpt = 0;
    this.p = [];
    this.polyClipped = []; // [{point: vpPoint, flag}]
    this.clippingFlag = vpPolygon3D.NO_CLIPPING;
    this.distNearClip = 0.001;
    this.distFarClip = 100.0;
  }
  setNbPoint(nb) { this.nbpt = nb; this.p = Array.from({ length: nb }, () => new vpPoint()); }
  getNbPoint() { return this.nbpt; }
  addPoint(n, P) { this.p[n] = P instanceof vpPoint ? P.clone() : vpPoint.from(P); }
  getPoint(i) { return this.p[i]; }
  setClipping(flags) { this.clippingFlag = flags; }
  getClipping() { return this.clippingFlag; }
  setNearClippingDistance(d) { this.distNearClip = d; this.clippingFlag |= vpPolygon3D.NEAR_CLIPPING; }
  setFarClippingDistance(d) { this.distFarClip = d; this.clippingFlag |= vpPolygon3D.FAR_CLIPPING; }

  changeFrame(cMo) {
    for (let i = 0; i < this.nbpt; i++) { this.p[i].changeFrame(cMo); this.p[i].projection(); }
  }

  /** Clip the polygon against near/far planes (and FOV planes when cam.computeFov() was called). */
  computePolygonClipped(cam) {
    this.polyClipped = [];
    let fovNormals = [];
    let polyClippedTemp = [];
    let polyClippedTemp2 = [];
    if (cam.isFovComputed() && this.clippingFlag > 3) fovNormals = cam.getFovNormals();
    for (let i = 0; i < this.nbpt; i++) {
      this.p[i % this.nbpt].projection();
      polyClippedTemp.push({ point: this.p[i % this.nbpt].clone(), flag: vpPolygon3D.NO_CLIPPING });
    }
    if (this.clippingFlag !== vpPolygon3D.NO_CLIPPING) {
      for (let i = 1; i < 64; i *= 2) {
        if ((this.clippingFlag & i) === i || (this.clippingFlag > vpPolygon3D.FAR_CLIPPING && i === 1)) {
          if (i > vpPolygon3D.FAR_CLIPPING && !cam.isFovComputed()) continue;
          const n = polyClippedTemp.length;
          for (let j = 0; j < n; j++) {
            const r = {
              p1: polyClippedTemp[j].point.clone(),
              p2: polyClippedTemp[(j + 1) % n].point.clone(),
              f1: polyClippedTemp[j].flag,
              f2: polyClippedTemp[(j + 1) % n].flag,
            };
            const p2ClippedInfoBefore = r.f2;
            let problem = true;
            switch (i) {
              case 1: problem = !this.getClippedPointsDistance(r, i, this.distNearClip); break;
              case 2: problem = !this.getClippedPointsDistance(r, i, this.distFarClip); break;
              case 4: problem = !this.getClippedPointsFovGeneric(r, fovNormals[0], vpPolygon3D.LEFT_CLIPPING); break;
              case 8: problem = !this.getClippedPointsFovGeneric(r, fovNormals[1], vpPolygon3D.RIGHT_CLIPPING); break;
              case 16: problem = !this.getClippedPointsFovGeneric(r, fovNormals[2], vpPolygon3D.UP_CLIPPING); break;
              case 32: problem = !this.getClippedPointsFovGeneric(r, fovNormals[3], vpPolygon3D.DOWN_CLIPPING); break;
            }
            if (!problem) {
              r.p1.projection();
              polyClippedTemp2.push({ point: r.p1, flag: r.f1 });
              if (r.f2 !== p2ClippedInfoBefore) {
                r.p2.projection();
                polyClippedTemp2.push({ point: r.p2, flag: r.f2 });
              }
              if (this.nbpt === 2) {
                if (r.f2 === p2ClippedInfoBefore) {
                  r.p2.projection();
                  polyClippedTemp2.push({ point: r.p2, flag: r.f2 });
                }
                break;
              }
            }
          }
          polyClippedTemp = polyClippedTemp2;
          polyClippedTemp2 = [];
        }
      }
    }
    this.polyClipped = polyClippedTemp;
  }

  /** r = {p1, p2, f1, f2} modified in place. Returns false if the segment is entirely clipped. */
  getClippedPointsFovGeneric(r, normal, flag) {
    const n1 = Math.hypot(r.p1.X, r.p1.Y, r.p1.Z), n2 = Math.hypot(r.p2.X, r.p2.Y, r.p2.Z);
    if ((this.clippingFlag & flag) === flag) {
      const beta1 = Math.acos((r.p1.X * normal[0] + r.p1.Y * normal[1] + r.p1.Z * normal[2]) / n1);
      const beta2 = Math.acos((r.p2.X * normal[0] + r.p2.Y * normal[1] + r.p2.Z * normal[2]) / n2);
      if (beta1 < Math.PI / 2.0 && beta2 < Math.PI / 2.0) return false;
      else if (beta1 < Math.PI / 2.0 || beta2 < Math.PI / 2.0) {
        const p1 = r.p1, p2 = r.p2;
        let t = -(normal[0] * p1.X + normal[1] * p1.Y + normal[2] * p1.Z);
        t /= normal[0] * (p2.X - p1.X) + normal[1] * (p2.Y - p1.Y) + normal[2] * (p2.Z - p1.Z);
        const pc = new vpPoint();
        pc.X = (p2.X - p1.X) * t + p1.X;
        pc.Y = (p2.Y - p1.Y) * t + p1.Y;
        pc.Z = (p2.Z - p1.Z) * t + p1.Z;
        if (beta1 < Math.PI / 2.0) { r.f1 |= flag; r.p1 = pc; } else { r.f2 |= flag; r.p2 = pc; }
      }
    }
    return true;
  }

  getClippedPointsDistance(r, flag, distance) {
    const far = flag === vpPolygon3D.FAR_CLIPPING;
    const z1 = r.p1.Z, z2 = r.p2.Z;
    const test1 = far ? z1 > distance && z2 > distance : z1 < distance && z2 < distance;
    const test2 = far ? z1 > distance || z2 > distance : z1 < distance || z2 < distance;
    const test3 = far ? z1 > distance : z1 < distance;
    if (test1) return false;
    else if (test2) {
      const t = (distance - z1) / (z2 - z1);
      const pc = new vpPoint();
      pc.X = (r.p2.X - r.p1.X) * t + r.p1.X;
      pc.Y = (r.p2.Y - r.p1.Y) * t + r.p1.Y;
      pc.Z = distance;
      const f = far ? vpPolygon3D.FAR_CLIPPING : vpPolygon3D.NEAR_CLIPPING;
      if (test3) { r.p1 = pc; r.f1 |= f; } else { r.p2 = pc; r.f2 |= f; }
    }
    return true;
  }

  /** Image points {u, v} of the (unclipped) corners; changeFrame() must have been called. */
  getRoi(cam, cMo = null) {
    if (cMo) this.changeFrame(cMo);
    return this.p.map((pt) => vpMeterPixelConversion.convertPoint(cam, pt.x, pt.y));
  }
  /** Image points {u, v, flag} of the clipped polygon. With cMo: changeFrame + computePolygonClipped first. */
  getRoiClipped(cam, cMo = null) {
    if (cMo) { this.changeFrame(cMo); this.computePolygonClipped(cam); }
    return this.polyClipped.map(({ point, flag }) => {
      point.projection();
      const ip = vpMeterPixelConversion.convertPoint(cam, point.x, point.y);
      return { u: ip.u, v: ip.v, flag };
    });
  }
}

/** vpPolygon::getArea() for image points [{u, v}]. */
export function polygonArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length];
    a += p.u * q.v - q.u * p.v;
  }
  return Math.abs(a) / 2;
}

// ---------------------------------------------------------------------------------------------------------
// vpMbtPolygon
// ---------------------------------------------------------------------------------------------------------

export class vpMbtPolygon extends vpPolygon3D {
  constructor() {
    super();
    this.index = -1;
    this.isvisible = false;
    this.isappearing = false;
    this.useLod = false;
    this.minLineLengthThresh = 50.0;
    this.minPolygonAreaThresh = 2500.0;
    this.name = '';
    this.hasOrientation = true;
  }
  getIndex() { return this.index; }
  setIndex(i) { this.index = i; }
  getName() { return this.name; }
  setName(n) { this.name = n; }
  setLod(b) { this.useLod = b; }
  setMinLineLengthThresh(v) { this.minLineLengthThresh = v; }
  setMinPolygonAreaThresh(v) { this.minPolygonAreaThresh = v; }
  setIsPolygonOriented(b) { this.hasOrientation = b; }
  isPolygonOriented() { return this.hasOrientation; }
  isAppearing() { return this.isappearing; }

  /**
   * isVisible() returns the stored flag; isVisible(cMo, alpha, modulo, cam, width, height) runs the
   * angle-based back-face test: visible when the angle between the face normal (Newell) and the
   * direction face-centre -> camera is below alpha (rad).
   */
  isVisible(cMo, alpha, modulo = false, cam = null, width = 0, height = 0) {
    if (cMo === undefined) return this.isvisible;
    this.changeFrame(cMo);
    const lodRoi = () => {
      if (this.clippingFlag > 3) cam.computeFov(width, height);
      this.computePolygonClipped(cam);
      return this.getRoiClipped(cam);
    };
    if (this.nbpt <= 2) {
      if (this.useLod && cam) {
        const roi = lodRoi();
        if (roi.length === 2) {
          const length = Math.hypot(roi[0].u - roi[1].u, roi[0].v - roi[1].v);
          if (length < this.minLineLengthThresh) { this.isvisible = false; this.isappearing = false; return false; }
        }
      }
      this.isvisible = true; // a line is always visible when LOD is not used
      this.isappearing = false;
      return true;
    }
    if (!this.hasOrientation) { this.isvisible = true; this.isappearing = false; return true; }

    // Newell's method for the face normal
    const n = [0, 0, 0];
    for (let i = 0; i < this.nbpt; i++) {
      const c = this.p[i], nx = this.p[(i + 1) % this.nbpt];
      n[0] += (c.Y - nx.Y) * (c.Z + nx.Z);
      n[1] += (c.Z - nx.Z) * (c.X + nx.X);
      n[2] += (c.X - nx.X) * (c.Y + nx.Y);
    }
    const nn = Math.hypot(n[0], n[1], n[2]) || 1;
    const e4 = [0, 0, 0];
    for (let i = 0; i < this.nbpt; i++) { e4[0] += this.p[i].X; e4[1] += this.p[i].Y; e4[2] += this.p[i].Z; }
    for (let k = 0; k < 3; k++) e4[k] = -e4[k] / this.nbpt;
    const en = Math.hypot(e4[0], e4[1], e4[2]) || 1;
    const dot = (e4[0] * n[0] + e4[1] * n[1] + e4[2] * n[2]) / (en * nn);
    const angle = Math.acos(Math.max(-1, Math.min(1, dot)));
    this.lastAngle = angle;

    if (angle < alpha || (modulo && Math.PI - angle < alpha)) {
      this.isvisible = true;
      this.isappearing = false;
      if (this.useLod && cam) {
        const area = polygonArea(lodRoi());
        if (area < this.minPolygonAreaThresh) { this.isappearing = false; this.isvisible = false; return false; }
      }
      return true;
    }
    if (angle < alpha + vpMath.rad(1)) this.isappearing = true;
    else if (modulo && Math.PI - angle < alpha + vpMath.rad(1)) this.isappearing = true;
    else this.isappearing = false;
    this.isvisible = false;
    return false;
  }
}

// ---------------------------------------------------------------------------------------------------------
// vpMbHiddenFaces (no Ogre, no scan-line)
// ---------------------------------------------------------------------------------------------------------

export class vpMbHiddenFaces {
  constructor() { this.Lpol = []; this.nbVisiblePolygon = 0; }
  addPolygon(p) { this.Lpol.push(p); }
  getPolygon() { return this.Lpol; }
  size() { return this.Lpol.length; }
  isVisible(i) { return this.Lpol[i].isVisible(); }
  getNbVisiblePolygon() { return this.nbVisiblePolygon; }

  /**
   * vpMbHiddenFaces::setVisible(width, height, cam, cMo, angleAppears, angleDisappears, changed).
   * Hysteresis: a visible face disappears beyond angleDisappears, a hidden face appears below angleAppears.
   * @returns {{n: number, changed: boolean}}
   */
  setVisible(width, height, cam, cMo, angleAppears, angleDisappears) {
    const st = { changed: false };
    this.nbVisiblePolygon = 0;
    for (let i = 0; i < this.Lpol.length; i++) {
      if (this.computeVisibility(cMo, angleAppears, angleDisappears, st, width, height, cam, i)) this.nbVisiblePolygon++;
    }
    return { n: this.nbVisiblePolygon, changed: st.changed };
  }

  computeVisibility(cMo, angleAppears, angleDisappears, st, width, height, cam, i) {
    const pol = this.Lpol[i];
    pol.changeFrame(cMo);
    pol.isappearing = false;
    if (pol.isVisible()) {
      const testDisappear = !pol.isVisible(cMo, angleDisappears, false, cam, width, height);
      if (testDisappear) { st.changed = true; pol.isvisible = false; } else pol.isvisible = true;
    } else {
      const testAppear = pol.isVisible(cMo, angleAppears, false, cam, width, height);
      if (testAppear) { pol.isvisible = true; st.changed = true; } else pol.isvisible = false;
    }
    return pol.isvisible;
  }
}

// ---------------------------------------------------------------------------------------------------------
// vpMbtDistanceLine (geometry / visibility part only, no moving edges)
// ---------------------------------------------------------------------------------------------------------

function samePoint(P1, P2) {
  return Math.abs(P1.oX - P2.oX) <= Number.EPSILON && Math.abs(P1.oY - P2.oY) <= Number.EPSILON &&
    Math.abs(P1.oZ - P2.oZ) <= Number.EPSILON;
}

export class vpMbtDistanceLine {
  constructor() {
    this.poly = new vpMbtPolygon();
    this.p1 = null;
    this.p2 = null;
    this.Lindex_polygon = [];
    this.Lindex_polygon_tracked = [];
    this.hiddenface = null;
    this.isvisible = false;
    this.isTrackedLine = true;
    this.index = 0;
    this.name = '';
  }
  buildFrom(P1, P2) {
    this.poly.setNbPoint(2);
    this.poly.addPoint(0, P1);
    this.poly.addPoint(1, P2);
    this.p1 = this.poly.p[0];
    this.p2 = this.poly.p[1];
  }
  addPolygon(idx) { this.Lindex_polygon.push(idx); this.Lindex_polygon_tracked.push(true); }
  setVisible(b) { this.isvisible = b; }
  isVisible() { return this.isvisible; }
  isTracked() { return this.isTrackedLine; }
  setIndex(i) { this.index = i; }
  setName(n) { this.name = n; }
  getPolygon() { return this.poly; }

  /**
   * vpMbtDistanceLine::getModelForDisplay(): clipped image segments as [[0, i1, j1, i2, j2]] (i = row = v,
   * j = column = u), empty if the line is not visible (unless displayFullModel) or entirely clipped.
   */
  getModelForDisplay(width, height, cMo, cam, displayFullModel = false) {
    const models = [];
    if ((this.isvisible && this.isTrackedLine) || displayFullModel) {
      this.p1.changeFrame(cMo);
      this.p2.changeFrame(cMo);
      if (this.poly.getClipping() > 3) cam.computeFov(width, height);
      this.poly.computePolygonClipped(cam);
      const pc = this.poly.polyClipped;
      if (pc.length === 2) {
        const both = pc[1].flag & pc[0].flag;
        if ((both & vpPolygon3D.ALL_CLIPPING) === 0) {
          const a = pc[0].point, b = pc[1].point;
          a.projection(); b.projection();
          const ip1 = vpMeterPixelConversion.convertPoint(cam, a.x, a.y);
          const ip2 = vpMeterPixelConversion.convertPoint(cam, b.x, b.y);
          models.push([0, ip1.v, ip1.u, ip2.v, ip2.u]);
        }
      }
    }
    return models;
  }
}

// ---------------------------------------------------------------------------------------------------------
// vpMbEdgeModel: the model-holding part of vpMbTracker / vpMbEdgeTracker (faces + lines + visibility)
// ---------------------------------------------------------------------------------------------------------

export class vpMbEdgeModel {
  /**
   * @param {object} cao  result of loadCAOModel()
   * @param {object} [o]  {angleAppears=rad(89), angleDisappears=rad(89), clippingFlag=NO_CLIPPING,
   *                       distNearClip=0.001, distFarClip=100}
   */
  constructor(cao, o = {}) {
    this.angleAppears = o.angleAppears ?? vpMath.rad(89);
    this.angleDisappears = o.angleDisappears ?? vpMath.rad(89);
    this.clippingFlag = o.clippingFlag ?? vpPolygon3D.NO_CLIPPING;
    this.distNearClip = o.distNearClip ?? 0.001;
    this.distFarClip = o.distFarClip ?? 100.0;
    this.faces = new vpMbHiddenFaces();
    this.lines = [];
    this.cylinders = cao.cylinders || [];
    this.circles = cao.circles || [];
    this.nline = 0;
    this.nbvisiblepolygone = 0;
    for (const pd of cao.polygons) {
      const polygon = new vpMbtPolygon();
      polygon.setNbPoint(pd.points.length);
      pd.points.forEach((pt, j) => polygon.addPoint(j, pt));
      polygon.setIndex(pd.index);
      polygon.setName(pd.name || '');
      polygon.setLod(!!pd.useLod);
      polygon.setMinPolygonAreaThresh(pd.minPolygonAreaThresh ?? 2500);
      polygon.setMinLineLengthThresh(pd.minLineLengthThresh ?? 50);
      polygon.setIsPolygonOriented(pd.hasOrientation !== false);
      polygon.kind = pd.kind;
      this.applyClipping(polygon);
      this.faces.addPolygon(polygon);
      if (pd.initLines === 'lines') this.initFaceFromLines(polygon);
      else if (pd.initLines === 'corners') this.initFaceFromCorners(polygon);
    }
  }
  applyClipping(poly) {
    if (this.clippingFlag !== vpPolygon3D.NO_CLIPPING) poly.setClipping(this.clippingFlag);
    if ((this.clippingFlag & vpPolygon3D.NEAR_CLIPPING) === vpPolygon3D.NEAR_CLIPPING) poly.setNearClippingDistance(this.distNearClip);
    if ((this.clippingFlag & vpPolygon3D.FAR_CLIPPING) === vpPolygon3D.FAR_CLIPPING) poly.setFarClippingDistance(this.distFarClip);
  }
  /** vpMbEdgeTracker::addLine(): one vpMbtDistanceLine per distinct 3D segment, listing its faces. */
  addLine(P1, P2, polygon, name) {
    for (const l of this.lines) {
      if ((samePoint(l.p1, P1) && samePoint(l.p2, P2)) || (samePoint(l.p1, P2) && samePoint(l.p2, P1))) {
        l.addPolygon(polygon);
        l.hiddenface = this.faces;
        return l;
      }
    }
    const l = new vpMbtDistanceLine();
    l.buildFrom(P1, P2);
    l.addPolygon(polygon);
    l.hiddenface = this.faces;
    l.setIndex(this.nline);
    l.setName(name);
    this.applyClipping(l.getPolygon());
    this.nline += 1;
    this.lines.push(l);
    return l;
  }
  initFaceFromCorners(polygon) {
    const nbpt = polygon.getNbPoint();
    if (nbpt > 0) {
      for (let i = 0; i < nbpt - 1; i++) this.addLine(polygon.p[i], polygon.p[i + 1], polygon.getIndex(), polygon.getName());
      this.addLine(polygon.p[nbpt - 1], polygon.p[0], polygon.getIndex(), polygon.getName());
    }
  }
  initFaceFromLines(polygon) {
    const nbpt = polygon.getNbPoint();
    if (nbpt > 0) {
      for (let i = 0; i < nbpt - 1; i++) this.addLine(polygon.p[i], polygon.p[i + 1], polygon.getIndex(), polygon.getName());
    }
  }
  /** Index into faces.Lpol of the polygon with ViSP face index `index` (they coincide for a single model). */
  faceByIndex(index) { return this.faces.Lpol.find((p) => p.index === index); }

  /** Reset the visibility state (as after a re-initialisation: all faces hidden). */
  resetVisibility() { for (const p of this.faces.Lpol) { p.isvisible = false; p.isappearing = false; } }

  /**
   * vpMbEdgeTracker::visibleFace() followed by the line-visibility rule of initMovingEdge()/updateMovingEdge():
   * a line is visible when at least one of its faces is visible.
   * @returns {{nbVisibleFaces: number, newvisibleline: boolean, changed: boolean}}
   */
  computeVisibility(cMo, cam, width, height) {
    const { n, changed } = this.faces.setVisible(width, height, cam, cMo, this.angleAppears, this.angleDisappears);
    const newvisibleline = n > this.nbvisiblepolygone;
    this.nbvisiblepolygone = n;
    for (const l of this.lines) {
      let isvisible = false;
      for (const index of l.Lindex_polygon) {
        if (index === -1) isvisible = true;
        else {
          const f = this.faceByIndex(index);
          if (f && f.isVisible()) isvisible = true;
        }
      }
      if (l.Lindex_polygon.length === 0) isvisible = true;
      l.setVisible(isvisible);
    }
    return { nbVisibleFaces: n, newvisibleline, changed };
  }

  /** Visible lines (after computeVisibility()). */
  getVisibleLines() { return this.lines.filter((l) => l.isVisible()); }

  /**
   * Clipped, projected edge segments: [{line, visible, u1, v1, u2, v2}].
   * With all=false only visible lines are returned (what moving edges will sample).
   */
  getProjectedEdges(cMo, cam, width, height, all = true) {
    const out = [];
    for (const l of this.lines) {
      if (!all && !l.isVisible()) continue;
      for (const m of l.getModelForDisplay(width, height, cMo, cam, true)) {
        out.push({ line: l, visible: l.isVisible(), v1: m[1], u1: m[2], v2: m[3], u2: m[4] });
      }
    }
    return out;
  }

  /** vpMbTracker::getModelForDisplay()-like output: [[0, i1, j1, i2, j2], ...]. */
  getModelForDisplay(width, height, cMo, cam, displayFullModel = false) {
    const models = [];
    for (const l of this.lines) models.push(...l.getModelForDisplay(width, height, cMo, cam, displayFullModel));
    return models;
  }
}
