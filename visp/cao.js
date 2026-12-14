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
 * Loader for the ViSP .cao CAD model format (V1/V2) with recursive load() includes.
 *
 * Ported to JavaScript from ViSP (https://github.com/lagadic/visp):
 *   modules/tracker/mbt/src/vpMbTracker.cpp (loadCAOModel, removeCommentsAndEmptyLines, parseParameters,
 *   addPolygon corner de-duplication, createCylinderBBox, circle bounding box)
 *
 * JavaScript port Copyright (C) 2026 Akbar S; derived work, GPL-3.0-or-later. Changes: translated to JavaScript.
 * Other changes: async, files are read through a fetch-like function and include paths are resolved
 * as URLs; instead of filling tracker members the loader returns a plain model object (points, segments,
 * polygons with their ViSP face index, cylinders, circles); the VRML (.wrl) loader is left out; a missing
 * newline at the end of the file is tolerated.
 */

import { vpHomogeneousMatrix, vpRotationMatrix, vpMath } from './math.js';

/** Minimal std::ifstream emulation over a string (get/unget/>>/ignore/getline) used to keep the parser 1:1. */
class CaoStream {
  constructor(text) { this.s = text; this.pos = 0; }
  eof() { return this.pos >= this.s.length; }
  get() {
    if (this.pos >= this.s.length) { this.pos = this.s.length + 1; return null; }
    return this.s[this.pos++];
  }
  unget() { if (this.pos > 0) this.pos--; }
  peek() { return this.pos < this.s.length ? this.s[this.pos] : null; }
  ignoreLine() {
    const i = this.s.indexOf('\n', this.pos);
    this.pos = i < 0 ? this.s.length : i + 1;
  }
  getline() {
    let i = this.s.indexOf('\n', this.pos);
    if (i < 0) i = this.s.length;
    let line = this.s.substring(this.pos, i);
    this.pos = i + 1;
    if (line.endsWith('\r')) line = line.slice(0, -1); // safeGetline() handles \r\n
    return line;
  }
  skipWs() { while (this.pos < this.s.length && /\s/.test(this.s[this.pos])) this.pos++; }
  /** operator>> for a number (int or double). */
  readNumber(integer = false) {
    this.skipWs();
    const re = integer ? /^[+-]?\d+/ : /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/;
    const m = re.exec(this.s.substring(this.pos, this.pos + 64));
    if (!m) throw new Error(`cao: number expected at offset ${this.pos}`);
    this.pos += m[0].length;
    return integer ? parseInt(m[0], 10) : parseFloat(m[0]);
  }
}

const mapOfParameterNames = { name: 'string', minPolygonAreaThreshold: 'number', minLineLengthThreshold: 'number', useLod: 'boolean' };

/** vpMbTracker::removeCommentsAndEmptyLines(); throws at end of file. */
function removeCommentsAndEmptyLines(f) {
  let c = f.get();
  while (c !== null && (c === '#' || c === '\n' || c === '\r')) {
    if (c === '#') f.ignoreLine();
    c = f.get();
  }
  if (c === null) throw new EofError();
  f.pos--; // unget
}
class EofError extends Error { constructor() { super('Reached end of file'); } }

/** vpMbTracker::parseParameters(): parses `name=... useLod=... minLineLengthThreshold=...` at the end of a line. */
export function parseParameters(endLine) {
  const mapOfParams = {};
  let exit = false;
  while (endLine.length && !exit) {
    exit = true;
    for (const [key, type] of Object.entries(mapOfParameterNames)) {
      endLine = endLine.trim();
      const param = key + '=';
      if (endLine.startsWith(param)) {
        exit = false;
        endLine = endLine.substring(param.length);
        let parseQuote = false;
        if (type === 'string' && endLine.length > 2 && endLine[0] === '"') {
          parseQuote = true;
          endLine = endLine.substring(1);
          const pos = endLine.indexOf('"');
          if (pos >= 0) {
            mapOfParams[key] = endLine.substring(0, pos);
            endLine = endLine.substring(pos + 1);
          } else parseQuote = false;
        }
        if (!parseQuote) {
          let pos1 = endLine.indexOf(' '), pos2 = endLine.indexOf('\t');
          if (pos1 < 0) pos1 = Infinity;
          if (pos2 < 0) pos2 = Infinity;
          const pos = Math.min(pos1, pos2);
          mapOfParams[key] = pos === Infinity ? endLine : endLine.substring(0, pos);
          endLine = pos === Infinity ? '' : endLine.substring(pos + 1);
        }
      }
    }
  }
  return mapOfParams;
}

function parseBoolean(s) {
  const l = String(s).trim().toLowerCase();
  return l === 'true' || l === '1';
}

/** vpMbTracker::addPolygon(corners, ...): removes consecutive duplicated corners. */
function cornersWithoutDuplicates(corners) {
  const out = [corners[0]];
  const E = Number.EPSILON;
  for (let i = 0; i < corners.length - 1; i++) {
    const a = corners[i], b = corners[i + 1];
    if (Math.abs(a[0] - b[0]) > Math.abs(a[0]) * E || Math.abs(a[1] - b[1]) > Math.abs(a[1]) * E ||
      Math.abs(a[2] - b[2]) > Math.abs(a[2]) * E) out.push(b);
  }
  return out;
}

/** vpMbTracker::createCylinderBBox(): 4 faces around the cylinder axis. */
export function createCylinderBBox(p1, p2, radius) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.hypot(a[0], a[1], a[2]);
  const unit = (a) => { const n = norm(a); return [a[0] / n, a[1] / n, a[2] / n]; };
  const axis = sub(p1, p2);
  let axisOrtho = cross(axis, [1, 0, 0]);
  if (norm(axisOrtho) < Number.EPSILON) {
    axisOrtho = cross(axis, [0, 1, 0]);
    if (norm(axisOrtho) < Number.EPSILON) {
      axisOrtho = cross(axis, [0, 0, 1]);
      if (norm(axisOrtho) < Number.EPSILON) throw new Error('Problem in the cylinder definition');
    }
  }
  axisOrtho = unit(axisOrtho);
  const axisOrthoBis = unit(cross(axis, axisOrtho));
  const off = (p, d, s) => [p[0] + d[0] * s, p[1] + d[1] * s, p[2] + d[2] * s];
  const fc1 = off(p1, axisOrtho, radius), fc2 = off(p1, axisOrthoBis, radius);
  const fc3 = off(p1, axisOrtho, -radius), fc4 = off(p1, axisOrthoBis, -radius);
  const sc1 = off(p2, axisOrtho, radius), sc2 = off(p2, axisOrthoBis, radius);
  const sc3 = off(p2, axisOrtho, -radius), sc4 = off(p2, axisOrthoBis, -radius);
  return [[fc1, sc1, sc2, fc2], [fc2, sc2, sc3, fc3], [fc3, sc3, sc4, fc4], [fc4, sc4, sc1, fc1]];
}

/** vpMbTracker::addPolygon(p1, p2, p3, radius, ...): 4 corners of the bounding box of a circle. */
export function createCircleBBox(p1, p2, p3, radius) {
  // vpPlane(p1, p2, p3, object_frame): normal = (P-Q) x (P-R)
  const a = [p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]];
  const b = [p1[0] - p3[0], p1[1] - p3[1], p1[2] - p3[2]];
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm_X = Math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]);
  const norm_Y = Math.hypot(n[0], n[1], n[2]);
  const x = [(p2[0] - p1[0]) / norm_X, (p2[1] - p1[1]) / norm_X, (p2[2] - p1[2]) / norm_X];
  const y = [n[0] / norm_Y, n[1] / norm_Y, n[2] / norm_Y];
  const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  const wRc = new vpRotationMatrix([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]);
  const wMc = new vpHomogeneousMatrix().buildFrom(p1, wRc);
  const out = [];
  for (let i = 0; i < 4; i++) {
    const cMc_90 = new vpHomogeneousMatrix([0, 0, 0], [0, vpMath.rad(90 * i), 0]);
    out.push(Array.from(wMc.mul(cMc_90).applyToPoint([radius, 0, radius])));
  }
  return out;
}

/** Resolve a path relative to the including file's URL (vpIoTools::getParent + createFilePath). */
function resolveUrl(rel, base) {
  try { return new URL(rel, new URL(base, globalThis.location ? globalThis.location.href : 'file:///')).href; } catch { return rel; }
}

/**
 * Load a .cao (V1/V2) model, port of vpMbTracker::loadCAOModel().
 *
 * @param {string} url  URL of the main .cao file (relative URLs are resolved against `baseUrl`/page location).
 * @param {object} [options]
 * @param {(url: string) => Promise<string>} [options.fetchText]  text loader, default uses fetch().
 * @param {string} [options.baseUrl]  base URL used to resolve `url`.
 * @param {vpHomogeneousMatrix} [options.od_M_o]  extra transform applied to every point.
 * @param {boolean} [options.verbose]
 * @param {boolean} [options.useLodGeneral=false], [options.minLineLengthThresholdGeneral=50],
 *                  [options.minPolygonAreaThresholdGeneral=2500], [options.applyLodSettingInConfig=false]
 * @returns {Promise<object>} model {
 *   points: [[X,Y,Z]...]   all points of all files (already transformed),
 *   polygons: [{index, name, useLod, minPolygonAreaThresh, minLineLengthThresh, points:[[X,Y,Z]...],
 *               hasOrientation, kind: 'faceLines'|'facePoints'|'segment'|'cylinderAxis'|'cylinderBBox'|'circle',
 *               initLines: 'lines'|'corners'|null, file}],
 *   lines: [{p1, p2, name, useLod, minLineLengthThresh}]  the declared segments,
 *   cylinders: [{p1, p2, radius, index, name}], circles: [{p1, p2, p3, radius, index, name}],
 *   files: [url...], counts: {nbPoints, nbLines, nbPolygonLines, nbPolygonPoints, nbCylinders, nbCircles} }
 */
export async function loadCAOModel(url, options = {}) {
  const fetchText = options.fetchText || (async (u) => {
    const r = await fetch(u);
    if (!r.ok) throw new Error(`Cannot open CAO model file: ${u} (${r.status})`);
    return r.text();
  });
  const opt = {
    verbose: false,
    useLodGeneral: false,
    minLineLengthThresholdGeneral: 50.0,
    minPolygonAreaThresholdGeneral: 2500.0,
    applyLodSettingInConfig: false,
    ...options,
  };
  const model = {
    points: [], polygons: [], lines: [], cylinders: [], circles: [], files: [],
    counts: { nbPoints: 0, nbLines: 0, nbPolygonLines: 0, nbPolygonPoints: 0, nbCylinders: 0, nbCircles: 0 },
  };
  const state = { startIdFace: 0 };
  const absUrl = resolveUrl(url, opt.baseUrl || (globalThis.location ? globalThis.location.href : 'file:///'));
  await loadCAOFile(absUrl, [], state, true, options.od_M_o || new vpHomogeneousMatrix(), model, fetchText, opt);
  return model;
}

async function loadCAOFile(modelFile, vectorOfModelFilename, state, parent, od_M_o, model, fetchText, opt) {
  const maxDataCAO = 100000;
  const text = await fetchText(modelFile);
  const f = new CaoStream(text);
  const log = (...a) => { if (opt.verbose) console.log(...a); };
  log('Model file : ' + modelFile);
  vectorOfModelFilename.push(modelFile);
  model.files.push(modelFile);

  removeCommentsAndEmptyLines(f);
  // Read CAO version (V1, V2, ...)
  let caoVersion;
  if (f.get() === 'V') {
    caoVersion = f.readNumber(true);
    f.ignoreLine();
  } else {
    throw new Error('in vpMbTracker::loadCAOModel() -> Bad parameter header file : use V0, V1, ...');
  }
  removeCommentsAndEmptyLines(f);

  // Header part: load("file.cao", t=[..], tu=[..], R=[..])
  let header = false;
  let c = f.peek();
  while (c === 'l' || c === 'L') {
    const line = f.getline();
    if (line.startsWith('load')) {
      let paramsStr = line.substring(5);
      paramsStr = paramsStr.substring(0, paramsStr.indexOf(')') >= 0 ? paramsStr.indexOf(')') : paramsStr.length);
      const params = paramsStr.split(',').map((s) => s.trim());
      if (params.length) {
        let headerPathRead = params[0].substring(1);
        headerPathRead = headerPathRead.substring(0, headerPathRead.indexOf('"') >= 0 ? headerPathRead.indexOf('"') : headerPathRead.length);
        const headerPath = resolveUrl(headerPathRead, modelFile);
        const t = [0, 0, 0];
        let R = new vpRotationMatrix();
        for (let i = 1; i < params.length; i++) {
          let param = params[i];
          if (param.startsWith('t=[')) {
            param = param.substring(3);
            const values = param.substring(0, param.indexOf(']')).split(';');
            if (values.length === 3) for (let k = 0; k < 3; k++) t[k] = parseFloat(values[k]) || 0;
          }
          if (param.startsWith('tu=[')) {
            param = param.substring(4);
            const values = param.substring(0, param.indexOf(']')).split(';');
            if (values.length === 3) {
              const tu = [0, 0, 0];
              for (let j = 0; j < 3; j++) {
                let value = values[j];
                let radian = true;
                let unitPos = value.indexOf('deg');
                if (unitPos >= 0) { value = value.substring(0, unitPos); radian = false; }
                unitPos = value.indexOf('rad');
                if (unitPos >= 0) value = value.substring(0, unitPos);
                tu[j] = !radian ? vpMath.rad(parseFloat(value) || 0) : parseFloat(value) || 0;
              }
              R = vpRotationMatrix.fromThetaU(tu);
            }
          }
          if (param.startsWith('R=[')) {
            param = param.substring(3);
            const values = param.substring(0, param.indexOf(']')).split(';');
            if (values.length === 9) R = new vpRotationMatrix(values.map((v) => parseFloat(v) || 0));
          }
        }
        const o_M_o_from_cao = new vpHomogeneousMatrix().buildFrom(t, R);
        if (!vectorOfModelFilename.includes(headerPath)) {
          header = true;
          await loadCAOFile(headerPath, vectorOfModelFilename, state, false, od_M_o.mul(o_M_o_from_cao), model, fetchText, opt);
        } else {
          console.warn(`WARNING Cyclic dependency detected with file ${headerPath} declared in ${modelFile}`);
        }
      }
    }
    try {
      removeCommentsAndEmptyLines(f);
    } catch (e) {
      if (e instanceof EofError) return;
      throw e;
    }
    c = f.peek();
  }

  // Points
  const caoNbrPoint = f.readNumber(true);
  f.ignoreLine();
  model.counts.nbPoints += caoNbrPoint;
  if (opt.verbose || (parent && !header)) log(`> ${caoNbrPoint} points`);
  if (caoNbrPoint > maxDataCAO) throw new Error('Exceed the max number of points in the CAO model.');
  if (caoNbrPoint === 0 && !header) throw new Error('in vpMbTracker::loadCAOModel() -> no points are defined');
  const caoPoints = new Array(caoNbrPoint);
  for (let k = 0; k < caoNbrPoint; k++) {
    removeCommentsAndEmptyLines(f);
    const X = f.readNumber(), Y = f.readNumber(), Z = f.readNumber();
    if (caoVersion === 2) { f.readNumber(true); f.readNumber(true); } // image coordinates i, j (unused)
    f.ignoreLine();
    caoPoints[k] = Array.from(od_M_o.applyToPoint([X, Y, Z]));
    model.points.push(caoPoints[k]);
  }
  removeCommentsAndEmptyLines(f);

  // Segments
  const segmentTemporaryMap = new Map(); // key "i1,i2" -> SegmentInfo (insertion order replaced by sorted key order below)
  const caoNbrLine = f.readNumber(true);
  f.ignoreLine();
  model.counts.nbLines += caoNbrLine;
  if (opt.verbose || (parent && !header)) log(`> ${caoNbrLine} lines`);
  if (caoNbrLine > maxDataCAO) throw new Error('Exceed the max number of lines in the CAO model.');
  const caoLinePoints = new Array(2 * caoNbrLine);
  let idFace = state.startIdFace;
  for (let k = 0; k < caoNbrLine; k++) {
    removeCommentsAndEmptyLines(f);
    const index1 = f.readNumber(true), index2 = f.readNumber(true);
    const mapOfParams = parseParameters(f.getline());
    const info = {
      name: mapOfParams.name ?? '',
      minLineLengthThresh: !opt.applyLodSettingInConfig ? opt.minLineLengthThresholdGeneral : 50.0,
      useLod: !opt.applyLodSettingInConfig ? opt.useLodGeneral : false,
    };
    if ('minLineLengthThreshold' in mapOfParams) info.minLineLengthThresh = parseFloat(mapOfParams.minLineLengthThreshold);
    if ('useLod' in mapOfParams) info.useLod = parseBoolean(mapOfParams.useLod);
    caoLinePoints[2 * k] = index1;
    caoLinePoints[2 * k + 1] = index2;
    if (index1 < caoNbrPoint && index2 < caoNbrPoint) {
      info.extremities = [caoPoints[index1], caoPoints[index2]];
      info.key = [index1, index2];
      segmentTemporaryMap.set(`${index1},${index2}`, info);
      model.lines.push({ p1: caoPoints[index1], p2: caoPoints[index2], name: info.name, useLod: info.useLod, minLineLengthThresh: info.minLineLengthThresh });
    } else {
      console.warn(` line ${k} has wrong coordinates.`);
    }
  }
  removeCommentsAndEmptyLines(f);

  const lodPoly = () => !opt.applyLodSettingInConfig ? opt.minPolygonAreaThresholdGeneral : 2500.0;
  const lodUse = () => !opt.applyLodSettingInConfig ? opt.useLodGeneral : false;
  const addPolygon = (corners, extra) => {
    model.polygons.push({
      index: idFace, name: '', useLod: false, minPolygonAreaThresh: opt.minPolygonAreaThresholdGeneral,
      minLineLengthThresh: opt.minLineLengthThresholdGeneral, hasOrientation: true, file: modelFile,
      ...extra, points: corners,
    });
  };

  // Face segments (polygons from lines)
  const faceSegmentKeyVector = new Set();
  const caoNbrPolygonLine = f.readNumber(true);
  f.ignoreLine();
  model.counts.nbPolygonLines += caoNbrPolygonLine;
  if (opt.verbose || (parent && !header)) log(`> ${caoNbrPolygonLine} polygon lines`);
  if (caoNbrPolygonLine > maxDataCAO) throw new Error('Exceed the max number of polygon lines.');
  for (let k = 0; k < caoNbrPolygonLine; k++) {
    removeCommentsAndEmptyLines(f);
    const nbLinePol = f.readNumber(true);
    if (nbLinePol > maxDataCAO) throw new Error('Exceed the max number of lines.');
    const corners = [];
    for (let n = 0; n < nbLinePol; n++) {
      const index = f.readNumber(true);
      if (index >= caoNbrLine) throw new Error('Exceed the max number of lines.');
      corners.push(caoPoints[caoLinePoints[2 * index]]);
      corners.push(caoPoints[caoLinePoints[2 * index + 1]]);
      faceSegmentKeyVector.add(`${caoLinePoints[2 * index]},${caoLinePoints[2 * index + 1]}`);
    }
    const mapOfParams = parseParameters(f.getline());
    const extra = { kind: 'faceLines', initLines: 'lines', name: mapOfParams.name ?? '', useLod: lodUse(), minPolygonAreaThresh: lodPoly() };
    if ('minPolygonAreaThreshold' in mapOfParams) extra.minPolygonAreaThresh = parseFloat(mapOfParams.minPolygonAreaThreshold);
    if ('useLod' in mapOfParams) extra.useLod = parseBoolean(mapOfParams.useLod);
    addPolygon(cornersWithoutDuplicates(corners), extra);
    idFace++;
  }
  // Segments not used by a face segment become 2-point polygons (std::map iterates in sorted key order)
  const sortedKeys = [...segmentTemporaryMap.values()].sort((a, b) => a.key[0] - b.key[0] || a.key[1] - b.key[1]);
  for (const s of sortedKeys) {
    if (!faceSegmentKeyVector.has(`${s.key[0]},${s.key[1]}`)) {
      addPolygon(cornersWithoutDuplicates(s.extremities), {
        kind: 'segment', initLines: 'corners', name: s.name, useLod: s.useLod,
        minPolygonAreaThresh: opt.minPolygonAreaThresholdGeneral, minLineLengthThresh: s.minLineLengthThresh,
      });
      idFace++;
    }
  }
  removeCommentsAndEmptyLines(f);

  // Face points (polygons from points)
  const caoNbrPolygonPoint = f.readNumber(true);
  f.ignoreLine();
  model.counts.nbPolygonPoints += caoNbrPolygonPoint;
  if (opt.verbose || (parent && !header)) log(`> ${caoNbrPolygonPoint} polygon points`);
  if (caoNbrPolygonPoint > maxDataCAO) throw new Error('Exceed the max number of polygon point.');
  for (let k = 0; k < caoNbrPolygonPoint; k++) {
    removeCommentsAndEmptyLines(f);
    const nbPointPol = f.readNumber(true);
    if (nbPointPol > maxDataCAO) throw new Error('Exceed the max number of points.');
    const corners = [];
    for (let n = 0; n < nbPointPol; n++) {
      const index = f.readNumber(true);
      if (index > caoNbrPoint - 1) throw new Error('Exceed the max number of points.');
      corners.push(caoPoints[index]);
    }
    const mapOfParams = parseParameters(f.getline());
    const extra = { kind: 'facePoints', initLines: 'corners', name: mapOfParams.name ?? '', useLod: lodUse(), minPolygonAreaThresh: lodPoly() };
    if ('minPolygonAreaThreshold' in mapOfParams) extra.minPolygonAreaThresh = parseFloat(mapOfParams.minPolygonAreaThreshold);
    if ('useLod' in mapOfParams) extra.useLod = parseBoolean(mapOfParams.useLod);
    addPolygon(cornersWithoutDuplicates(corners), extra);
    idFace++;
  }

  // Cylinders (optional section; missing section = old-style file)
  try {
    removeCommentsAndEmptyLines(f);
    const caoNbCylinder = f.readNumber(true);
    f.ignoreLine();
    model.counts.nbCylinders += caoNbCylinder;
    if (opt.verbose || (parent && !header)) log(`> ${caoNbCylinder} cylinders`);
    if (caoNbCylinder > maxDataCAO) throw new Error('Exceed the max number of cylinders.');
    for (let k = 0; k < caoNbCylinder; k++) {
      removeCommentsAndEmptyLines(f);
      const indexP1 = f.readNumber(true), indexP2 = f.readNumber(true), radius = f.readNumber();
      const mapOfParams = parseParameters(f.getline());
      const name = mapOfParams.name ?? '';
      let useLod = lodUse();
      let minLineLengthThreshold = !opt.applyLodSettingInConfig ? opt.minLineLengthThresholdGeneral : 50.0;
      if ('minLineLengthThreshold' in mapOfParams) minLineLengthThreshold = parseFloat(mapOfParams.minLineLengthThreshold);
      if ('useLod' in mapOfParams) useLod = parseBoolean(mapOfParams.useLod);
      const p1 = caoPoints[indexP1], p2 = caoPoints[indexP2];
      const idRevolutionAxis = idFace;
      addPolygon([p1, p2], { kind: 'cylinderAxis', initLines: null, name, useLod, minLineLengthThresh: minLineLengthThreshold });
      idFace++;
      for (const face of createCylinderBBox(p1, p2, radius)) {
        addPolygon(face, { kind: 'cylinderBBox', initLines: null, name, useLod, minLineLengthThresh: minLineLengthThreshold, hasOrientation: false });
        idFace++;
      }
      model.cylinders.push({ p1, p2, radius, index: idRevolutionAxis, name });
    }
  } catch (e) {
    if (!(e instanceof EofError)) console.warn('Cannot get the number of cylinders. Defaulting to zero.', e.message);
  }

  // Circles (optional section)
  try {
    removeCommentsAndEmptyLines(f);
    const c_circle = f.get();
    if (c_circle > '0') {
      f.pos--;
      const caoNbCircle = f.readNumber(true);
      f.ignoreLine();
      model.counts.nbCircles += caoNbCircle;
      if (opt.verbose || (parent && !header)) log(`> ${caoNbCircle} circles`);
      if (caoNbCircle > maxDataCAO) throw new Error('Exceed the max number of cicles.');
      for (let k = 0; k < caoNbCircle; k++) {
        removeCommentsAndEmptyLines(f);
        const radius = f.readNumber();
        const indexP1 = f.readNumber(true), indexP2 = f.readNumber(true), indexP3 = f.readNumber(true);
        const mapOfParams = parseParameters(f.getline());
        const name = mapOfParams.name ?? '';
        let useLod = lodUse();
        let minPolygonAreaThreshold = lodPoly();
        if ('minPolygonAreaThreshold' in mapOfParams) minPolygonAreaThreshold = parseFloat(mapOfParams.minPolygonAreaThreshold);
        if ('useLod' in mapOfParams) useLod = parseBoolean(mapOfParams.useLod);
        const p1 = caoPoints[indexP1], p2 = caoPoints[indexP2], p3 = caoPoints[indexP3];
        addPolygon(createCircleBBox(p1, p2, p3, radius), { kind: 'circle', initLines: null, name, useLod, minPolygonAreaThresh: minPolygonAreaThreshold });
        model.circles.push({ p1, p2, p3, radius, index: idFace, name });
        idFace++;
      }
    }
  } catch (e) {
    if (!(e instanceof EofError)) console.warn('Cannot get the number of circles. Defaulting to zero.', e.message);
  }

  state.startIdFace = idFace;
  if (header && parent) log('Global information:', model.counts);
  vectorOfModelFilename.pop();
}
