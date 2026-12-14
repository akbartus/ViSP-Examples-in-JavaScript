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
 * Small dense linear algebra, rigid transformations, exponential map, robust M-estimators.
 *
 * Ported to JavaScript from ViSP (https://github.com/lagadic/visp):
 *   modules/core/src/math/misc/vpMath.cpp
 *   modules/core/src/math/transformation/vpRotationMatrix.cpp
 *   modules/core/src/math/transformation/vpThetaUVector.cpp
 *   modules/core/src/math/transformation/vpHomogeneousMatrix.cpp
 *   modules/core/src/math/transformation/vpVelocityTwistMatrix.cpp
 *   modules/core/src/math/transformation/vpExponentialMap.cpp
 *   modules/core/src/math/robust/vpRobust.cpp
 *
 * JavaScript port Copyright (C) 2026 Akbar S; derived work, GPL-3.0-or-later. Changes: translated to JavaScript.
 * Other changes: matrices are row-major Float64Array wrappers; vectors (vpColVector,
 * vpTranslationVector, vpThetaUVector) are plain Float64Array; vpMatrix::svd() is a compact one-sided Jacobi
 * SVD instead of the LAPACK/Eigen/OpenCV back-ends; inverse() uses Gauss-Jordan with partial pivoting;
 * deprecated vpRobust APIs (simultMEstimator, constrainedChi*) are left out.
 */

// ---------------------------------------------------------------------------------------------------------
// vpMath
// ---------------------------------------------------------------------------------------------------------

export const vpMath = {
  ang_min_sinc: 1.0e-8,
  ang_min_mc: 2.5e-4,
  rad: (deg) => (deg * Math.PI) / 180.0,
  deg: (rad) => (rad * 180.0) / Math.PI,
  sqr: (x) => x * x,
  sign(x) {
    if (Math.abs(x) < Number.EPSILON) return 0;
    return x < 0 ? -1 : 1;
  },
  /** sin(x)/x; pass (sinx, x) or just (x). */
  sinc(sinx, x) {
    if (x === undefined) { x = sinx; sinx = Math.sin(x); }
    if (Math.abs(x) < vpMath.ang_min_sinc) return 1.0 - (x * x) / 6.0;
    return sinx / x;
  },
  /** (1-cos(x))/x^2 */
  mcosc(cosx, x) {
    if (Math.abs(x) < vpMath.ang_min_mc) return 0.5 - (x * x) / 24.0;
    return (1.0 - cosx) / x / x;
  },
  /** (1-sinc(x))/x^2 */
  msinc(sinx, x) {
    if (Math.abs(x) < vpMath.ang_min_mc) return 1.0 / 6.0 - (x * x) / 120.0;
    return (1.0 - sinx / x) / x / x;
  },
};

// ---------------------------------------------------------------------------------------------------------
// vpColVector helpers (vectors are Float64Array)
// ---------------------------------------------------------------------------------------------------------

export const vpColVector = {
  create: (n) => new Float64Array(n),
  from: (arr) => Float64Array.from(arr),
  dotProd(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  },
  crossProd(a, b) {
    return new Float64Array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]);
  },
  frobeniusNorm(a) {
    return Math.sqrt(vpColVector.dotProd(a, a));
  },
  /** Normalises in place and returns the vector (like vpColVector::normalize()). */
  normalize(a) {
    const n = vpColVector.frobeniusNorm(a);
    if (n > Number.MIN_VALUE) for (let i = 0; i < a.length; i++) a[i] /= n;
    return a;
  },
  add(a, b) { const r = new Float64Array(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] + b[i]; return r; },
  sub(a, b) { const r = new Float64Array(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] - b[i]; return r; },
  scale(a, s) { const r = new Float64Array(a.length); for (let i = 0; i < a.length; i++) r[i] = a[i] * s; return r; },
  sumSquare(a) { return vpColVector.dotProd(a, a); },
};

/** Skew-symmetric matrix [v]x as vpMatrix 3x3 (vpColVector::skew). */
export function skew(v) {
  return new vpMatrix(3, 3, [0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0]);
}

// ---------------------------------------------------------------------------------------------------------
// vpMatrix: row-major dense matrix
// ---------------------------------------------------------------------------------------------------------

export class vpMatrix {
  constructor(rows = 0, cols = 0, data = null) {
    this.rowNum = rows;
    this.colNum = cols;
    this.data = data ? Float64Array.from(data) : new Float64Array(rows * cols);
    if (this.data.length !== rows * cols) throw new Error('vpMatrix: data size mismatch');
  }
  getRows() { return this.rowNum; }
  getCols() { return this.colNum; }
  get(i, j) { return this.data[i * this.colNum + j]; }
  set(i, j, v) { this.data[i * this.colNum + j] = v; }
  clone() { return new vpMatrix(this.rowNum, this.colNum, this.data); }

  static eye(n) {
    const M = new vpMatrix(n, n);
    for (let i = 0; i < n; i++) M.data[i * n + i] = 1;
    return M;
  }
  /** Build from nested arrays [[..],[..]]. */
  static fromRows(rows) {
    const r = rows.length, c = r ? rows[0].length : 0;
    const M = new vpMatrix(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) M.data[i * c + j] = rows[i][j];
    return M;
  }
  toRows() {
    const out = [];
    for (let i = 0; i < this.rowNum; i++) out.push(Array.from(this.data.subarray(i * this.colNum, (i + 1) * this.colNum)));
    return out;
  }

  t() { return this.transpose(); }
  transpose() {
    const R = new vpMatrix(this.colNum, this.rowNum);
    for (let i = 0; i < this.rowNum; i++)
      for (let j = 0; j < this.colNum; j++) R.data[j * this.rowNum + i] = this.data[i * this.colNum + j];
    return R;
  }
  /** Matrix product this * B (B a vpMatrix) or matrix-vector product (B a Float64Array/array). */
  mul(B) {
    if (!(B instanceof vpMatrix)) return this.mulVec(B);
    if (this.colNum !== B.rowNum) throw new Error('vpMatrix.mul: dimension mismatch');
    const m = this.rowNum, n = B.colNum, p = this.colNum;
    const R = new vpMatrix(m, n);
    const a = this.data, b = B.data, r = R.data;
    for (let i = 0; i < m; i++) {
      for (let k = 0; k < p; k++) {
        const aik = a[i * p + k];
        if (aik === 0) continue;
        for (let j = 0; j < n; j++) r[i * n + j] += aik * b[k * n + j];
      }
    }
    return R;
  }
  mulVec(v) {
    if (v.length !== this.colNum) throw new Error('vpMatrix.mulVec: dimension mismatch');
    const r = new Float64Array(this.rowNum);
    for (let i = 0; i < this.rowNum; i++) {
      let s = 0;
      for (let j = 0; j < this.colNum; j++) s += this.data[i * this.colNum + j] * v[j];
      r[i] = s;
    }
    return r;
  }
  add(B) { const R = this.clone(); for (let i = 0; i < R.data.length; i++) R.data[i] += B.data[i]; return R; }
  sub(B) { const R = this.clone(); for (let i = 0; i < R.data.length; i++) R.data[i] -= B.data[i]; return R; }
  scale(s) { const R = this.clone(); for (let i = 0; i < R.data.length; i++) R.data[i] *= s; return R; }
  /** A^T A (vpMatrix::AtA). */
  AtA() { return this.transpose().mul(this); }
  /** A^T v. */
  atMulVec(v) {
    const r = new Float64Array(this.colNum);
    for (let i = 0; i < this.rowNum; i++) {
      const vi = v[i];
      for (let j = 0; j < this.colNum; j++) r[j] += this.data[i * this.colNum + j] * vi;
    }
    return r;
  }
  frobeniusNorm() { return Math.sqrt(vpColVector.dotProd(this.data, this.data)); }

  /** Inverse of a square matrix (Gauss-Jordan, partial pivoting). Name kept from vpMatrix::inverseByLU(). */
  inverseByLU() {
    const n = this.rowNum;
    if (n !== this.colNum) throw new Error('vpMatrix.inverseByLU: matrix not square');
    const a = Float64Array.from(this.data);
    const inv = vpMatrix.eye(n);
    const b = inv.data;
    for (let c = 0; c < n; c++) {
      let piv = c, best = Math.abs(a[c * n + c]);
      for (let r = c + 1; r < n; r++) {
        const v = Math.abs(a[r * n + c]);
        if (v > best) { best = v; piv = r; }
      }
      if (best < 1e-300) throw new Error('vpMatrix.inverseByLU: singular matrix');
      if (piv !== c) {
        for (let j = 0; j < n; j++) {
          let t = a[c * n + j]; a[c * n + j] = a[piv * n + j]; a[piv * n + j] = t;
          t = b[c * n + j]; b[c * n + j] = b[piv * n + j]; b[piv * n + j] = t;
        }
      }
      const d = 1 / a[c * n + c];
      for (let j = 0; j < n; j++) { a[c * n + j] *= d; b[c * n + j] *= d; }
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = a[r * n + c];
        if (f === 0) continue;
        for (let j = 0; j < n; j++) { a[r * n + j] -= f * a[c * n + j]; b[r * n + j] -= f * b[c * n + j]; }
      }
    }
    return inv;
  }
  inverse() { return this.inverseByLU(); }

  /**
   * Singular value decomposition A = U diag(w) V^T (one-sided Jacobi).
   * Returns {U: m x k, w: Float64Array(k), V: n x k} with k = min(m, n), singular values sorted descending.
   */
  svd() {
    const m = this.rowNum, n = this.colNum;
    if (m < n) {
      const r = this.transpose().svd();
      return { U: r.V, w: r.w, V: r.U };
    }
    const U = Float64Array.from(this.data); // m x n, columns orthogonalised in place
    const V = vpMatrix.eye(n).data;
    const eps = 1e-15;
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0;
      for (let p = 0; p < n - 1; p++) {
        for (let q = p + 1; q < n; q++) {
          let alpha = 0, beta = 0, gamma = 0;
          for (let i = 0; i < m; i++) {
            const up = U[i * n + p], uq = U[i * n + q];
            alpha += up * up; beta += uq * uq; gamma += up * uq;
          }
          if (Math.abs(gamma) <= eps * Math.sqrt(alpha * beta) || gamma === 0) continue;
          off = Math.max(off, Math.abs(gamma) / Math.sqrt(alpha * beta));
          const zeta = (beta - alpha) / (2 * gamma);
          const t = (zeta >= 0 ? 1 : -1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
          const c = 1 / Math.sqrt(1 + t * t), s = c * t;
          for (let i = 0; i < m; i++) {
            const up = U[i * n + p], uq = U[i * n + q];
            U[i * n + p] = c * up - s * uq;
            U[i * n + q] = s * up + c * uq;
          }
          for (let i = 0; i < n; i++) {
            const vp = V[i * n + p], vq = V[i * n + q];
            V[i * n + p] = c * vp - s * vq;
            V[i * n + q] = s * vp + c * vq;
          }
        }
      }
      if (off <= eps) break;
    }
    const w = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let i = 0; i < m; i++) s += U[i * n + j] * U[i * n + j];
      w[j] = Math.sqrt(s);
      if (w[j] > 0) for (let i = 0; i < m; i++) U[i * n + j] /= w[j];
    }
    // sort descending
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => w[b] - w[a]);
    const Us = new vpMatrix(m, n), Vs = new vpMatrix(n, n), ws = new Float64Array(n);
    order.forEach((src, dst) => {
      ws[dst] = w[src];
      for (let i = 0; i < m; i++) Us.data[i * n + dst] = U[i * n + src];
      for (let i = 0; i < n; i++) Vs.data[i * n + dst] = V[i * n + src];
    });
    return { U: Us, w: ws, V: Vs };
  }

  /**
   * Moore-Penrose pseudo-inverse (vpMatrix::pseudoInverse(svThreshold)). Singular values below
   * svThreshold * max(w) are discarded. Returns the pseudo-inverse; rank is stored in result.rank.
   */
  pseudoInverse(svThreshold = 1e-6) {
    const { U, w, V } = this.svd();
    const k = w.length, m = this.rowNum, n = this.colNum;
    const maxw = k ? w[0] : 0;
    const P = new vpMatrix(n, m);
    let rank = 0;
    for (let s = 0; s < k; s++) {
      if (w[s] > maxw * svThreshold && w[s] > 0) {
        rank++;
        const inv = 1 / w[s];
        for (let i = 0; i < n; i++) {
          const vi = V.data[i * V.colNum + s] * inv;
          if (vi === 0) continue;
          for (let j = 0; j < m; j++) P.data[i * m + j] += vi * U.data[j * U.colNum + s];
        }
      }
    }
    P.rank = rank;
    return P;
  }

  /** Least-squares solution x of A x = b via SVD (vpMatrix::solveBySVD). */
  solveBySVD(b) { return this.pseudoInverse(1e-6).mulVec(b); }
  /** Solution of a square system A x = b (vpMatrix::solveByLU-like). */
  solveByLU(b) { return this.inverseByLU().mulVec(b); }
}

// ---------------------------------------------------------------------------------------------------------
// vpRotationMatrix / vpThetaUVector
// ---------------------------------------------------------------------------------------------------------

export class vpRotationMatrix {
  constructor(data = null) {
    this.data = data ? Float64Array.from(data) : new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
  get(i, j) { return this.data[i * 3 + j]; }
  set(i, j, v) { this.data[i * 3 + j] = v; }

  /** vpRotationMatrix::buildFrom(const vpThetaUVector &) */
  static fromThetaU(v) { return new vpRotationMatrix().buildFrom(v); }
  buildFrom(v) {
    const theta = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const si = Math.sin(theta), co = Math.cos(theta);
    const sinc = vpMath.sinc(si, theta);
    const mcosc = vpMath.mcosc(co, theta);
    const R = this.data;
    R[0] = co + mcosc * v[0] * v[0];
    R[1] = -sinc * v[2] + mcosc * v[0] * v[1];
    R[2] = sinc * v[1] + mcosc * v[0] * v[2];
    R[3] = sinc * v[2] + mcosc * v[1] * v[0];
    R[4] = co + mcosc * v[1] * v[1];
    R[5] = -sinc * v[0] + mcosc * v[1] * v[2];
    R[6] = -sinc * v[1] + mcosc * v[2] * v[0];
    R[7] = sinc * v[0] + mcosc * v[2] * v[1];
    R[8] = co + mcosc * v[2] * v[2];
    return this;
  }
  /** vpRotationMatrix::buildFrom(const vpRxyzVector &) : R = Rx(phi) Ry(theta) Rz(psi). */
  static fromRxyz(rx, ry, rz) {
    const c0 = Math.cos(rx), c1 = Math.cos(ry), c2 = Math.cos(rz);
    const s0 = Math.sin(rx), s1 = Math.sin(ry), s2 = Math.sin(rz);
    return new vpRotationMatrix([
      c1 * c2, -c1 * s2, s1,
      c0 * s2 + s0 * s1 * c2, c0 * c2 - s0 * s1 * s2, -s0 * c1,
      -c0 * s1 * c2 + s0 * s2, c0 * s1 * s2 + c2 * s0, c0 * c1,
    ]);
  }
  getThetaUVector() { return vpThetaUVector.buildFrom(this); }
  t() {
    const R = this.data;
    return new vpRotationMatrix([R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]]);
  }
  inverse() { return this.t(); }
  /** Product with another rotation (returns vpRotationMatrix) or with a 3-vector (returns Float64Array). */
  mul(B) {
    const a = this.data;
    if (B instanceof vpRotationMatrix) {
      const b = B.data, r = new Float64Array(9);
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
      return new vpRotationMatrix(r);
    }
    return new Float64Array([
      a[0] * B[0] + a[1] * B[1] + a[2] * B[2],
      a[3] * B[0] + a[4] * B[1] + a[5] * B[2],
      a[6] * B[0] + a[7] * B[1] + a[8] * B[2],
    ]);
  }
  toMatrix() { return new vpMatrix(3, 3, this.data); }
}

export const vpThetaUVector = {
  minimum: 0.0001,
  /** vpThetaUVector::buildFrom(const vpRotationMatrix &); also accepts a vpHomogeneousMatrix. Returns Float64Array(3). */
  buildFrom(Rin) {
    const Rd = Rin instanceof vpHomogeneousMatrix ? Rin.getRotationMatrix().data : Rin.data;
    const R = (i, j) => Rd[i * 3 + j];
    const out = new Float64Array(3);
    let s = vpMath.sqr(R(1, 0) - R(0, 1)) + vpMath.sqr(R(2, 0) - R(0, 2)) + vpMath.sqr(R(2, 1) - R(1, 2));
    s = Math.sqrt(s) / 2.0;
    const c = (R(0, 0) + R(1, 1) + R(2, 2) - 1.0) / 2.0;
    const theta = Math.atan2(s, c); // theta in [0, PI] since s > 0
    if (1 + c > vpThetaUVector.minimum) {
      const sinc = vpMath.sinc(s, theta);
      out[0] = (R(2, 1) - R(1, 2)) / (2.0 * sinc);
      out[1] = (R(0, 2) - R(2, 0)) / (2.0 * sinc);
      out[2] = (R(1, 0) - R(0, 1)) / (2.0 * sinc);
    } else {
      // theta near PI
      const eps = Number.EPSILON;
      let x = 0, y = 0, z = 0;
      if (R(0, 0) - c > eps) x = Math.sqrt((R(0, 0) - c) / (1 - c));
      if (R(1, 1) - c > eps) y = Math.sqrt((R(1, 1) - c) / (1 - c));
      if (R(2, 2) - c > eps) z = Math.sqrt((R(2, 2) - c) / (1 - c));
      const sg = vpMath.sign;
      if (x > y && x > z) {
        if (R(2, 1) - R(1, 2) < 0) x = -x;
        if (sg(x) * sg(y) !== sg(R(0, 1) + R(1, 0))) y = -y;
        if (sg(x) * sg(z) !== sg(R(0, 2) + R(2, 0))) z = -z;
      } else if (y > z) {
        if (R(0, 2) - R(2, 0) < 0) y = -y;
        if (sg(y) * sg(x) !== sg(R(1, 0) + R(0, 1))) x = -x;
        if (sg(y) * sg(z) !== sg(R(1, 2) + R(2, 1))) z = -z;
      } else {
        if (R(1, 0) - R(0, 1) < 0) z = -z;
        if (sg(z) * sg(x) !== sg(R(2, 0) + R(0, 2))) x = -x;
        if (sg(z) * sg(y) !== sg(R(2, 1) + R(1, 2))) y = -y;
      }
      out[0] = theta * x;
      out[1] = theta * y;
      out[2] = theta * z;
    }
    return out;
  },
};

// ---------------------------------------------------------------------------------------------------------
// vpHomogeneousMatrix
// ---------------------------------------------------------------------------------------------------------

export class vpHomogeneousMatrix {
  /** new vpHomogeneousMatrix() is identity; new vpHomogeneousMatrix(t, tu) builds from translation + theta-u. */
  constructor(t = null, r = null) {
    this.data = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    if (t) this.buildFrom(t, r || [0, 0, 0]);
  }
  get(i, j) { return this.data[i * 4 + j]; }
  set(i, j, v) { this.data[i * 4 + j] = v; }
  clone() { const M = new vpHomogeneousMatrix(); M.data.set(this.data); return M; }

  /** buildFrom(t, R) where R is a vpRotationMatrix or a theta-u vector [tux, tuy, tuz]. */
  buildFrom(t, r) {
    const R = r instanceof vpRotationMatrix ? r : vpRotationMatrix.fromThetaU(r);
    this.insert(R);
    this.insert(t);
    return this;
  }
  /** Insert a vpRotationMatrix or a translation vector. */
  insert(x) {
    const d = this.data;
    if (x instanceof vpRotationMatrix) {
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) d[i * 4 + j] = x.data[i * 3 + j];
    } else {
      d[3] = x[0]; d[7] = x[1]; d[11] = x[2];
    }
    return this;
  }
  /** From a vpPoseVector [tx, ty, tz, tux, tuy, tuz]. */
  static fromPoseVector(p) { return new vpHomogeneousMatrix([p[0], p[1], p[2]], [p[3], p[4], p[5]]); }
  /** From a 4x4 nested array or a 16-element row-major array. */
  static fromArray(a) {
    const M = new vpHomogeneousMatrix();
    const flat = Array.isArray(a[0]) ? a.flat() : Array.from(a);
    if (flat.length === 12) flat.push(0, 0, 0, 1);
    M.data.set(flat);
    return M;
  }
  toArray() { return [0, 1, 2, 3].map((i) => Array.from(this.data.subarray(i * 4, i * 4 + 4))); }
  /** vpPoseVector [tx, ty, tz, tux, tuy, tuz]. */
  toPoseVector() {
    const tu = this.getThetaUVector();
    return new Float64Array([this.data[3], this.data[7], this.data[11], tu[0], tu[1], tu[2]]);
  }
  getRotationMatrix() {
    const d = this.data;
    return new vpRotationMatrix([d[0], d[1], d[2], d[4], d[5], d[6], d[8], d[9], d[10]]);
  }
  getTranslationVector() { return new Float64Array([this.data[3], this.data[7], this.data[11]]); }
  getThetaUVector() { return vpThetaUVector.buildFrom(this.getRotationMatrix()); }

  /** Inverse [R^T, -R^T t]. */
  inverse() {
    const d = this.data, M = new vpHomogeneousMatrix(), m = M.data;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) m[i * 4 + j] = d[j * 4 + i];
    for (let i = 0; i < 3; i++) m[i * 4 + 3] = -(m[i * 4] * d[3] + m[i * 4 + 1] * d[7] + m[i * 4 + 2] * d[11]);
    return M;
  }
  /** Compose this * B (B a vpHomogeneousMatrix), or apply to a 4-vector (homogeneous) / 3-point. */
  mul(B) {
    if (B instanceof vpHomogeneousMatrix) {
      const a = this.data, b = B.data, M = new vpHomogeneousMatrix(), r = M.data;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 4; j++) {
          r[i * 4 + j] = a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j] + a[i * 4 + 2] * b[8 + j] + (j === 3 ? a[i * 4 + 3] : 0);
        }
      }
      return M;
    }
    if (B.length === 4) {
      const d = this.data, w = B[3];
      return new Float64Array([
        d[0] * B[0] + d[1] * B[1] + d[2] * B[2] + d[3] * w,
        d[4] * B[0] + d[5] * B[1] + d[6] * B[2] + d[7] * w,
        d[8] * B[0] + d[9] * B[1] + d[10] * B[2] + d[11] * w,
        w,
      ]);
    }
    return this.applyToPoint(B);
  }
  /** Transform a 3D point [X, Y, Z] -> Float64Array(3). */
  applyToPoint(p) {
    const d = this.data;
    return new Float64Array([
      d[0] * p[0] + d[1] * p[1] + d[2] * p[2] + d[3],
      d[4] * p[0] + d[5] * p[1] + d[6] * p[2] + d[7],
      d[8] * p[0] + d[9] * p[1] + d[10] * p[2] + d[11],
    ]);
  }
  /** Re-orthonormalise the rotation part (vpHomogeneousMatrix::orthogonalizeRotation, via SVD). */
  orthogonalizeRotation() {
    const R = this.getRotationMatrix().toMatrix();
    const { U, V } = R.svd();
    const Rn = U.mul(V.t());
    this.insert(new vpRotationMatrix(Rn.data));
    return this;
  }
  toString(digits = 6) {
    return this.toArray().map((r) => r.map((v) => v.toFixed(digits)).join(' ')).join('\n');
  }
}

// ---------------------------------------------------------------------------------------------------------
// vpVelocityTwistMatrix
// ---------------------------------------------------------------------------------------------------------

export const vpVelocityTwistMatrix = {
  /** vpVelocityTwistMatrix::buildFrom(const vpHomogeneousMatrix &M): [[R, [t]x R], [0, R]] as a 6x6 vpMatrix. */
  buildFrom(M) {
    const R = M.getRotationMatrix().toMatrix();
    const tR = skew(M.getTranslationVector()).mul(R);
    const V = new vpMatrix(6, 6);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        V.set(i, j, R.get(i, j));
        V.set(i + 3, j + 3, R.get(i, j));
        V.set(i, j + 3, tR.get(i, j));
      }
    }
    return V;
  },
};

// ---------------------------------------------------------------------------------------------------------
// vpExponentialMap
// ---------------------------------------------------------------------------------------------------------

export const vpExponentialMap = {
  /** Displacement M = exp(v * delta_t) for a velocity twist v = [vx vy vz wx wy wz]. */
  direct(v, delta_t = 1.0) {
    if (v.length !== 6) throw new Error('vpExponentialMap.direct: velocity must be 6-dim');
    const v_dt = new Float64Array(6);
    for (let i = 0; i < 6; i++) v_dt[i] = v[i] * delta_t;
    const u = new Float64Array([v_dt[3], v_dt[4], v_dt[5]]);
    const rd = vpRotationMatrix.fromThetaU(u);
    const theta = Math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const si = Math.sin(theta), co = Math.cos(theta);
    const sinc = vpMath.sinc(si, theta);
    const mcosc = vpMath.mcosc(co, theta);
    const msinc = vpMath.msinc(si, theta);
    const dt = new Float64Array(3);
    dt[0] = v_dt[0] * (sinc + u[0] * u[0] * msinc) + v_dt[1] * (u[0] * u[1] * msinc - u[2] * mcosc) +
      v_dt[2] * (u[0] * u[2] * msinc + u[1] * mcosc);
    dt[1] = v_dt[0] * (u[0] * u[1] * msinc + u[2] * mcosc) + v_dt[1] * (sinc + u[1] * u[1] * msinc) +
      v_dt[2] * (u[1] * u[2] * msinc - u[0] * mcosc);
    dt[2] = v_dt[0] * (u[0] * u[2] * msinc - u[1] * mcosc) + v_dt[1] * (u[1] * u[2] * msinc + u[0] * mcosc) +
      v_dt[2] * (sinc + u[2] * u[2] * msinc);
    const Delta = new vpHomogeneousMatrix();
    Delta.insert(rd);
    Delta.insert(dt);
    return Delta;
  },

  /** Velocity twist v such that exp(v * delta_t) = M. */
  inverse(M, delta_t = 1.0) {
    const v = new Float64Array(6);
    const u = vpThetaUVector.buildFrom(M.getRotationMatrix());
    for (let i = 0; i < 3; i++) v[3 + i] = u[i];
    const theta = Math.sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const si = Math.sin(theta), co = Math.cos(theta);
    const sinc = vpMath.sinc(si, theta);
    const mcosc = vpMath.mcosc(co, theta);
    const msinc = vpMath.msinc(si, theta);
    const a = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    a[0][0] = sinc + u[0] * u[0] * msinc;
    a[0][1] = u[0] * u[1] * msinc - u[2] * mcosc;
    a[0][2] = u[0] * u[2] * msinc + u[1] * mcosc;
    a[1][0] = u[0] * u[1] * msinc + u[2] * mcosc;
    a[1][1] = sinc + u[1] * u[1] * msinc;
    a[1][2] = u[1] * u[2] * msinc - u[0] * mcosc;
    a[2][0] = u[0] * u[2] * msinc - u[1] * mcosc;
    a[2][1] = u[1] * u[2] * msinc + u[0] * mcosc;
    a[2][2] = sinc + u[2] * u[2] * msinc;
    const det = a[0][0] * a[1][1] * a[2][2] + a[1][0] * a[2][1] * a[0][2] + a[0][1] * a[1][2] * a[2][0] -
      a[2][0] * a[1][1] * a[0][2] - a[1][0] * a[0][1] * a[2][2] - a[0][0] * a[2][1] * a[1][2];
    const M03 = M.get(0, 3), M13 = M.get(1, 3), M23 = M.get(2, 3);
    if (Math.abs(det) > 1.e-5) {
      v[0] = (M03 * a[1][1] * a[2][2] + M13 * a[2][1] * a[0][2] + M23 * a[0][1] * a[1][2] -
        M23 * a[1][1] * a[0][2] - M13 * a[0][1] * a[2][2] - M03 * a[2][1] * a[1][2]) / det;
      v[1] = (a[0][0] * M13 * a[2][2] + a[1][0] * M23 * a[0][2] + M03 * a[1][2] * a[2][0] -
        a[2][0] * M13 * a[0][2] - a[1][0] * M03 * a[2][2] - a[0][0] * M23 * a[1][2]) / det;
      v[2] = (a[0][0] * a[1][1] * M23 + a[1][0] * a[2][1] * M03 + a[0][1] * M13 * a[2][0] -
        a[2][0] * a[1][1] * M03 - a[1][0] * a[0][1] * M23 - a[0][0] * a[2][1] * M13) / det;
    } else {
      v[0] = M03; v[1] = M13; v[2] = M23;
    }
    for (let i = 0; i < 6; i++) v[i] /= delta_t;
    return v;
  },
};

// ---------------------------------------------------------------------------------------------------------
// vpRobust
// ---------------------------------------------------------------------------------------------------------

export class vpRobust {
  static TUKEY = 0;
  static CAUCHY = 1;
  static HUBER = 2;

  constructor() {
    this.m_normres = new Float64Array(0);
    this.m_sorted_normres = new Float64Array(0);
    this.m_sorted_residues = new Float64Array(0);
    this.m_mad_min = 0.0017;
    this.m_mad_prev = 0;
    this.m_size = 0;
    this.m_mad = 0;
  }
  setMinMedianAbsoluteDeviation(mad_min) { this.m_mad_min = mad_min; }
  getMinMedianAbsoluteDeviation() { return this.m_mad_min; }
  getMedianAbsoluteDeviation() { return this.m_mad; }

  resize(n_data) {
    if (n_data !== this.m_size) {
      this.m_normres = new Float64Array(n_data);
      this.m_sorted_normres = new Float64Array(n_data);
      this.m_sorted_residues = new Float64Array(n_data);
      this.m_size = n_data;
    }
  }

  /**
   * M-estimate with MAD scale. Fills and returns `weights` (Float64Array, values in [0, 1]).
   * @param {number} method vpRobust.TUKEY | vpRobust.CAUCHY | vpRobust.HUBER
   * @param {ArrayLike<number>} residues
   * @param {Float64Array} [weights]
   */
  MEstimator(method, residues, weights) {
    const n_data = residues.length;
    if (!weights || weights.length !== n_data) weights = new Float64Array(n_data);
    if (n_data === 0) return weights;
    this.resize(n_data);
    this.m_sorted_residues.set(residues);
    const ind_med = Math.ceil(n_data / 2.0) - 1;
    const med = vpRobust.select(this.m_sorted_residues, 0, n_data - 1, ind_med);
    for (let i = 0; i < n_data; i++) {
      this.m_normres[i] = Math.abs(residues[i] - med);
      this.m_sorted_normres[i] = Math.abs(this.m_sorted_residues[i] - med);
    }
    const normmedian = vpRobust.select(this.m_sorted_normres, 0, n_data - 1, ind_med);
    this.m_mad = 1.4826 * normmedian; // Median Absolute Deviation
    if (this.m_mad < this.m_mad_min) this.m_mad = this.m_mad_min;
    switch (method) {
      case vpRobust.TUKEY: vpRobust.psiTukey(this.m_mad, this.m_normres, weights); break;
      case vpRobust.CAUCHY: vpRobust.psiCauchy(this.m_mad, this.m_normres, weights); break;
      case vpRobust.HUBER: vpRobust.psiHuber(this.m_mad, this.m_normres, weights); break;
      default: throw new Error('Unsupported robust estimator type in vpRobust::MEstimator()');
    }
    return weights;
  }

  static psiTukey(sigma, x, weights) {
    const C = sigma * 4.6851;
    for (let i = 0; i < x.length; i++) {
      let xi = x[i] / C;
      xi *= xi;
      if (xi > 1.0) weights[i] = 0;
      else { xi = 1 - xi; weights[i] = xi * xi; }
    }
  }
  static psiHuber(sigma, x, weights) {
    const C = sigma * 1.2107;
    for (let i = 0; i < x.length; i++) {
      const xi = x[i] / C;
      weights[i] = Math.abs(xi) > 1.0 ? Math.abs(1.0 / xi) : 1;
    }
  }
  static psiCauchy(sigma, x, weights) {
    const C = sigma * 2.3849;
    for (let i = 0; i < x.length; i++) weights[i] = 1.0 / (1.0 + vpMath.sqr(x[i] / C));
  }
  static partition(a, l, r) {
    let i = l - 1, j = r;
    const v = a[r];
    for (;;) {
      while (a[++i] < v) { /* empty */ }
      while (v < a[--j]) { if (j === l) break; }
      if (i >= j) break;
      const t = a[i]; a[i] = a[j]; a[j] = t;
    }
    const t = a[i]; a[i] = a[r]; a[r] = t;
    return i;
  }
  /** Quickselect: partially sorts a[l..r] and returns the k-th value. */
  static select(a, l, r, k) {
    while (r > l) {
      const i = vpRobust.partition(a, l, r);
      if (i >= k) r = i - 1;
      if (i <= k) l = i + 1;
    }
    return a[k];
  }
}
