/*
 * ViSP, open source Visual Servoing Platform software.
 * Copyright (C) 2005 - 2025 by Inria. All rights reserved.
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
 * Pinhole camera parameters and metre <-> pixel conversions.
 *
 * Ported to JavaScript from ViSP (https://github.com/lagadic/visp):
 *   modules/core/src/camera/vpCameraParameters.cpp
 *   modules/core/include/visp3/core/vpMeterPixelConversion.h, modules/core/src/camera/vpMeterPixelConversion.cpp
 *   modules/core/include/visp3/core/vpPixelMeterConversion.h, modules/core/src/camera/vpPixelMeterConversion.cpp
 *
 * JavaScript port Copyright (C) 2026 Akbar S; derived work, GPL-3.0-or-later. Changes: translated to JavaScript.
 * Other changes: only the perspective models (with / without kud-kdu radial distortion) are kept;
 * Kannala-Brandt, OpenCV cv::Mat overloads, XML I/O and moments conversions are left out; conversions return
 * plain {u, v} / {x, y} objects instead of output references.
 */

import { vpRotationMatrix, vpColVector } from './math.js';

export class vpCameraParameters {
  static perspectiveProjWithoutDistortion = 0;
  static perspectiveProjWithDistortion = 1;

  /** new vpCameraParameters(px, py, u0, v0[, kud, kdu]) */
  constructor(px = 600, py = 600, u0 = 192, v0 = 144, kud = null, kdu = null) {
    if (kud !== null && kdu !== null) this.initPersProjWithDistortion(px, py, u0, v0, kud, kdu);
    else this.initPersProjWithoutDistortion(px, py, u0, v0);
    this.m_isFov = false;
    this.m_width = 0;
    this.m_height = 0;
    this.m_hFovAngle = 0;
    this.m_vFovAngle = 0;
    this.m_fovNormals = [];
  }
  initPersProjWithoutDistortion(px, py, u0, v0) {
    this.m_projModel = vpCameraParameters.perspectiveProjWithoutDistortion;
    this.m_px = px; this.m_py = py; this.m_u0 = u0; this.m_v0 = v0;
    this.m_kud = 0; this.m_kdu = 0;
    this.m_inv_px = 1.0 / px; this.m_inv_py = 1.0 / py;
    this.m_isFov = false;
  }
  initPersProjWithDistortion(px, py, u0, v0, kud, kdu) {
    this.initPersProjWithoutDistortion(px, py, u0, v0);
    this.m_projModel = vpCameraParameters.perspectiveProjWithDistortion;
    this.m_kud = kud; this.m_kdu = kdu;
  }
  get_px() { return this.m_px; }
  get_py() { return this.m_py; }
  get_u0() { return this.m_u0; }
  get_v0() { return this.m_v0; }
  get_kud() { return this.m_kud; }
  get_kdu() { return this.m_kdu; }
  get_px_inverse() { return this.m_inv_px; }
  get_py_inverse() { return this.m_inv_py; }
  get_projModel() { return this.m_projModel; }
  isFovComputed() { return this.m_isFov; }
  getFovNormals() { return this.m_fovNormals; }
  getHorizontalFovAngle() { return this.m_hFovAngle; }
  getVerticalFovAngle() { return this.m_vFovAngle; }
  /** 3x3 intrinsic matrix K as nested array. */
  get_K() { return [[this.m_px, 0, this.m_u0], [0, this.m_py, this.m_v0], [0, 0, 1]]; }

  /** Normals of the 4 field-of-view planes (left, right, up, down) used by FOV clipping. */
  computeFov(w, h) {
    const cond1 = !this.m_isFov || w !== this.m_width || h !== this.m_height;
    if (cond1 && w !== 0 && h !== 0) {
      this.m_isFov = true;
      const hFovAngle = Math.atan((w - this.m_u0) * (1.0 / this.m_px));
      const vFovAngle = Math.atan(this.m_v0 * (1.0 / this.m_py));
      const minushFovAngle = Math.atan(this.m_u0 * (1.0 / this.m_px));
      const minusvFovAngle = Math.atan((h - this.m_v0) * (1.0 / this.m_py));
      this.m_width = w;
      this.m_height = h;
      // vpRotationMatrix(tux, tuy, tuz) is a theta-u constructor
      const Rleft = vpRotationMatrix.fromThetaU([0, -minushFovAngle, 0]);
      const Rright = vpRotationMatrix.fromThetaU([0, hFovAngle, 0]);
      const Rup = vpRotationMatrix.fromThetaU([vFovAngle, 0, 0]);
      const Rdown = vpRotationMatrix.fromThetaU([-minusvFovAngle, 0, 0]);
      this.m_fovNormals = [
        vpColVector.normalize(Rleft.mul([-1, 0, 0])),
        vpColVector.normalize(Rright.mul([1, 0, 0])),
        vpColVector.normalize(Rup.mul([0, -1, 0])),
        vpColVector.normalize(Rdown.mul([0, 1, 0])),
      ];
      this.m_hFovAngle = hFovAngle + minushFovAngle;
      this.m_vFovAngle = vFovAngle + minusvFovAngle;
    }
  }
}

export const vpMeterPixelConversion = {
  /** Normalised (x, y) in metre -> pixel {u, v}. */
  convertPoint(cam, x, y) {
    if (cam.m_projModel === vpCameraParameters.perspectiveProjWithDistortion) {
      const r2 = 1.0 + cam.m_kud * (x * x + y * y);
      return { u: cam.m_u0 + cam.m_px * x * r2, v: cam.m_v0 + cam.m_py * y * r2 };
    }
    return { u: x * cam.m_px + cam.m_u0, v: y * cam.m_py + cam.m_v0 };
  },
  /** Line (rho, theta) in metre -> pixel. */
  convertLine(cam, rho_m, theta_m) {
    const co = Math.cos(theta_m), si = Math.sin(theta_m);
    const d = Math.sqrt((cam.m_py * co) ** 2 + (cam.m_px * si) ** 2);
    if (Math.abs(d) < 1e-6) throw new Error('vpMeterPixelConversion.convertLine: division by zero');
    const theta_p = Math.atan2(cam.m_px * si, cam.m_py * co);
    const rho_p = (cam.m_px * cam.m_py * rho_m + cam.m_u0 * cam.m_py * co + cam.m_v0 * cam.m_px * si) / d;
    return { rho: rho_p, theta: theta_p };
  },
};

export const vpPixelMeterConversion = {
  /** Pixel (u, v) -> normalised {x, y} in metre. */
  convertPoint(cam, u, v) {
    if (cam.m_projModel === vpCameraParameters.perspectiveProjWithDistortion) {
      const r2 = 1.0 + cam.m_kdu * (((u - cam.m_u0) * cam.m_inv_px) ** 2 + ((v - cam.m_v0) * cam.m_inv_py) ** 2);
      return { x: (u - cam.m_u0) * r2 * cam.m_inv_px, y: (v - cam.m_v0) * r2 * cam.m_inv_py };
    }
    return { x: (u - cam.m_u0) * cam.m_inv_px, y: (v - cam.m_v0) * cam.m_inv_py };
  },
  /** Line (rho, theta) in pixel -> metre. */
  convertLine(cam, rho_p, theta_p) {
    const co = Math.cos(theta_p), si = Math.sin(theta_p);
    const d = (cam.m_px * co) ** 2 + (cam.m_py * si) ** 2;
    if (Math.abs(d) < 1e-6) throw new Error('vpPixelMeterConversion.convertLine: division by zero');
    return { rho: (rho_p - cam.m_u0 * co - cam.m_v0 * si) / Math.sqrt(d), theta: Math.atan2(si * cam.m_py, co * cam.m_px) };
  },
};
