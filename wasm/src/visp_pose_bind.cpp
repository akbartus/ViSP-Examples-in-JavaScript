// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Pose from point correspondences: vpPose -> `Pose`.

#include "visp_js_common.h"

#include <visp3/core/vpCameraParameters.h>
#include <visp3/core/vpMeterPixelConversion.h>
#include <visp3/core/vpPixelMeterConversion.h>
#include <visp3/core/vpPoint.h>
#include <visp3/vision/vpPose.h>

#include <cmath>

using namespace vispjs;

class Pose
{
public:
  Pose() { m_cam.initPersProjWithoutDistortion(1, 1, 0, 0); }
  const std::string &getLastError() const { return m_err.msg; }

  // Needed for pixel input (setPoints(..., true)) and for the pixel residual.
  void setCamera(double px, double py, double u0, double v0)
  {
    m_cam.initPersProjWithoutDistortion(px, py, u0, v0);
    m_camSet = true;
  }

  // obj: [X, Y, Z, ...] (object frame, metres); img: [x, y, ...] normalized (pixel = false) or
  // [u, v, ...] pixels (pixel = true, needs setCamera()).
  bool setPoints(val obj, val img, bool pixel)
  {
    std::vector<double> o, m;
    if (!readDoubles(obj, o) || !readDoubles(img, m) || o.size() % 3 || m.size() % 2 || o.size() / 3 != m.size() / 2)
      return m_err.fail("need obj = 3N numbers and img = 2N numbers");
    if (pixel && !m_camSet)
      return m_err.fail("pixel input needs setCamera()");
    m_pts.clear();
    for (size_t i = 0; i < o.size() / 3; ++i) {
      vpPoint P(o[3 * i], o[3 * i + 1], o[3 * i + 2]);
      double x = m[2 * i], y = m[2 * i + 1];
      if (pixel)
        vpPixelMeterConversion::convertPoint(m_cam, m[2 * i], m[2 * i + 1], x, y);
      P.set_x(x);
      P.set_y(y);
      m_pts.push_back(P);
    }
    m_err.msg.clear();
    return true;
  }
  unsigned getNbPoints() const { return static_cast<unsigned>(m_pts.size()); }

  // Initial guess for VIRTUAL_VS (16 numbers, row-major).
  bool setInitialPose(val cMo)
  {
    if (!matFromJS(cMo, m_init))
      return m_err.fail("need 16 numbers");
    m_initSet = true;
    return true;
  }

  // threshold: reprojection error in the normalized image plane (pixels / px); consensus: minimum
  // number of inliers; maxTrials.
  void setRansac(double threshold, unsigned consensus, int maxTrials)
  {
    m_ransacThreshold = threshold;
    m_ransacConsensus = consensus;
    m_ransacTrials = maxTrials;
  }
  void setVvs(double lambda, int iterMax)
  {
    m_lambda = lambda;
    m_vvsIter = iterMax;
  }

  // method: LAGRANGE, DEMENTHON, VIRTUAL_VS, DEMENTHON_VIRTUAL_VS, LAGRANGE_VIRTUAL_VS,
  // DEMENTHON_LAGRANGE_VIRTUAL_VS, RANSAC.
  // Returns {ok, cMo: Float64Array(16), residual (sum of squared normalized errors, ViSP's),
  //          rmsPx (if setCamera), ms, inliers (RANSAC: indices), error}.
  val compute(const std::string &method)
  {
    val r = val::object();
    vpPose::vpPoseMethodType m;
    if (method == "LAGRANGE")
      m = vpPose::LAGRANGE;
    else if (method == "DEMENTHON")
      m = vpPose::DEMENTHON;
    else if (method == "VIRTUAL_VS")
      m = vpPose::VIRTUAL_VS;
    else if (method == "DEMENTHON_VIRTUAL_VS")
      m = vpPose::DEMENTHON_VIRTUAL_VS;
    else if (method == "LAGRANGE_VIRTUAL_VS")
      m = vpPose::LAGRANGE_VIRTUAL_VS;
    else if (method == "DEMENTHON_LAGRANGE_VIRTUAL_VS")
      m = vpPose::DEMENTHON_LAGRANGE_VIRTUAL_VS;
    else if (method == "RANSAC")
      m = vpPose::RANSAC;
    else {
      m_err.fail("unknown method " + method);
      return fail(r);
    }
    if (m == vpPose::VIRTUAL_VS && !m_initSet) {
      m_err.fail("VIRTUAL_VS needs setInitialPose()");
      return fail(r);
    }
    if (m_pts.size() < 4) {
      m_err.fail("need at least 4 points");
      return fail(r);
    }
    vpHomogeneousMatrix cMo = m_init;
    std::vector<unsigned int> inl;
    bool ok = false;
    double t0 = nowMs();
    bool done = m_err.guard([&] {
      vpPose pose;
      for (const vpPoint &P : m_pts)
        pose.addPoint(P);
      pose.setLambda(m_lambda);
      pose.setVvsIterMax(m_vvsIter);
      if (m == vpPose::RANSAC) {
        pose.setRansacThreshold(m_ransacThreshold);
        pose.setRansacNbInliersToReachConsensus(m_ransacConsensus);
        pose.setRansacMaxTrials(m_ransacTrials);
        pose.setUseParallelRansac(false);
      }
      ok = pose.computePose(m, cMo);
      if (m == vpPose::RANSAC)
        inl = pose.getRansacInlierIndex();
    });
    double ms = nowMs() - t0;
    if (!done)
      return fail(r);
    if (!ok)
      m_err.fail("computePose returned false");
    // Residual over all points (not only RANSAC inliers).
    double res = 0, resPx = 0;
    for (const vpPoint &P0 : m_pts) {
      vpPoint P = P0;
      P.project(cMo);
      double dx = P.get_x() - P0.get_x(), dy = P.get_y() - P0.get_y();
      res += dx * dx + dy * dy;
      resPx += dx * dx * m_cam.get_px() * m_cam.get_px() + dy * dy * m_cam.get_py() * m_cam.get_py();
    }
    r.set("ok", ok);
    r.set("cMo", matToJS(cMo));
    r.set("residual", res);
    r.set("rmsPx", m_camSet ? std::sqrt(resPx / m_pts.size()) : NAN);
    r.set("ms", ms);
    std::vector<double> idx(inl.begin(), inl.end());
    r.set("inliers", toF64(idx));
    r.set("error", m_err.msg);
    return r;
  }

private:
  val fail(val r)
  {
    r.set("ok", false);
    r.set("error", m_err.msg);
    return r;
  }
  Err m_err;
  vpCameraParameters m_cam;
  bool m_camSet = false;
  std::vector<vpPoint> m_pts;
  vpHomogeneousMatrix m_init;
  bool m_initSet = false;
  double m_ransacThreshold = 0.0001;
  unsigned m_ransacConsensus = 4;
  int m_ransacTrials = 1000;
  double m_lambda = 0.9;
  int m_vvsIter = 200;
};

EMSCRIPTEN_BINDINGS(visp_pose)
{
  emscripten::class_<Pose>("Pose")
    .constructor<>()
    .function("getLastError", &Pose::getLastError)
    .function("setCamera", &Pose::setCamera)
    .function("setPoints", &Pose::setPoints)
    .function("getNbPoints", &Pose::getNbPoints)
    .function("setInitialPose", &Pose::setInitialPose)
    .function("setRansac", &Pose::setRansac)
    .function("setVvs", &Pose::setVvs)
    .function("compute", &Pose::compute);
}
