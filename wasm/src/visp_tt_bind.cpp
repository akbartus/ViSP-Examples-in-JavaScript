// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Template trackers (module tt) -> `TemplateTracker`.
// Trackers: SSD_INVERSE_COMPOSITIONAL (default), SSD_FORWARD_COMPOSITIONAL, ZNCC_INVERSE_COMPOSITIONAL.
// Warps: HOMOGRAPHY (default, 8 parameters), AFFINE (6 parameters).
// The ESM variants are deliberately not bound.

#include "visp_js_common.h"

#include <visp3/core/vpImagePoint.h>
#include <visp3/tt/vpTemplateTrackerSSDForwardCompositional.h>
#include <visp3/tt/vpTemplateTrackerSSDInverseCompositional.h>
#include <visp3/tt/vpTemplateTrackerWarpAffine.h>
#include <visp3/tt/vpTemplateTrackerWarpHomography.h>
#include <visp3/tt/vpTemplateTrackerZNCCInverseCompositional.h>
#include <visp3/tt/vpTemplateTrackerZone.h>

#include <cmath>
#include <memory>

using namespace vispjs;

class TemplateTracker
{
public:
  TemplateTracker() { setType("SSD_INVERSE_COMPOSITIONAL", "HOMOGRAPHY"); }
  ~TemplateTracker() { m_tracker.reset(); } // the tracker points at the warp: free it first
  const std::string &getLastError() const { return m_err.msg; }

  // Re-creates the tracker (settings below must be given again, then init()).
  bool setType(const std::string &tracker, const std::string &warp)
  {
    return m_err.guard([&] {
      std::unique_ptr<vpTemplateTrackerWarp> w;
      if (warp == "HOMOGRAPHY")
        w.reset(new vpTemplateTrackerWarpHomography());
      else if (warp == "AFFINE")
        w.reset(new vpTemplateTrackerWarpAffine());
      else
        throw vpException(vpException::badValue, "unknown warp " + warp + " (HOMOGRAPHY or AFFINE)");
      std::unique_ptr<vpTemplateTracker> t;
      if (tracker == "SSD_INVERSE_COMPOSITIONAL")
        t.reset(new vpTemplateTrackerSSDInverseCompositional(w.get()));
      else if (tracker == "SSD_FORWARD_COMPOSITIONAL")
        t.reset(new vpTemplateTrackerSSDForwardCompositional(w.get()));
      else if (tracker == "ZNCC_INVERSE_COMPOSITIONAL")
        t.reset(new vpTemplateTrackerZNCCInverseCompositional(w.get()));
      else
        throw vpException(vpException::badValue, "unknown tracker " + tracker +
                                                     " (SSD_INVERSE_COMPOSITIONAL, SSD_FORWARD_COMPOSITIONAL or "
                                                     "ZNCC_INVERSE_COMPOSITIONAL)");
      m_tracker.reset();
      m_warp = std::move(w);
      m_tracker = std::move(t);
      m_homography = (warp == "HOMOGRAPHY");
      m_ok = false;
      m_ref.clear();
    });
  }

  void setSampling(int si, int sj) { m_tracker->setSampling(si, sj); }
  void setLambda(double l) { m_tracker->setLambda(l); }
  void setIterationMax(unsigned n) { m_tracker->setIterationMax(n); }
  // Call before init().
  bool setPyramidal(unsigned levels, unsigned levelToStop)
  {
    return m_err.guard([&] { m_tracker->setPyramidal(levels, levelToStop); });
  }
  void setThresholdGradient(double t) { m_tracker->setThresholdGradient(t); }
  void setGain(double g) { m_tracker->setGain(g); }

  // pts: [u, v, ...]. delaunay = false: every 3 points form a triangle (e.g. a rectangle as two
  // triangles, 6 points). delaunay = true: a polygon (4 points -> 2 triangles; more -> Delaunay).
  // getCorners() returns the distinct init points warped by the current parameters.
  bool init(val gray, unsigned w, unsigned h, val pts, bool delaunay)
  {
    if (!m_img.load(gray, w, h, m_err))
      return false;
    std::vector<double> d;
    if (!readDoubles(pts, d) || d.size() < 6 || (!delaunay && d.size() % 6 != 0))
      return m_err.fail(delaunay ? "need at least 3 points" : "need 3*k points (triangles)");
    std::vector<vpImagePoint> ip;
    m_ref.clear();
    for (size_t i = 0; i + 1 < d.size(); i += 2) {
      ip.emplace_back(d[i + 1], d[i]);
      bool dup = false;
      for (size_t k = 0; k < m_ref.size(); k += 2)
        dup = dup || (std::fabs(m_ref[k] - d[i]) < 1e-9 && std::fabs(m_ref[k + 1] - d[i + 1]) < 1e-9);
      if (!dup) {
        m_ref.push_back(d[i]);
        m_ref.push_back(d[i + 1]);
      }
    }
    return (m_ok = m_err.guard([&] {
      m_tracker->resetTracker();
      m_tracker->initFromPoints(m_img.I, ip, delaunay);
    }));
  }

  bool track(val gray, unsigned w, unsigned h)
  {
    if (!m_ok)
      return m_err.fail("init first");
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return m_err.guard([&] { m_tracker->track(m_img.I); });
  }

  // Warp parameters (Float64Array, 8 for homography, 6 for affine; ViSP's p vector).
  val getParams() const
  {
    vpColVector p = m_tracker->getp();
    return toF64(p.data, p.size());
  }
  bool setParams(val p)
  {
    std::vector<double> d;
    if (!readDoubles(p, d) || d.size() != m_warp->getNbParam())
      return m_err.fail("wrong number of warp parameters");
    vpColVector v(static_cast<unsigned>(d.size()));
    for (size_t i = 0; i < d.size(); ++i)
      v[static_cast<unsigned>(i)] = d[i];
    return m_err.guard([&] { m_tracker->setp(v); });
  }
  // 3x3 row-major matrix mapping reference pixels (u, v, 1) to current pixels.
  val getHomography() const
  {
    vpColVector p = m_tracker->getp();
    double H[9];
    if (m_homography) {
      H[0] = 1 + p[0]; H[1] = p[3]; H[2] = p[6];
      H[3] = p[1]; H[4] = 1 + p[4]; H[5] = p[7];
      H[6] = p[2]; H[7] = p[5]; H[8] = 1;
    }
    else {
      H[0] = 1 + p[0]; H[1] = p[2]; H[2] = p[4];
      H[3] = p[1]; H[4] = 1 + p[3]; H[5] = p[5];
      H[6] = 0; H[7] = 0; H[8] = 1;
    }
    return toF64(H, 9);
  }
  // Warp reference points [u, v, ...] by the current parameters.
  val warpPoints(val pts)
  {
    std::vector<double> d;
    readDoubles(pts, d);
    return toF64(warpVec(d));
  }
  val getCorners() { return toF64(warpVec(m_ref)); }
  unsigned getNbIteration() const { return m_tracker->getNbIteration(); }
  bool getDiverge() const { return m_tracker->getDiverge(); }
  unsigned getNbParam() const { return m_warp->getNbParam(); }

private:
  std::vector<double> warpVec(const std::vector<double> &d)
  {
    size_t n = d.size() / 2;
    std::vector<double> u0(n), v0(n), u(n), v(n), out(2 * n);
    for (size_t i = 0; i < n; ++i) {
      u0[i] = d[2 * i];
      v0[i] = d[2 * i + 1];
    }
    if (n && !m_err.guard([&] {
          m_warp->warp(u0.data(), v0.data(), static_cast<int>(n), m_tracker->getp(), u.data(), v.data());
        }))
      return std::vector<double>(2 * n, NAN);
    for (size_t i = 0; i < n; ++i) {
      out[2 * i] = u[i];
      out[2 * i + 1] = v[i];
    }
    return out;
  }
  Err m_err;
  GrayLoader m_img;
  std::unique_ptr<vpTemplateTrackerWarp> m_warp;
  std::unique_ptr<vpTemplateTracker> m_tracker;
  std::vector<double> m_ref;
  bool m_homography = true;
  bool m_ok = false;
};

EMSCRIPTEN_BINDINGS(visp_tt)
{
  emscripten::class_<TemplateTracker>("TemplateTracker")
    .constructor<>()
    .function("getLastError", &TemplateTracker::getLastError)
    .function("setType", &TemplateTracker::setType)
    .function("setSampling", &TemplateTracker::setSampling)
    .function("setLambda", &TemplateTracker::setLambda)
    .function("setIterationMax", &TemplateTracker::setIterationMax)
    .function("setPyramidal", &TemplateTracker::setPyramidal)
    .function("setThresholdGradient", &TemplateTracker::setThresholdGradient)
    .function("setGain", &TemplateTracker::setGain)
    .function("init", &TemplateTracker::init)
    .function("track", &TemplateTracker::track)
    .function("getParams", &TemplateTracker::getParams)
    .function("setParams", &TemplateTracker::setParams)
    .function("getHomography", &TemplateTracker::getHomography)
    .function("warpPoints", &TemplateTracker::warpPoints)
    .function("getCorners", &TemplateTracker::getCorners)
    .function("getNbIteration", &TemplateTracker::getNbIteration)
    .function("getDiverge", &TemplateTracker::getDiverge)
    .function("getNbParam", &TemplateTracker::getNbParam);
}
