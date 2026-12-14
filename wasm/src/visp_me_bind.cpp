// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Moving-edges trackers: vpMeLine -> `MeLine`, vpMeEllipse -> `MeEllipse`.
// Image coordinates in and out are (u, v) = (column, row) in pixels.

#include "visp_js_common.h"

#include <visp3/core/vpImagePoint.h>
#include <visp3/me/vpMe.h>
#include <visp3/me/vpMeEllipse.h>
#include <visp3/me/vpMeLine.h>
#include <visp3/me/vpMeSite.h>

using namespace vispjs;

namespace
{
// Common moving-edge settings (defaults follow ViSP's tutorial-me-line-tracker / -ellipse-tracker).
struct MeSettings
{
  vpMe me;
  MeSettings()
  {
    me.setRange(20);
    me.setLikelihoodThresholdType(vpMe::NORMALIZED_THRESHOLD);
    me.setThreshold(20);
    me.setSampleStep(10);
    me.setMaskSize(5);
    me.setMaskNumber(180);
  }
  void set(unsigned range, double threshold, double sampleStep, unsigned maskSize)
  {
    me.setRange(range);
    me.setThreshold(threshold);
    me.setSampleStep(sampleStep);
    me.setMaskSize(maskSize);
  }
};

val sitesOf(const vpMeTracker &t)
{
  std::list<vpMeSite> l = t.getMeList();
  std::vector<double> out;
  out.reserve(l.size() * 3);
  for (const vpMeSite &s : l) {
    out.push_back(s.get_jfloat());
    out.push_back(s.get_ifloat());
    out.push_back(static_cast<double>(s.getState()));
  }
  return toF64(out);
}
} // namespace

class MeLine
{
public:
  MeLine() { m_line.setDisplay(vpMeSite::NONE); }
  const std::string &getLastError() const { return m_err.msg; }

  // range (pixels searched along the normal), threshold (normalized likelihood, ViSP's
  // NORMALIZED_THRESHOLD: ~20 for clear edges), sampleStep (pixels between sites), maskSize.
  void setMe(unsigned range, double threshold, double sampleStep, unsigned maskSize)
  {
    m_me.set(range, threshold, sampleStep, maskSize);
  }
  // false = ViSP's legacy OLD_THRESHOLD scale (thresholds around 1e4).
  void setNormalizedThreshold(bool on)
  {
    m_me.me.setLikelihoodThresholdType(on ? vpMe::NORMALIZED_THRESHOLD : vpMe::OLD_THRESHOLD);
  }

  bool init(val gray, unsigned w, unsigned h, double u1, double v1, double u2, double v2)
  {
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return m_err.guard([&] {
      m_line = vpMeLine();
      m_line.setDisplay(vpMeSite::NONE);
      m_line.setMe(&m_me.me);
      m_line.initTracking(m_img.I, vpImagePoint(v1, u1), vpImagePoint(v2, u2));
      m_ok = true;
    }) || (m_ok = false);
  }

  bool track(val gray, unsigned w, unsigned h)
  {
    if (!m_ok)
      return m_err.fail("init first");
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return m_err.guard([&] { m_line.track(m_img.I); });
  }

  // {rho, theta, a, b, c, u1, v1, u2, v2, nbPoints}. ViSP convention: i*cos(theta) + j*sin(theta) = rho
  // with i = v (row), j = u (column); a*i + b*j + c = 0.
  val getLine() const
  {
    val o = val::object();
    o.set("rho", m_line.getRho());
    o.set("theta", m_line.getTheta());
    vpColVector abc = m_line.get_ABC();
    o.set("a", abc[0]);
    o.set("b", abc[1]);
    o.set("c", abc[2]);
    vpImagePoint p1, p2;
    m_line.getExtremities(p1, p2);
    o.set("u1", p1.get_u());
    o.set("v1", p1.get_v());
    o.set("u2", p2.get_u());
    o.set("v2", p2.get_v());
    o.set("nbPoints", m_line.getNbPoints());
    return o;
  }
  double getRho() const { return m_line.getRho(); }
  double getTheta() const { return m_line.getTheta(); }
  int getNbPoints() const { return m_line.getNbPoints(); }
  // Float64Array [u, v, state, ...]; state 0 = tracked (vpMeSite::NO_SUPPRESSION).
  val getSites() const { return sitesOf(m_line); }

private:
  Err m_err;
  GrayLoader m_img;
  MeSettings m_me;
  vpMeLine m_line;
  bool m_ok = false;
};

class MeEllipse
{
public:
  MeEllipse() { m_el.setDisplay(vpMeSite::NONE); }
  const std::string &getLastError() const { return m_err.msg; }

  void setMe(unsigned range, double threshold, double sampleStep, unsigned maskSize)
  {
    m_me.set(range, threshold, sampleStep, maskSize);
  }
  void setNormalizedThreshold(bool on)
  {
    m_me.me.setLikelihoodThresholdType(on ? vpMe::NORMALIZED_THRESHOLD : vpMe::OLD_THRESHOLD);
  }

  // pts: [u, v, ...] at least 5 edge points (3 for a circle), spread around the contour.
  bool init(val gray, unsigned w, unsigned h, val pts, bool circle)
  {
    if (!m_img.load(gray, w, h, m_err))
      return false;
    std::vector<double> d;
    if (!readDoubles(pts, d) || d.size() < (circle ? 6u : 10u))
      return m_err.fail(circle ? "need at least 3 points" : "need at least 5 points");
    std::vector<vpImagePoint> ip;
    for (size_t i = 0; i + 1 < d.size(); i += 2)
      ip.emplace_back(d[i + 1], d[i]);
    return m_err.guard([&] {
      reset();
      m_el.initTracking(m_img.I, ip, circle, false);
      m_ok = true;
    }) || (m_ok = false);
  }

  // From the ellipse parameters (uc, vc, n20, n11, n02) in pixels (normalized centred moments).
  bool initFromParams(val gray, unsigned w, unsigned h, double uc, double vc, double n20, double n11, double n02,
                      bool circle)
  {
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return m_err.guard([&] {
      reset();
      vpColVector p(5);
      p[0] = uc;
      p[1] = vc;
      p[2] = n20;
      p[3] = n11;
      p[4] = n02;
      m_el.initTracking(m_img.I, p, nullptr, nullptr, circle);
      m_ok = true;
    }) || (m_ok = false);
  }

  bool track(val gray, unsigned w, unsigned h)
  {
    if (!m_ok)
      return m_err.fail("init first");
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return m_err.guard([&] { m_el.track(m_img.I); });
  }

  // {uc, vc, n20, n11, n02, a, b, e, area, nbPoints, expectedDensity}
  val getEllipse() const
  {
    val o = val::object();
    vpImagePoint c = m_el.getCenter();
    o.set("uc", c.get_u());
    o.set("vc", c.get_v());
    vpColVector n = m_el.get_nij(), abe = m_el.get_ABE();
    o.set("n20", n[0]);
    o.set("n11", n[1]);
    o.set("n02", n[2]);
    o.set("a", abe[0]);
    o.set("b", abe[1]);
    o.set("e", abe[2]);
    o.set("area", m_el.getArea());
    o.set("nbPoints", m_el.getNumberOfGoodPoints());
    o.set("expectedDensity", m_el.getExpectedDensity());
    return o;
  }
  val getSites() const { return sitesOf(m_el); }

private:
  void reset()
  {
    m_el = vpMeEllipse();
    m_el.setDisplay(vpMeSite::NONE);
    m_el.setMe(&m_me.me);
  }
  Err m_err;
  GrayLoader m_img;
  MeSettings m_me;
  vpMeEllipse m_el;
  bool m_ok = false;
};

EMSCRIPTEN_BINDINGS(visp_me)
{
  emscripten::class_<MeLine>("MeLine")
    .constructor<>()
    .function("getLastError", &MeLine::getLastError)
    .function("setMe", &MeLine::setMe)
    .function("setNormalizedThreshold", &MeLine::setNormalizedThreshold)
    .function("init", &MeLine::init)
    .function("track", &MeLine::track)
    .function("getLine", &MeLine::getLine)
    .function("getRho", &MeLine::getRho)
    .function("getTheta", &MeLine::getTheta)
    .function("getNbPoints", &MeLine::getNbPoints)
    .function("getSites", &MeLine::getSites);

  emscripten::class_<MeEllipse>("MeEllipse")
    .constructor<>()
    .function("getLastError", &MeEllipse::getLastError)
    .function("setMe", &MeEllipse::setMe)
    .function("setNormalizedThreshold", &MeEllipse::setNormalizedThreshold)
    .function("init", &MeEllipse::init)
    .function("initFromParams", &MeEllipse::initFromParams)
    .function("track", &MeEllipse::track)
    .function("getEllipse", &MeEllipse::getEllipse)
    .function("getSites", &MeEllipse::getSites);
}
