// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Blob tracker: vpDot2 -> `DotBlob`. Coordinates are (u, v) = (column, row) in pixels.

#include "visp_js_common.h"

#include <visp3/blob/vpDot2.h>
#include <visp3/core/vpImagePoint.h>
#include <visp3/core/vpRect.h>

#include <list>

using namespace vispjs;

namespace
{
val dotToJS(const vpDot2 &d)
{
  val o = val::object();
  vpImagePoint c = d.getCog();
  o.set("u", c.get_u());
  o.set("v", c.get_v());
  o.set("area", d.getArea());
  vpRect r = d.getBBox();
  o.set("left", r.getLeft());
  o.set("top", r.getTop());
  o.set("width", r.getWidth());
  o.set("height", r.getHeight());
  return o;
}
} // namespace

class DotBlob
{
public:
  DotBlob() { setup(m_dot); }
  const std::string &getLastError() const { return m_err.msg; }

  // Tolerances in [0, 1] (ViSP defaults 0.8, 0.65, 0.65). ellipsoidShapePrecision 0 disables the
  // ellipse-shape test.
  bool setPrecision(double grayLevelPrecision, double sizePrecision, double ellipsoidShapePrecision)
  {
    return m_err.guard([&] {
      m_dot.setGrayLevelPrecision(grayLevelPrecision);
      m_dot.setSizePrecision(sizePrecision);
      m_dot.setEllipsoidShapePrecision(ellipsoidShapePrecision);
    });
  }
  bool setEllipsoidBadPointsPercentage(double pct)
  {
    return m_err.guard([&] { m_dot.setEllipsoidBadPointsPercentage(pct); });
  }
  bool setMaxSizeSearchDistPrecision(double p)
  {
    return m_err.guard([&] { m_dot.setMaxSizeSearchDistPrecision(p); });
  }

  // Blob model used by searchDotsInArea() when no blob was initialised: expected size in pixels,
  // area in pixels^2, gray-level range of the blob interior.
  bool setModel(double width, double height, double area, unsigned grayMin, unsigned grayMax)
  {
    return m_err.guard([&] {
      m_dot.setWidth(width);
      m_dot.setHeight(height);
      m_dot.setArea(area);
      m_dot.setGrayLevelMin(grayMin);
      m_dot.setGrayLevelMax(grayMax);
    });
  }

  // Seed (u, v) inside the blob. Gray-level bounds are derived from the seed and the gray precision.
  // size: expected blob size in pixels (0 = unknown).
  bool initTracking(val gray, unsigned w, unsigned h, double u, double v, unsigned size)
  {
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return (m_ok = m_err.guard([&] { m_dot.initTracking(m_img.I, vpImagePoint(v, u), size); }));
  }
  // Same with explicit gray-level bounds of the blob interior.
  bool initTrackingLevels(val gray, unsigned w, unsigned h, double u, double v, unsigned grayMin, unsigned grayMax,
                          unsigned size)
  {
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return (m_ok = m_err.guard([&] { m_dot.initTracking(m_img.I, vpImagePoint(v, u), grayMin, grayMax, size); }));
  }

  bool track(val gray, unsigned w, unsigned h)
  {
    if (!m_ok)
      return m_err.fail("init first");
    if (!m_img.load(gray, w, h, m_err))
      return false;
    return m_err.guard([&] { m_dot.track(m_img.I); });
  }

  val getCog() const
  {
    val o = val::object();
    vpImagePoint c = m_dot.getCog();
    o.set("u", c.get_u());
    o.set("v", c.get_v());
    return o;
  }
  double getArea() const { return m_dot.getArea(); }
  double getWidth() const { return m_dot.getWidth(); }
  double getHeight() const { return m_dot.getHeight(); }
  val getBBox() const
  {
    vpRect r = m_dot.getBBox();
    val o = val::object();
    o.set("left", r.getLeft());
    o.set("top", r.getTop());
    o.set("width", r.getWidth());
    o.set("height", r.getHeight());
    return o;
  }
  // Second-order normalized centred moments {n20, n11, n02} (computed by the tracker).
  val getMoments() const
  {
    vpColVector n = m_dot.get_nij();
    val o = val::object();
    o.set("n20", n[0]);
    o.set("n11", n[1]);
    o.set("n02", n[2]);
    return o;
  }
  val getGrayLevels() const
  {
    val o = val::object();
    o.set("min", m_dot.getGrayLevelMin());
    o.set("max", m_dot.getGrayLevelMax());
    o.set("mean", m_dot.getMeanGrayLevel());
    return o;
  }
  // Contour points Float64Array [u, v, ...].
  val getEdges() const
  {
    std::list<vpImagePoint> l = m_dot.getEdges();
    std::vector<double> out;
    out.reserve(2 * l.size());
    for (const vpImagePoint &p : l) {
      out.push_back(p.get_u());
      out.push_back(p.get_v());
    }
    return toF64(out);
  }

  // Finds the blobs similar to this one (the tracked blob, or the model given with setModel) in the
  // area (u, v, aw, ah); aw = 0 or ah = 0 = whole image. Returns [{u, v, area, left, top, width, height}].
  // The result can include the blob being tracked itself.
  val searchDotsInArea(val gray, unsigned w, unsigned h, int u, int v, unsigned aw, unsigned ah)
  {
    val arr = val::array();
    if (!m_img.load(gray, w, h, m_err))
      return arr;
    m_err.guard([&] {
      std::list<vpDot2> dots;
      if (aw == 0 || ah == 0)
        m_dot.searchDotsInArea(m_img.I, 0, 0, w, h, dots);
      else
        m_dot.searchDotsInArea(m_img.I, u, v, aw, ah, dots);
      for (const vpDot2 &d : dots)
        arr.call<void>("push", dotToJS(d));
    });
    return arr;
  }

private:
  static void setup(vpDot2 &d)
  {
    d.setGraphics(false);
    d.setComputeMoments(true);
  }
  Err m_err;
  GrayLoader m_img;
  vpDot2 m_dot;
  bool m_ok = false;
};

EMSCRIPTEN_BINDINGS(visp_blob)
{
  emscripten::class_<DotBlob>("DotBlob")
    .constructor<>()
    .function("getLastError", &DotBlob::getLastError)
    .function("setPrecision", &DotBlob::setPrecision)
    .function("setEllipsoidBadPointsPercentage", &DotBlob::setEllipsoidBadPointsPercentage)
    .function("setMaxSizeSearchDistPrecision", &DotBlob::setMaxSizeSearchDistPrecision)
    .function("setModel", &DotBlob::setModel)
    .function("initTracking", &DotBlob::initTracking)
    .function("initTrackingLevels", &DotBlob::initTrackingLevels)
    .function("track", &DotBlob::track)
    .function("getCog", &DotBlob::getCog)
    .function("getArea", &DotBlob::getArea)
    .function("getWidth", &DotBlob::getWidth)
    .function("getHeight", &DotBlob::getHeight)
    .function("getBBox", &DotBlob::getBBox)
    .function("getMoments", &DotBlob::getMoments)
    .function("getGrayLevels", &DotBlob::getGrayLevels)
    .function("getEdges", &DotBlob::getEdges)
    .function("searchDotsInArea", &DotBlob::searchDotsInArea);
}
