// Embind driver for ViSP's render-based tracker (RBT) without Panda3D. Copyright (C) 2026 Akbar S.
// GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Built only by wasm/build_rbt.sh (into wasm/visp_rbt.js); empty for wasm/build.sh.
//
// ViSP's vpRBTracker (modules/tracker/rbt/src/core/vpRBTracker.cpp) renders the object with Panda3D. Here the page
// renders it with WebGL2 instead and hands the buffers to RbtTracker, which runs ViSP's own RBT classes
// (vpRBSilhouetteMeTracker, vpRBSilhouetteCCDTracker, vpRBKltTracker, vpColorHistogramMask,
// vpSilhouettePointsExtractionSettings, compiled from the ViSP sources) and mirrors vpRBTracker::track():
//   beginFrame()  = the start of track() + the pose / clipping / bounding-box part of vpRBTracker::updateRender()
//                   and vpObjectCentricRenderer::computeClipping() / computeBoundingBox() / beforeFrameRendered()
//   setRender()   = vpPanda3DGeometryRenderer::getRender() (normals + depth) and a C++ port of the
//                   vpPanda3DDepthCannyFilter shader and its getRender() (silhouette orientation + validity)
//   finishFrame() = the rest of track(): mask, silhouette points, feature extraction / tracking, VVS loop.
// Not mirrored: visual odometry, drift detection, the convergence metric (the tutorial's dragon.json uses none
// of the first and last; without a metric vpRBTracker renders every frame, as here).

#if defined(VISPJS_BUILD_RBT)

#include "visp_js_common.h"

#include <visp3/core/vpDisplay.h>
#include <visp3/core/vpExponentialMap.h>
#include <visp3/core/vpImageConvert.h>
#include <visp3/core/vpMeterPixelConversion.h>
#include <visp3/core/vpVelocityTwistMatrix.h>

#include <visp3/rbt/vpColorHistogramMask.h>
#include <visp3/rbt/vpRBFeatureTracker.h>
#include <visp3/rbt/vpRBFeatureTrackerInput.h>
#include <visp3/rbt/vpRBKltTracker.h>
#include <visp3/rbt/vpRBSilhouetteCCDTracker.h>
#include <visp3/rbt/vpRBSilhouetteMeTracker.h>
#include <visp3/rbt/vpRBSilhouettePointsExtractionSettings.h>
#include <visp3/rbt/vpTemporalWeighting.h>

#include <cmath>
#include <limits>
#include <memory>

using namespace vispjs;

namespace
{
// A vpDisplay that draws nothing and records the points and crosses the trackers' display() methods draw,
// so the page can show ViSP's own feature display (colours included).
class vpDisplayRecorder : public vpDisplay
{
public:
  std::vector<float> pts; // u, v, r, g, b, tracker index
  float tag = 0.f;
  void rec(const vpImagePoint &ip, const vpColor &c)
  {
    pts.insert(pts.end(), { static_cast<float>(ip.get_u()), static_cast<float>(ip.get_v()), static_cast<float>(c.R),
                            static_cast<float>(c.G), static_cast<float>(c.B), tag });
  }
  void clearDisplay(const vpColor & = vpColor::white) override { }
  void closeDisplay() override { }
  void displayArrow(const vpImagePoint &, const vpImagePoint &, const vpColor & = vpColor::white, unsigned int = 4,
                    unsigned int = 2, unsigned int = 1) override { }
  void displayCharString(const vpImagePoint &, const char *, const vpColor & = vpColor::green) { }
  void displayCircle(const vpImagePoint &, unsigned int, const vpColor &, bool = false, unsigned int = 1) override { }
  void displayCross(const vpImagePoint &ip, unsigned int, const vpColor &c, unsigned int = 1) override { rec(ip, c); }
  void displayDotLine(const vpImagePoint &, const vpImagePoint &, const vpColor &, unsigned int = 1) override { }
  void displayLine(const vpImagePoint &, const vpImagePoint &, const vpColor &, unsigned int = 1) override { }
  void displayImage(const vpImage<unsigned char> &) override { }
  void displayImage(const vpImage<vpRGBa> &) override { }
  void displayImageROI(const vpImage<unsigned char> &, const vpImagePoint &, unsigned int, unsigned int) override { }
  void displayImageROI(const vpImage<vpRGBa> &, const vpImagePoint &, unsigned int, unsigned int) override { }
  void displayPoint(const vpImagePoint &ip, const vpColor &c, unsigned int = 1) override { rec(ip, c); }
  void displayRectangle(const vpImagePoint &, unsigned int, unsigned int, const vpColor &, bool = false,
                        unsigned int = 1) override { }
  void displayRectangle(const vpImagePoint &, const vpImagePoint &, const vpColor &, bool = false,
                        unsigned int = 1) override { }
  void displayRectangle(const vpRect &, const vpColor &, bool = false, unsigned int = 1) override { }
  void displayText(const vpImagePoint &, const std::string &, const vpColor & = vpColor::green) override { }
  void flushDisplay() override { }
  void flushDisplayROI(const vpImagePoint &, unsigned int, unsigned int) override { }
  bool getClick(bool = true) override { return false; }
  bool getClick(vpImagePoint &, bool = true) override { return false; }
  bool getClick(vpImagePoint &, vpMouseButton::vpMouseButtonType &, bool = true) override { return false; }
  bool getClickUp(vpImagePoint &, vpMouseButton::vpMouseButtonType &, bool = true) override { return false; }
  bool getKeyboardEvent(bool = true) override { return false; }
  bool getKeyboardEvent(std::string &, bool = true) override { return false; }
  bool getPointerMotionEvent(vpImagePoint &) override { return false; }
  bool getPointerPosition(vpImagePoint &) override { return false; }
  unsigned int getScreenHeight() override { return 0; }
  void getScreenSize(unsigned int &w, unsigned int &h) override { w = h = 0; }
  unsigned int getScreenWidth() override { return 0; }
  void init(vpImage<unsigned char> &I, int = -1, int = -1, const std::string & = "") override { I.display = this; }
  void init(vpImage<vpRGBa> &I, int = -1, int = -1, const std::string & = "") override { I.display = this; }
  void init(unsigned int, unsigned int, int = -1, int = -1, const std::string & = "") override { }
  void setFont(const std::string &) override { }
  void setTitle(const std::string &) override { }
  void setWindowPosition(int, int) override { }
  void getImage(vpImage<vpRGBa> &) override { }
};

// Small readers for a JS object laid out like the RBT JSON configuration (tutorial-tracking-rbt, section 4.2).
bool has(const val &o, const char *k) { return !o.isUndefined() && !o.isNull() && o.hasOwnProperty(k); }
double num(const val &o, const char *k, double d) { return has(o, k) ? o[k].as<double>() : d; }
bool flag(const val &o, const char *k, bool d) { return has(o, k) ? o[k].as<bool>() : d; }
std::string str(const val &o, const char *k, const std::string &d) { return has(o, k) ? o[k].as<std::string>() : d; }

// vpTemporalWeighting::parseTemporalWeighting() (vpTemporalWeighting.cpp) without nlohmann::json
std::shared_ptr<vpTemporalWeighting> parseWeight(const val &w)
{
  if (w.isNumber())
    return std::make_shared<vpFixedTemporalWeighting>(w.as<double>());
  if (w.isUndefined() || w.isNull())
    return std::make_shared<vpFixedTemporalWeighting>(1.0);
  bool increasing = flag(w, "increasing", true);
  double power = num(w, "slopePower", 1.0);
  if ((!increasing && power > 0.0) || (increasing && power < 0.0))
    power = -power;
  return std::make_shared<vpSigmoidTemporalWeighting>(num(w, "minWeight", 0.0), num(w, "maxWeight", 1.0),
                                                     num(w, "midpointLocation", 0.5), power);
}

// from_json(vpMe) (vpMe.h), for the keys the RBT tutorial uses
void parseMe(const val &j, vpMe &me)
{
  if (has(j, "thresholdType"))
    me.setLikelihoodThresholdType(str(j, "thresholdType", "normalized") == "old" ? vpMe::OLD_THRESHOLD
                                                                               : vpMe::NORMALIZED_THRESHOLD);
  me.setThreshold(num(j, "threshold", me.getThreshold()));
  me.setThresholdMarginRatio(num(j, "thresholdMarginRatio", me.getThresholdMarginRatio()));
  me.setMinThreshold(num(j, "minThreshold", me.getMinThreshold()));
  if (has(j, "mu")) {
    me.setMu1(j["mu"][0].as<double>());
    me.setMu2(j["mu"][1].as<double>());
  }
  me.setMinSampleStep(num(j, "minSampleStep", me.getMinSampleStep()));
  me.setSampleStep(num(j, "sampleStep", me.getSampleStep()));
  me.setRange(static_cast<unsigned int>(num(j, "range", me.getRange())));
  me.setMaskSize(static_cast<unsigned int>(num(j, "maskSize", me.getMaskSize())));
  me.setStrip(static_cast<int>(num(j, "strip", me.getStrip())));
  if (has(j, "nMask"))
    me.setMaskNumber(static_cast<unsigned int>(num(j, "nMask", 180)));
}

const char *stopName(int r)
{
  switch (r) {
  case 1: return "max iterations";
  case 2: return "converged";
  case 3: return "not enough features";
  case 4: return "object not in image";
  case 5: return "exception";
  default: return "";
  }
}
} // namespace

class RbtTracker
{
public:
  RbtTracker()
  {
    // vpRBTracker::vpRBTracker() defaults
    m_cam.initPersProjWithoutDistortion(600, 600, 320, 240);
  }

  std::string getLastError() const { return m_err.msg; }

  // vpRBTracker::setCameraParameters()
  bool setCamera(double px, double py, double u0, double v0, unsigned w, unsigned h)
  {
    return m_err.guard([&] {
      if (w == 0 || h == 0)
        throw vpException(vpException::badValue, "Image dimensions must be greater than 0");
      m_cam.initPersProjWithoutDistortion(px, py, u0, v0);
      m_w = w;
      m_h = h;
    });
  }

  // The 3D bounding box of the mesh (object frame, metres): Panda3D's calc_tight_bounds() in
  // vpObjectCentricRenderer::computeBoundingBox3DPoints().
  bool setModelExtents(val minXYZ, val maxXYZ)
  {
    return m_err.guard([&] {
      std::vector<double> a, b;
      if (!readDoubles(minXYZ, a) || !readDoubles(maxXYZ, b) || a.size() < 3 || b.size() < 3)
        throw vpException(vpException::badValue, "extents need 3 numbers each");
      m_bb3D.clear();
      for (unsigned int i = 0; i < 8; ++i)
        m_bb3D.push_back(vpColVector({ (i & 1) ? b[0] : a[0], (i & 2) ? b[1] : a[1], (i & 4) ? b[2] : a[2], 1.0 }));
      m_tMin = vpTranslationVector(a[0], a[1], a[2]);
      m_tMax = vpTranslationVector(b[0], b[1], b[2]);
    });
  }

  // vpRBTracker::loadConfiguration() for an object with the same layout as the JSON file (subset: vvs,
  // silhouetteExtractionSettings, mask (histogram), features silhouetteMe / silhouetteColor / klt).
  bool configure(val j)
  {
    return m_err.guard([&] {
      m_firstIteration = true;
      m_trackers.clear();
      m_kinds.clear();
      m_mask = nullptr;

      const val vvs = j["vvs"];
      m_vvsIterations = static_cast<unsigned int>(num(vvs, "maxIterations", m_vvsIterations));
      m_lambda = num(vvs, "gain", m_lambda);
      m_muInit = num(vvs, "mu", m_muInit);
      m_muIterFactor = num(vvs, "muIterFactor", m_muIterFactor);
      m_scaleInvariantOptim = flag(vvs, "scaleInvariant", m_scaleInvariantOptim);

      // from_json(vpSilhouettePointsExtractionSettings) (vpRBSilhouettePointsExtractionSettings.h)
      const val s = j["silhouetteExtractionSettings"];
      const val th = s["threshold"], sa = s["sampling"];
      m_depthSilhouetteSettings.setThresholdIsRelative(str(th, "type", "relative") == "relative");
      m_depthSilhouetteSettings.setThreshold(num(th, "value", 0.1));
      m_depthSilhouetteSettings.setPreferPreviousPoints(flag(sa, "reusePreviousPoints", false));
      m_depthSilhouetteSettings.setMaxCandidates(static_cast<int>(num(sa, "numPoints", 0)));
      m_depthSilhouetteSettings.setSampleStep(static_cast<unsigned int>(num(sa, "samplingRate", 1)));

      if (has(j, "mask") && !j["mask"].isNull()) {
        // vpColorHistogramMask::loadJsonConfiguration()
        const val m = j["mask"];
        if (str(m, "type", "histogram") != "histogram")
          throw vpException(vpException::badValue, "only the histogram mask is available");
        auto mask = std::make_shared<vpColorHistogramMask>();
        mask->setBinNumber(static_cast<unsigned int>(num(m, "bins", 32)));
        mask->setBackgroundUpdateRate(static_cast<float>(num(m, "backgroundUpdateRate", 0.1)));
        mask->setObjectUpdateRate(static_cast<float>(num(m, "objectUpdateRate", 0.1)));
        mask->setDepthErrorTolerance(static_cast<float>(num(m, "maxDepthError", 0.01)));
        mask->setComputeOnlyOnBoundingBox(flag(m, "computeOnlyOnBoundingBox", false));
        m_mask = mask;
      }

      const val features = j["features"];
      const unsigned n = features["length"].as<unsigned>();
      for (unsigned i = 0; i < n; ++i) {
        const val f = features[i];
        const std::string type = str(f, "type", "");
        std::shared_ptr<vpRBFeatureTracker> t;
        if (type == "silhouetteMe") { // vpRBSilhouetteMeTracker::loadJsonConfiguration()
          auto me = std::make_shared<vpRBSilhouetteMeTracker>();
          me->setNumCandidates(static_cast<unsigned int>(num(f, "numCandidates", me->getNumCandidates())));
          me->setSinglePointConvergenceThreshold(
            num(f, "convergencePixelThreshold", me->getSinglePointConvergenceThreshold()));
          me->setGlobalConvergenceMinimumRatio(num(f, "convergenceRatio", me->getGlobalConvergenceMinimumRatio()));
          if (has(f, "movingEdge"))
            parseMe(f["movingEdge"], me->getMe());
          me->setShouldUseMask(flag(f, "useMask", false));
          me->setMinimumMaskConfidence(static_cast<float>(num(f, "minMaskConfidence", 0.0)));
          t = me;
        }
        else if (type == "silhouetteColor") { // vpRBSilhouetteCCDTracker::loadJsonConfiguration()
          auto ccd = std::make_shared<vpRBSilhouetteCCDTracker>();
          ccd->setTemporalSmoothingFactor(num(f, "temporalSmoothing", ccd->getTemporalSmoothingFactor()));
          ccd->setShouldUseMask(flag(f, "useMask", false));
          ccd->setMinimumMaskConfidence(num(f, "minMaskConfidence", 0.0));
          ccd->setMaxNumPoints(static_cast<unsigned int>(num(f, "maxNumPoints", 0)));
          vpCCDParameters p = ccd->getCCDParameters(); // from_json(vpCCDParameters)
          if (has(f, "ccd")) {
            const val c = f["ccd"];
            p.alpha = num(c, "alpha", p.alpha);
            p.beta = num(c, "beta", p.beta);
            p.kappa = num(c, "kappa", p.kappa);
            p.covarianceIterDecreaseFactor = num(c, "covarianceIterDecreaseFactor", p.covarianceIterDecreaseFactor);
            p.h = static_cast<int>(num(c, "h", p.h));
            p.start_h = p.h;
            p.delta_h = static_cast<int>(num(c, "delta_h", p.delta_h));
            p.start_delta_h = p.delta_h;
            if (has(c, "min_h"))
              p.min_h = static_cast<int>(num(c, "min_h", p.min_h));
            else
              p.min_h = p.start_h;
          }
          ccd->setCCDParameters(p);
          t = ccd;
        }
        else if (type == "klt") { // vpRBKltTracker::loadJsonConfiguration() + from_json(vpKltOpencv)
          auto klt = std::make_shared<vpRBKltTracker>();
          vpKltOpencv &k = klt->getKltTracker();
          k.setMaxFeatures(static_cast<int>(num(f, "maxFeatures", 10000)));
          k.setWindowSize(static_cast<int>(num(f, "windowSize", 5)));
          k.setQuality(num(f, "quality", 0.01));
          k.setMinDistance(num(f, "minDistance", 5));
          k.setUseHarris(static_cast<int>(num(f, "useHarris", 1)));
          k.setHarrisFreeParameter(num(f, "harris", 0.01));
          k.setBlockSize(static_cast<int>(num(f, "blockSize", 3)));
          k.setPyramidLevels(static_cast<int>(num(f, "pyramidLevels", 3)));
          klt->setMinimumNumberOfPoints(static_cast<unsigned int>(num(f, "minimumNumPoints", klt->getMinimumNumberOfPoints())));
          klt->setMinimumDistanceNewPoints(num(f, "newPointsMinPixelDistance", klt->getMinimumDistanceNewPoints()));
          klt->setFilteringMaxReprojectionError(num(f, "maxReprojectionErrorPixels", klt->getFilteringMaxReprojectionError()));
          klt->setShouldUseMask(flag(f, "useMask", false));
          klt->setMinimumMaskConfidence(static_cast<float>(num(f, "minMaskConfidence", 0.0)));
          t = klt;
        }
        else {
          throw vpException(vpException::badValue, "unknown feature type '%s' (this build has silhouetteMe, "
                            "silhouetteColor and klt)", type.c_str());
        }
        // vpRBFeatureTracker::loadJsonConfiguration()
        t->setTrackerWeight(parseWeight(f["weight"]));
        t->setFeaturesShouldBeDisplayed(flag(f, "display", true));
        m_trackers.push_back(t);
        m_kinds.push_back(type);
      }
    });
  }

  // vpRBTracker::setPose()
  bool setPose(val cMo)
  {
    return m_err.guard([&] {
      vpHomogeneousMatrix M;
      if (!matFromJS(cMo, M))
        throw vpException(vpException::badValue, "cMo needs 16 numbers");
      m_cMo = M;
      m_cMoPrev = M;
    });
  }
  val getPose() const { return matToJS(m_cMo); }

  // vpRBTracker::reset()
  void reset()
  {
    m_previousFrame = vpRBFeatureTrackerInput();
    m_currentFrame = vpRBFeatureTrackerInput();
    m_firstIteration = true;
    m_cMoPrev = m_cMo;
    for (auto &t : m_trackers)
      t->reset();
    if (m_mask)
      m_mask->reset();
  }

  // Start of vpRBTracker::track(I, IRGB) + the CPU part of updateRender(): takes the RGBA image and returns what to
  // render: { cMo (16, row-major), zNear, zFar, bbox: [left, top, right, bottom] (pixels, inclusive) }.
  val beginFrame(val rgba, unsigned w, unsigned h)
  {
    val out = val::object();
    bool ok = m_err.guard([&] {
      if (w != m_w || h != m_h)
        throw vpException(vpException::dimensionError, "image is %ux%u, the camera was set for %ux%u", w, h, m_w, m_h);
      if (m_bb3D.empty())
        throw vpException(vpException::notInitialized, "setModelExtents() was not called");
      if (m_trackers.empty())
        throw vpException(vpException::notInitialized, "no feature tracker configured");
      m_input = vpRBFeatureTrackerInput();
      m_input.IRGB.resize(h, w);
      if (!copyTyped(rgba, reinterpret_cast<unsigned char *>(m_input.IRGB.bitmap), 4 * static_cast<size_t>(w) * h))
        throw vpException(vpException::badValue, "RGBA array shorter than 4*w*h");
      vpImageConvert::convert(m_input.IRGB, m_input.I);
      m_input.cam = m_cam;
      m_haveRender = false;

      // updateRender(frame, m_cMo): clipping from the 3D box, object extents, bounding box with a 3 px margin
      vpRBRenderData &r = m_input.renders;
      r.cMo = m_cMo;
      float clipNear, clipFar;
      computeClipping(m_cMo, clipNear, clipFar);
      r.zNear = std::max(0.001f, clipNear);
      r.zFar = clipFar;
      r.objectDiameter = (m_tMax - m_tMin).frobeniusNorm();
      r.objectCenter = vpTranslationVector((m_tMax - m_tMin) / 2.0); // as in vpRBTracker::updateRender()
      vpRect bb = computeBoundingBox(m_cMo);
      const double delta = 3.0; // vpObjectCentricRenderer::beforeFrameRendered()
      bb.setTop(std::max(bb.getTop() - delta, 0.0));
      bb.setLeft(std::max(bb.getLeft() - delta, 0.0));
      bb.setBottom(std::min(bb.getBottom() + delta, static_cast<double>(m_h - 1)));
      bb.setRight(std::min(bb.getRight() + delta, static_cast<double>(m_w - 1)));
      r.boundingBox = bb;
      out.set("cMo", matToJS(m_cMo));
      out.set("zNear", r.zNear);
      out.set("zFar", r.zFar);
      val b = val::array();
      b.call<void>("push", bb.getLeft(), bb.getTop(), bb.getRight(), bb.getBottom());
      out.set("bbox", b);
    });
    out.set("ok", ok);
    return out;
  }

  // The render at the pose from beginFrame(), as WebGL reads it (rows bottom-up) for the pixel rectangle
  // x0..x0+bw-1, y0..y0+bh-1 (image coordinates, y0 = top row): RGBA per pixel, RGB = surface normal in the object
  // frame, A = depth Z in metres (0 = no object). Float32Array (like vpPanda3DGeometryRenderer, not fast), or
  // Uint8Array encoded like its "fast" shader: RGB = (n + 1) / 2, A = Z / zFar.
  // Fills renders.normals / depth, then renders.silhouetteCanny / isSilhouette (vpPanda3DDepthCannyFilter).
  bool setRender(val buf, unsigned x0, unsigned y0, unsigned bw, unsigned bh)
  {
    return m_err.guard([&] {
      const double t0 = nowMs();
      vpRBRenderData &r = m_input.renders;
      if (x0 + bw > m_w || y0 + bh > m_h)
        throw vpException(vpException::dimensionError, "render rectangle outside the image");
      const size_t n = static_cast<size_t>(bw) * bh * 4;
      const bool isFloat = buf["BYTES_PER_ELEMENT"].as<int>() == 4;
      m_renderF.resize(isFloat ? n : 0);
      m_render8.resize(isFloat ? 0 : n);
      if (!(isFloat ? copyTyped(buf, m_renderF.data(), n) : copyTyped(buf, m_render8.data(), n)))
        throw vpException(vpException::badValue, "render buffer shorter than 4*bw*bh");
      r.normals.resize(m_h, m_w);
      r.depth.resize(m_h, m_w, 0.f);
      const float farV = static_cast<float>(r.zFar);
      for (unsigned i = 0; i < bh; ++i) {
        const size_t row = static_cast<size_t>(bh - 1 - i) * bw * 4; // bottom-up, as Panda3D's RAM image
        vpRGBf *nr = r.normals[y0 + i];
        float *dr = r.depth[y0 + i];
        for (unsigned j = 0; j < bw; ++j) {
          const size_t k = row + 4 * j;
          if (isFloat) {
            nr[x0 + j] = vpRGBf(m_renderF[k], m_renderF[k + 1], m_renderF[k + 2]);
            dr[x0 + j] = m_renderF[k + 3];
          }
          else {
            nr[x0 + j] = vpRGBf(m_render8[k] / 255.f * 2.f - 1.f, m_render8[k + 1] / 255.f * 2.f - 1.f,
                                m_render8[k + 2] / 255.f * 2.f - 1.f);
            dr[x0 + j] = m_render8[k + 3] / 255.f * farV;
          }
        }
      }
      // updateRender(): the silhouette is rendered if a tracker needs silhouette candidates
      if (shouldRenderSilhouette()) {
        const double thr = m_depthSilhouetteSettings.thresholdIsRelative()
          ? (r.zFar - r.zNear) * m_depthSilhouetteSettings.getThreshold() : m_depthSilhouetteSettings.getThreshold();
        depthCanny(r, x0, y0, bw, bh, static_cast<float>(thr), !isFloat);
      }
      m_haveRender = true;
      m_msRenderCpu = nowMs() - t0;
    });
  }

  // The rest of vpRBTracker::track(vpRBFeatureTrackerInput &) (vpRBTracker.cpp).
  bool finishFrame()
  {
    m_stop = 0;
    return m_err.guard([&] {
      if (!m_haveRender)
        throw vpException(vpException::notInitialized, "setRender() was not called for this frame");
      vpRBFeatureTrackerInput &input = m_input;
      m_haveRender = false;
      double t = nowMs();
      if (m_firstIteration) {
        m_firstIteration = false;
        m_previousFrame.I = input.I;
        m_previousFrame.IRGB = input.IRGB;
      }
      // object segmentation mask
      if (m_mask)
        m_mask->updateMask(input, m_previousFrame, input.mask);
      m_msMask = nowMs() - t;

      // silhouette contours
      t = nowMs();
      if (requiresSilhouette()) {
        const vpHomogeneousMatrix cTcp = m_cMo * m_cMoPrev.inverse();
        input.silhouettePoints = extractSilhouettePoints(input.renders.normals, input.renders.depth,
          input.renders.silhouetteCanny, input.renders.isSilhouette, input.cam, cTcp);
        if (input.silhouettePoints.size() == 0) {
          m_stop = 4; // OBJECT_NOT_IN_IMAGE
          m_msSilhouette = nowMs() - t;
          m_msFeatures = m_msVvs = 0;
          return;
        }
      }
      m_msSilhouette = nowMs() - t;

      t = nowMs();
      for (auto &tr : m_trackers)
        tr->onTrackingIterStart(input, m_cMo);
      m_cMoPrev = m_cMo;
      for (auto &tr : m_trackers)
        tr->extractFeatures(input, m_previousFrame, m_cMo);
      for (auto &tr : m_trackers)
        tr->trackFeatures(input, m_previousFrame, m_cMo);
      for (auto &tr : m_trackers)
        tr->initVVS(input, m_previousFrame, m_cMo);
      m_msFeatures = nowMs() - t;

      t = nowMs();
      vpHomogeneousMatrix cMoPrevIter = m_cMo;
      double mu = m_muInit;
      unsigned int iter = 0;
      m_iters = 0;
      for (iter = 0; iter < m_vvsIterations; ++iter) {
        for (auto &tr : m_trackers)
          tr->computeVVSIter(input, m_cMo, iter);

        vpMatrix LTL(6, 6, 0.0);
        vpColVector LTR(6, 0.0);
        double error = 0.0;
        unsigned int numFeatures = 0;
        bool inObjectFrame = false;
        for (auto &tr : m_trackers)
          inObjectFrame = inObjectFrame || tr->hasIgnoredDofs();
        for (auto &tr : m_trackers)
          tr->setComputeJacobianObjectSpace(inObjectFrame);
        for (auto &tr : m_trackers) {
          if (tr->getNumFeatures() > 0) {
            numFeatures += tr->getNumFeatures();
            const double weight = tr->getVVSTrackerWeight(static_cast<double>(iter) / static_cast<double>(m_vvsIterations));
            const bool valid = vpArray2D<double>::isFinite(tr->getLTL()) && vpArray2D<double>::isFinite(tr->getLTR()) &&
              vpMath::isFinite(weight);
            if (valid) {
              LTL += weight * tr->getLTL();
              LTR += weight * tr->getLTR();
              error += weight * (tr->getWeightedError()).sumSquare();
            }
          }
        }
        if (numFeatures >= 6) {
          vpMatrix H(6, 6);
          H.eye(6);
          if (m_scaleInvariantOptim)
            for (unsigned int i = 0; i < 6; ++i)
              H[i][i] = LTL[i][i];
          vpColVector v;
          try {
            v = -m_lambda * ((LTL + mu * H).pseudoInverse(LTL.getRows() * std::numeric_limits<double>::epsilon()) * LTR);
            if (inObjectFrame) {
              vpVelocityTwistMatrix cVo(m_cMo);
              v = cVo * v;
            }
            m_cMo = vpExponentialMap::direct(v).inverse() * m_cMo;
          }
          catch (vpException &) {
            m_stop = 5; // EXCEPTION
            break;
          }
          m_lastError = error;
          ++m_iters;
          mu *= m_muIterFactor;
          cMoPrevIter = m_cMo;
        }
        else {
          m_stop = 3; // NOT_ENOUGH_FEATURES
          break;
        }
      }
      if (iter == m_vvsIterations)
        m_stop = 1; // MAX_ITERS
      for (auto &tr : m_trackers)
        tr->onTrackingIterEnd(m_cMo);
      m_msVvs = nowMs() - t;

      // keep the features for display before the frame data is moved
      m_counts.clear();
      for (auto &tr : m_trackers)
        m_counts.push_back(tr->getNumFeatures());
      recordDisplay(input);

      if (m_currentFrame.I.getSize() == 0) {
        m_currentFrame = input;
        m_previousFrame = input;
      }
      else {
        m_previousFrame = std::move(m_currentFrame);
        m_currentFrame = std::move(input);
      }
    });
  }

  std::string getStoppingReason() const { return stopName(m_stop); }
  unsigned getIterations() const { return m_iters; }

  // ms of the C++ parts of the last frame
  val getTimings() const
  {
    val o = val::object();
    o.set("renderCpu", m_msRenderCpu);
    o.set("mask", m_msMask);
    o.set("silhouette", m_msSilhouette);
    o.set("features", m_msFeatures);
    o.set("vvs", m_msVvs);
    return o;
  }

  // [{ type, n }] per feature tracker (number of features in the last optimisation)
  val getFeatureCounts() const
  {
    val a = val::array();
    for (size_t i = 0; i < m_kinds.size(); ++i) {
      val o = val::object();
      o.set("type", m_kinds[i]);
      o.set("n", i < m_counts.size() ? m_counts[i] : 0u);
      a.call<void>("push", o);
    }
    return a;
  }

  // What each tracker's display() draws (ViSP colours): Float32Array [u, v, r, g, b, trackerIndex, ...]
  val getFeaturesForDisplay() const
  {
    return val::global("Float32Array").new_(emscripten::typed_memory_view(m_display.size(), m_display.data()));
  }

  // Silhouette points of the last frame: Float32Array [u, v, orientation (rad), isSilhouette, ...]
  val getSilhouettePoints() const
  {
    std::vector<float> d;
    for (const vpRBSilhouettePoint &p : m_currentFrame.silhouettePoints)
      d.insert(d.end(), { static_cast<float>(p.j), static_cast<float>(p.i), static_cast<float>(p.orientation),
                          p.isSilhouette ? 1.f : 0.f });
    return val::global("Float32Array").new_(emscripten::typed_memory_view(d.size(), d.data()));
  }

  // Object probability of the colour-histogram mask (vpColorHistogramMask), last frame: Uint8Array w*h (0..255)
  val getMask() const { return floatImageTo8(m_currentFrame.mask, 255.f); }
  // Render-derived images of the last frame (w*h): isSilhouette (0 / 255)
  val getSilhouetteMap() const
  {
    const vpImage<unsigned char> &s = m_currentFrame.renders.isSilhouette;
    return val::global("Uint8Array").new_(emscripten::typed_memory_view(s.getSize(), s.bitmap));
  }
  bool hasMask() const { return m_mask != nullptr; }

private:
  bool requiresSilhouette() const
  {
    for (const auto &t : m_trackers)
      if (t->requiresSilhouetteCandidates())
        return true;
    return false;
  }
  bool shouldRenderSilhouette() const { return requiresSilhouette(); } // vpRBTracker::shouldRenderSilhouette()

  // vpObjectCentricRenderer::computeClipping()
  void computeClipping(const vpHomogeneousMatrix &cMo, float &nearV, float &farV) const
  {
    float minZ = std::numeric_limits<float>::max(), maxZ = 0.f;
    for (const vpColVector &P : m_bb3D) {
      vpColVector c = cMo * P;
      c /= c[3];
      const float Z = static_cast<float>(c[2]);
      maxZ = std::max(maxZ, Z);
      minZ = std::min(minZ, Z);
    }
    nearV = minZ;
    farV = maxZ;
  }

  // vpObjectCentricRenderer::computeBoundingBox()
  vpRect computeBoundingBox(const vpHomogeneousMatrix &cMo) const
  {
    double minu = m_w, maxu = 0.0, minv = m_h, maxv = 0.0;
    for (const vpColVector &P : m_bb3D) {
      vpColVector c = cMo * P;
      c /= c[3];
      vpImagePoint ip;
      vpMeterPixelConversion::convertPoint(m_cam, c[0] / c[2], c[1] / c[2], ip);
      const double u = vpMath::clamp(ip.get_j(), 0.0, m_w - 1.0), v = vpMath::clamp(ip.get_i(), 0.0, m_h - 1.0);
      minu = std::min(minu, u);
      maxu = std::max(maxu, u);
      minv = std::min(minv, v);
      maxv = std::max(maxv, v);
    }
    return vpRect(vpImagePoint(minv, minu), vpImagePoint(maxv, maxu));
  }

  // C++ port of vpPanda3DDepthCannyFilter::FRAGMENT_SHADER (vpPanda3DDepthFilters.cpp) and of its getRender(): run on
  // the render rectangle, texture lookups clamped to it as a texture's edges are. Panda3D's texture rows go
  // bottom-up, so the shader's -dp.y neighbour is image row i + 1. The orientation goes through the 8-bit
  // texture as in Panda3D. fast = depth encoded as Z / zFar (the edge threshold is then divided by zFar too).
  void depthCanny(vpRBRenderData &r, unsigned x0, unsigned y0, unsigned bw, unsigned bh, float edgeThreshold, bool fast)
  {
    r.silhouetteCanny.resize(m_h, m_w, 0.f);
    r.isSilhouette.resize(m_h, m_w, 0);
    const float farV = static_cast<float>(r.zFar);
    const float thr = fast ? edgeThreshold / farV : edgeThreshold;
    const float scale = fast ? 1.f / farV : 1.f;
    const int i0 = static_cast<int>(y0), i1 = static_cast<int>(y0 + bh) - 1;
    const int j0 = static_cast<int>(x0), j1 = static_cast<int>(x0 + bw) - 1;
    auto tex = [&](int i, int j) {
      i = std::min(std::max(i, i0), i1);
      j = std::min(std::max(j, j0), j1);
      float pix = r.depth[i][j] * scale;
      if (fast) // the fast render stores Z / zFar in 8 bits
        pix = std::round(pix * 255.f) / 255.f;
      return pix;
    };
    static const float kernel[9] = { 0, 1, 0, 1, -4, 1, 0, 1, 0 };
    static const float kernel_h[9] = { -1, 0, 1, -2, 0, 2, -1, 0, 1 };
    static const float kernel_v[9] = { -1, -2, -1, 0, 0, 0, 1, 2, 1 };
    for (int i = i0; i <= i1; ++i) {
      for (int j = j0; j <= j1; ++j) {
        unsigned char q = 0, valid = 0;
        if (tex(i, j) != 0.f) {
          float vals[9], sum = 0.f;
          for (int k = 0; k < 9; ++k) {
            const int dy = k / 3 - 1, dx = k % 3 - 1; // texture offset (dx, dy): image (j + dx, i - dy)
            float pix = tex(i - dy, j + dx);
            pix = (pix < 1e-5f ? 1000.f : pix);
            vals[k] = pix;
            sum += pix * kernel[k];
          }
          if (std::fabs(sum) > thr) {
            float sum_h = 0.f, sum_v = 0.f;
            for (int k = 0; k < 9; ++k) {
              sum_h += vals[k] * kernel_h[k];
              sum_v += vals[k] * kernel_v[k];
            }
            if (sum_h != 0.f) {
              const float orientation = (std::atan2(sum_v, -sum_h) + static_cast<float>(M_PI)) / static_cast<float>(M_PI * 2);
              q = static_cast<unsigned char>(std::lround(orientation * 255.f));
              valid = 1;
            }
          }
        }
        r.silhouetteCanny[i][j] = static_cast<float>(q) / std::numeric_limits<uint8_t>::max() * M_PI * 2 - M_PI;
        r.isSilhouette[i][j] = static_cast<unsigned char>(valid * 255);
      }
    }
  }

  // vpRBTracker::extractSilhouettePoints()
  std::vector<vpRBSilhouettePoint> extractSilhouettePoints(const vpImage<vpRGBf> &Inorm, const vpImage<float> &Idepth,
    const vpImage<float> &silhouetteCanny, const vpImage<unsigned char> &Ivalid, const vpCameraParameters &cam,
    const vpHomogeneousMatrix &cTcp)
  {
    std::vector<std::pair<unsigned int, unsigned int>> candidates =
      m_depthSilhouetteSettings.getSilhouetteCandidates(Ivalid, Idepth, cam, cTcp, m_previousFrame.silhouettePoints, 42);
    std::vector<vpRBSilhouettePoint> points;
    vpColVector norm(3);
    for (unsigned int i = 0; i < candidates.size(); ++i) {
      unsigned int n = candidates[i].first, m = candidates[i].second;
      double theta = silhouetteCanny[n][m];
      if (std::isnan(theta))
        continue;
      norm[0] = Inorm[n][m].R;
      norm[1] = Inorm[n][m].G;
      norm[2] = Inorm[n][m].B;
      const double l = std::sqrt(norm[0] * norm[0] + norm[1] * norm[1] + norm[2] * norm[2]);
      if (l > 1e-1) {
        norm.normalize();
        const double Z = Idepth[n][m];
        vpRBSilhouettePoint p(n, m, norm, theta, Z);
        p.detectSilhouette(Idepth);
        points.push_back(p);
      }
    }
    return points;
  }

  // Runs each tracker's display() (vpRBTracker::display()) on images attached to the recorder.
  void recordDisplay(const vpRBFeatureTrackerInput &in)
  {
    vpDisplayRecorder rec;
    vpImage<unsigned char> I(1, 1), D(1, 1);
    vpImage<vpRGBa> C(1, 1);
    I.display = &rec;
    C.display = &rec;
    for (size_t i = 0; i < m_trackers.size(); ++i) {
      if (!m_trackers[i]->featuresShouldBeDisplayed())
        continue;
      rec.tag = static_cast<float>(i);
      m_trackers[i]->display(in.cam, I, C, D);
    }
    I.display = nullptr;
    C.display = nullptr;
    m_display.swap(rec.pts);
  }

  val floatImageTo8(const vpImage<float> &m, float s) const
  {
    std::vector<unsigned char> d(m.getSize());
    for (unsigned int k = 0; k < m.getSize(); ++k)
      d[k] = static_cast<unsigned char>(std::min(255.f, std::max(0.f, m.bitmap[k] * s + 0.5f)));
    return val::global("Uint8Array").new_(emscripten::typed_memory_view(d.size(), d.data()));
  }

  Err m_err;
  vpCameraParameters m_cam;
  unsigned m_w = 640, m_h = 480;
  std::vector<vpColVector> m_bb3D;
  vpTranslationVector m_tMin, m_tMax;

  // vpRBTracker members and defaults
  bool m_firstIteration = true;
  std::vector<std::shared_ptr<vpRBFeatureTracker>> m_trackers;
  std::vector<std::string> m_kinds;
  std::shared_ptr<vpObjectMask> m_mask;
  vpSilhouettePointsExtractionSettings m_depthSilhouetteSettings;
  double m_lambda = 1.0;
  unsigned int m_vvsIterations = 10;
  double m_muInit = 0.0, m_muIterFactor = 0.5;
  bool m_scaleInvariantOptim = false;
  vpHomogeneousMatrix m_cMo, m_cMoPrev;
  vpRBFeatureTrackerInput m_currentFrame, m_previousFrame;

  // per-frame state
  vpRBFeatureTrackerInput m_input;
  bool m_haveRender = false;
  std::vector<float> m_renderF;
  std::vector<unsigned char> m_render8;
  int m_stop = 0;
  unsigned m_iters = 0;
  double m_lastError = 0.0;
  double m_msRenderCpu = 0, m_msMask = 0, m_msSilhouette = 0, m_msFeatures = 0, m_msVvs = 0;
  std::vector<unsigned> m_counts;
  std::vector<float> m_display;
};

EMSCRIPTEN_BINDINGS(visp_rbt)
{
  emscripten::class_<RbtTracker>("RbtTracker")
    .constructor<>()
    .function("getLastError", &RbtTracker::getLastError)
    .function("setCamera", &RbtTracker::setCamera)
    .function("setModelExtents", &RbtTracker::setModelExtents)
    .function("configure", &RbtTracker::configure)
    .function("setPose", &RbtTracker::setPose)
    .function("getPose", &RbtTracker::getPose)
    .function("reset", &RbtTracker::reset)
    .function("beginFrame", &RbtTracker::beginFrame)
    .function("setRender", &RbtTracker::setRender)
    .function("finishFrame", &RbtTracker::finishFrame)
    .function("getStoppingReason", &RbtTracker::getStoppingReason)
    .function("getIterations", &RbtTracker::getIterations)
    .function("getTimings", &RbtTracker::getTimings)
    .function("getFeatureCounts", &RbtTracker::getFeatureCounts)
    .function("getFeaturesForDisplay", &RbtTracker::getFeaturesForDisplay)
    .function("getSilhouettePoints", &RbtTracker::getSilhouettePoints)
    .function("getMask", &RbtTracker::getMask)
    .function("getSilhouetteMap", &RbtTracker::getSilhouetteMap)
    .function("hasMask", &RbtTracker::hasMask);
}

#endif // VISPJS_BUILD_RBT
