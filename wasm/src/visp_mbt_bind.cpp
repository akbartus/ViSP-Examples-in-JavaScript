// Embind bindings for ViSP's model-based tracker. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Exposes vpMbGenericTracker (edge / KLT / depth-normal / depth-dense) to JavaScript as `MbtTracker`.
// No C++ exception crosses into JS: every method catches and records the message, readable with
// getLastError(). Methods that can fail return a boolean.
//
// Layout: without depth the tracker has one camera ("Camera") using edge and/or KLT features.
// With a depth feature it has two cameras, as in ViSP's mbtGenericTrackingDepth example:
// "Camera1" = colour camera (edge/KLT), "Camera2" = depth camera (depth features), linked by
// depth_M_color (setDepthMcolor). Poses in and out are always colour-camera cMo.

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <visp3/core/vpCameraParameters.h>
#include <visp3/core/vpException.h>
#include <visp3/core/vpHomogeneousMatrix.h>
#include <visp3/core/vpImage.h>
#include <visp3/core/vpImageConvert.h>
#include <visp3/core/vpMath.h>
#include <visp3/core/vpMatrix.h>
#include <visp3/mbt/vpMbGenericTracker.h>

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using emscripten::val;

#ifdef ENABLE_VISP_NAMESPACE
using namespace VISP_NAMESPACE_NAME;
#endif

// Emscripten's libc declares wordexp()/wordfree() but does not implement them. ViSP's
// vpIoTools::path() only calls wordexp("'<path>'") to unquote a single-quoted path, so provide that.
#include <wordexp.h>
#include <cstdlib>
#include <cstring>
extern "C" int wordexp(const char *__restrict s, wordexp_t *__restrict p, int)
{
  std::string in(s ? s : ""), out;
  bool q = false;
  for (size_t i = 0; i < in.size(); ++i) {
    char ch = in[i];
    if (ch == '\'')
      q = !q;
    else if (ch == '\\' && !q && i + 1 < in.size())
      out += in[++i];
    else
      out += ch;
  }
  p->we_wordc = 1;
  p->we_offs = 0;
  p->we_wordv = static_cast<char **>(std::calloc(2, sizeof(char *)));
  p->we_wordv[0] = strdup(out.c_str());
  return 0;
}
extern "C" void wordfree(wordexp_t *p)
{
  if (!p || !p->we_wordv)
    return;
  for (size_t i = 0; i < p->we_wordc; ++i)
    std::free(p->we_wordv[i]);
  std::free(p->we_wordv);
  p->we_wordv = nullptr;
  p->we_wordc = 0;
}

namespace
{
// Copy a JS typed array (any element type) into a contiguous C++ buffer of n elements of T.
// Exactly one memcpy-equivalent (TypedArray.prototype.set) — no per-element conversion in JS.
template <typename T> bool copyTyped(const val &arr, T *dst, size_t n)
{
  if (arr.isUndefined() || arr.isNull())
    return false;
  size_t len = arr["length"].as<size_t>();
  if (len < n)
    return false;
  val view(emscripten::typed_memory_view(n, dst));
  if (len == n)
    view.call<void>("set", arr);
  else
    view.call<void>("set", arr.call<val>("subarray", 0, static_cast<double>(n)));
  return true;
}

val toF64(const std::vector<double> &v)
{
  return val::global("Float64Array").new_(emscripten::typed_memory_view(v.size(), v.data()));
}

bool matFromJS(const val &arr, vpHomogeneousMatrix &M)
{
  double d[16];
  if (!copyTyped(val::global("Float64Array").call<val>("from", arr), d, 16))
    return false;
  for (unsigned r = 0; r < 4; ++r)
    for (unsigned c = 0; c < 4; ++c)
      M[r][c] = d[r * 4 + c];
  return true;
}

std::vector<double> matToVec(const vpHomogeneousMatrix &M)
{
  std::vector<double> v(16);
  for (unsigned r = 0; r < 4; ++r)
    for (unsigned c = 0; c < 4; ++c)
      v[r * 4 + c] = M[r][c];
  return v;
}
} // namespace

class MbtTracker
{
public:
  MbtTracker() { rebuild(); }

  const std::string &getLastError() const { return m_err; }

  // ---- configuration -----------------------------------------------------------------------

  // Re-creates the tracker. Previously given config files, cameras, depth_M_color and model are
  // re-applied; individual parameter setters must be called again afterwards.
  bool setTrackerType(bool edge, bool klt, bool depthNormal, bool depthDense)
  {
    int c = (edge ? vpMbGenericTracker::EDGE_TRACKER : 0) | (klt ? vpMbGenericTracker::KLT_TRACKER : 0);
    int d = (depthNormal ? vpMbGenericTracker::DEPTH_NORMAL_TRACKER : 0) |
      (depthDense ? vpMbGenericTracker::DEPTH_DENSE_TRACKER : 0);
    if (c == 0) {
      m_err = "edge and/or klt must be enabled (depth-only tracking is not supported by this binding)";
      return false;
    }
    m_colorType = c;
    m_depthType = d;
    return rebuild();
  }

  bool hasDepth() const { return m_depthType != 0; }

  void setCamera(double px, double py, double u0, double v0)
  {
    m_cam.initPersProjWithoutDistortion(px, py, u0, v0);
    m_camSet = true;
    guard([&] { applyCameras(); });
  }

  // Depth camera intrinsics; width/height of the depth image (0 = same as colour image).
  void setDepthCamera(double px, double py, double u0, double v0, unsigned w, unsigned h)
  {
    m_depthCam.initPersProjWithoutDistortion(px, py, u0, v0);
    m_depthCamSet = true;
    m_depthW = w;
    m_depthH = h;
    guard([&] { applyCameras(); });
  }

  // 16 doubles, row-major: X_depth = depth_M_color * X_color.
  bool setDepthMcolor(val m)
  {
    if (!matFromJS(m, m_depthMcolor)) {
      m_err = "setDepthMcolor: need 16 numbers";
      return false;
    }
    return guard([&] { applyTransform(); });
  }

  // Paths in the Emscripten FS (write them first with Module.FS.writeFile).
  bool loadConfigXml(const std::string &colorXml, const std::string &depthXml)
  {
    m_colorXml = colorXml;
    m_depthXml = depthXml;
    return guard([&] { applyConfig(); applyCameras(); });
  }

  bool loadModel(const std::string &path)
  {
    m_model = path;
    return guard([&] { applyModel(); });
  }

  // ---- parameters (optional; XML usually sets them) ----------------------------------------

  bool setMovingEdgeParams(unsigned maskSize, unsigned maskNumber, unsigned range, double threshold, double mu1,
                           double mu2, double sampleStep)
  {
    return guard([&] {
      vpMe me = m_t->getMovingEdge();
      me.setMaskSize(maskSize);
      me.setMaskNumber(maskNumber);
      me.setRange(range);
      me.setThreshold(threshold);
      me.setMu1(mu1);
      me.setMu2(mu2);
      me.setSampleStep(sampleStep);
      if (hasDepth()) {
        std::map<std::string, vpMe> m;
        m["Camera1"] = me;
        m_t->setMovingEdge(m);
      }
      else
        m_t->setMovingEdge(me);
    });
  }

  bool setKltParams(unsigned maxFeatures, unsigned winSize, double quality, double minDistance,
                    unsigned pyramidLevels, unsigned maskBorder)
  {
    return guard([&] {
      vpKltOpencv k = m_t->getKltOpencv();
      k.setMaxFeatures(static_cast<int>(maxFeatures));
      k.setWindowSize(static_cast<int>(winSize));
      k.setQuality(quality);
      k.setMinDistance(minDistance);
      k.setPyramidLevels(static_cast<int>(pyramidLevels));
      if (hasDepth()) {
        std::map<std::string, vpKltOpencv> m;
        m["Camera1"] = k;
        m_t->setKltOpencv(m);
      }
      else
        m_t->setKltOpencv(k);
      m_t->setKltMaskBorder(maskBorder);
    });
  }

  bool setDepthSamplingStep(unsigned stepX, unsigned stepY)
  {
    return guard([&] {
      if (m_depthType & vpMbGenericTracker::DEPTH_NORMAL_TRACKER)
        m_t->setDepthNormalSamplingStep(stepX, stepY);
      if (m_depthType & vpMbGenericTracker::DEPTH_DENSE_TRACKER)
        m_t->setDepthDenseSamplingStep(stepX, stepY);
    });
  }

  bool setClipping(double nearDist, double farDist)
  {
    return guard([&] {
      m_t->setNearClippingDistance(nearDist);
      m_t->setFarClippingDistance(farDist);
    });
  }

  bool setAngles(double appearDeg, double disappearDeg)
  {
    return guard([&] {
      m_t->setAngleAppear(vpMath::rad(appearDeg));
      m_t->setAngleDisappear(vpMath::rad(disappearDeg));
    });
  }

  bool setScanLineVisibilityTest(bool on)
  {
    return guard([&] { m_t->setScanLineVisibilityTest(on); });
  }

  bool setGoodMovingEdgesRatioThreshold(double r)
  {
    return guard([&] { m_t->setGoodMovingEdgesRatioThreshold(r); });
  }

  bool setDisplayFeatures(bool on)
  {
    return guard([&] { m_t->setDisplayFeatures(on); });
  }

  // ---- tracking ---------------------------------------------------------------------------

  // gray: Uint8Array of w*h (or RGBA of 4*w*h, converted). cMo: 16 doubles row-major (colour camera).
  bool initFromPose(val gray, unsigned w, unsigned h, val cMo)
  {
    if (!loadImage(gray, w, h))
      return false;
    vpHomogeneousMatrix M;
    if (!matFromJS(cMo, M)) {
      m_err = "initFromPose: cMo needs 16 numbers";
      return false;
    }
    return guard([&] {
      if (hasDepth()) {
        unsigned dw = m_depthW ? m_depthW : w, dh = m_depthH ? m_depthH : h;
        if (m_Idummy.getWidth() != dw || m_Idummy.getHeight() != dh)
          m_Idummy.resize(dh, dw, 0);
        std::map<std::string, const vpImage<unsigned char> *> imgs;
        imgs["Camera1"] = &m_I;
        imgs["Camera2"] = &m_Idummy;
        std::map<std::string, vpHomogeneousMatrix> poses;
        poses["Camera1"] = M;
        m_t->initFromPose(imgs, poses);
      }
      else
        m_t->initFromPose(m_I, M);
      m_inited = true;
    });
  }

  bool track(val gray, unsigned w, unsigned h)
  {
    if (!checkInit() || !loadImage(gray, w, h))
      return false;
    if (hasDepth()) {
      m_err = "track: tracker has depth features, use trackRGBD";
      return false;
    }
    return guard([&] { m_t->track(m_I); });
  }

  // depth: Uint16Array (raw units, metres = raw * scale) or Float32Array (metres = value * scale),
  // dw*dh values, row-major; 0 = no data. The point cloud is built with the depth pinhole intrinsics
  // (lens distortion is ignored).
  bool trackRGBD(val gray, unsigned w, unsigned h, val depth, unsigned dw, unsigned dh, double scale)
  {
    if (!checkInit() || !loadImage(gray, w, h))
      return false;
    if (!hasDepth()) {
      m_err = "trackRGBD: tracker has no depth features";
      return false;
    }
    if (!buildPointCloud(depth, dw, dh, scale))
      return false;
    return guard([&] {
      std::map<std::string, const vpImage<unsigned char> *> imgs;
      imgs["Camera1"] = &m_I;
      std::map<std::string, const vpMatrix *> pcs;
      pcs["Camera2"] = &m_pc;
      std::map<std::string, unsigned int> ws, hs;
      ws["Camera2"] = dw;
      hs["Camera2"] = dh;
      m_t->track(imgs, pcs, ws, hs);
    });
  }

  // ---- results ----------------------------------------------------------------------------

  val getPose() const
  {
    vpHomogeneousMatrix M;
    try {
      M = m_t->getPose();
    }
    catch (...) {
    }
    return toF64(matToVec(M));
  }

  double getProjectionError() const { return m_t->getProjectionError(); }

  val getNbFeatures() const
  {
    val o = val::object();
    o.set("edge", m_t->getNbFeaturesEdge());
    o.set("klt", m_t->getNbFeaturesKlt());
    o.set("depthNormal", m_t->getNbFeaturesDepthNormal());
    o.set("depthDense", m_t->getNbFeaturesDepthDense());
    return o;
  }

  // Visible model in the colour image at the current pose:
  //   lines: Float64Array [x1, y1, x2, y2, ...] (pixels)
  //   ellipses: Float64Array [xc, yc, n20, n11, n02, ...] (centre in pixels, normalised 2nd-order
  //   centred moments as returned by ViSP)
  val getModelForDisplay(unsigned w, unsigned h, bool fullModel)
  {
    std::vector<double> lines, ell;
    try {
      vpCameraParameters cam;
      m_t->getCameraParameters(cam);
      std::vector<std::vector<double> > prims = m_t->getModelForDisplay(w, h, m_t->getPose(), cam, fullModel);
      for (const auto &p : prims) {
        if (p.size() >= 5 && p[0] == 0) {
          lines.push_back(p[2]);
          lines.push_back(p[1]);
          lines.push_back(p[4]);
          lines.push_back(p[3]);
        }
        else if (p.size() >= 6 && p[0] == 1) {
          ell.push_back(p[2]);
          ell.push_back(p[1]);
          ell.push_back(p[3]);
          ell.push_back(p[4]);
          ell.push_back(p[5]);
        }
      }
    }
    catch (const std::exception &e) {
      m_err = e.what();
    }
    val o = val::object();
    o.set("lines", toF64(lines));
    o.set("ellipses", toF64(ell));
    return o;
  }

  // Features of the colour camera after the last track():
  //   edges: Float64Array [x, y, state, ...] state 0 = kept (vpMeSite::NO_SUPPRESSION),
  //          1 contrast, 2 threshold, 3 M-estimator outlier, 4 too near
  //   klt:   Float64Array [x, y, id, ...]
  // Requires setDisplayFeatures(true) (on by default).
  val getFeaturesForDisplay()
  {
    std::vector<double> edges, klt;
    try {
      std::vector<std::vector<double> > f = m_t->getFeaturesForDisplay();
      for (const auto &p : f) {
        if (p.size() >= 4 && p[0] == 0) {
          edges.push_back(p[2]);
          edges.push_back(p[1]);
          edges.push_back(p[3]);
        }
        else if (p.size() >= 6 && p[0] == 1) {
          klt.push_back(p[2]);
          klt.push_back(p[1]);
          klt.push_back(p[5]);
        }
      }
    }
    catch (const std::exception &e) {
      m_err = e.what();
    }
    val o = val::object();
    o.set("edges", toF64(edges));
    o.set("klt", toF64(klt));
    return o;
  }

private:
  template <typename F> bool guard(F f)
  {
    try {
      f();
      m_err.clear();
      return true;
    }
    catch (const vpException &e) {
      m_err = e.getStringMessage();
      if (m_err.empty())
        m_err = e.what();
    }
    catch (const std::exception &e) {
      m_err = e.what();
    }
    catch (...) {
      m_err = "unknown C++ exception";
    }
    return false;
  }

  bool rebuild()
  {
    return guard([&] {
      m_inited = false;
      if (hasDepth()) {
        std::vector<int> types;
        types.push_back(m_colorType);
        types.push_back(m_depthType);
        m_t.reset(new vpMbGenericTracker(types));
      }
      else
        m_t.reset(new vpMbGenericTracker(1, m_colorType));
      m_t->setProjectionErrorComputation(true);
      m_t->setDisplayFeatures(true);
      if (!m_colorXml.empty())
        applyConfig();
      applyCameras();
      applyTransform();
      if (!m_model.empty())
        applyModel();
    });
  }

  void applyConfig()
  {
    if (hasDepth()) {
      if (m_depthXml.empty())
        m_t->loadConfigFile(m_colorXml, m_colorXml, false);
      else
        m_t->loadConfigFile(m_colorXml, m_depthXml, false);
    }
    else
      m_t->loadConfigFile(m_colorXml, false);
  }

  void applyCameras()
  {
    if (!m_camSet && !m_depthCamSet)
      return;
    if (hasDepth()) {
      vpCameraParameters c1, c2;
      m_t->getCameraParameters(c1, c2);
      if (m_camSet)
        c1 = m_cam;
      if (m_depthCamSet)
        c2 = m_depthCam;
      m_t->setCameraParameters(c1, c2);
    }
    else if (m_camSet)
      m_t->setCameraParameters(m_cam);
  }

  void applyTransform()
  {
    if (!hasDepth())
      return;
    std::map<std::string, vpHomogeneousMatrix> m;
    m["Camera1"] = vpHomogeneousMatrix();
    m["Camera2"] = m_depthMcolor;
    m_t->setCameraTransformationMatrix(m);
  }

  void applyModel()
  {
    // ViSP's .cao parser prints "> N points / lines / cylinders ..." to std::cout even with
    // verbose = false. Silence std::cout while loading (failures still throw -> getLastError()).
    struct MuteCout
    {
      std::streambuf *old = std::cout.rdbuf(nullptr);
      ~MuteCout()
      {
        std::cout.clear();
        std::cout.rdbuf(old);
      }
    } mute;
    if (hasDepth())
      m_t->loadModel(m_model, m_model, false);
    else
      m_t->loadModel(m_model, false);
    m_inited = false;
  }

  bool checkInit()
  {
    if (!m_inited) {
      m_err = "not initialised: call initFromPose first";
      return false;
    }
    return true;
  }

  bool loadImage(const val &arr, unsigned w, unsigned h)
  {
    if (w == 0 || h == 0 || arr.isUndefined() || arr.isNull()) {
      m_err = "bad image";
      return false;
    }
    size_t n = static_cast<size_t>(w) * h;
    size_t len = arr["length"].as<size_t>();
    if (m_I.getWidth() != w || m_I.getHeight() != h)
      m_I.resize(h, w);
    if (len >= 4 * n) { // RGBA (e.g. ImageData.data)
      m_rgba.resize(4 * n);
      copyTyped(arr, m_rgba.data(), 4 * n);
      vpImageConvert::RGBaToGrey(m_rgba.data(), m_I.bitmap, n);
      return true;
    }
    if (!copyTyped(arr, m_I.bitmap, n)) {
      m_err = "image array shorter than w*h";
      return false;
    }
    return true;
  }

  bool buildPointCloud(const val &depth, unsigned dw, unsigned dh, double scale)
  {
    size_t n = static_cast<size_t>(dw) * dh;
    if (n == 0 || depth.isUndefined() || depth.isNull()) {
      m_err = "bad depth";
      return false;
    }
    if (!m_depthCamSet) {
      // fall back to the depth camera loaded from the XML
      vpCameraParameters c1, c2;
      m_t->getCameraParameters(c1, c2);
      m_depthCam = c2;
    }
    const double fx = m_depthCam.get_px(), fy = m_depthCam.get_py();
    const double cx = m_depthCam.get_u0(), cy = m_depthCam.get_v0();
    if (m_pc.getRows() != n || m_pc.getCols() != 3)
      m_pc.resize(static_cast<unsigned>(n), 3, false);
    double *pc = m_pc.data;
    int bpe = depth["BYTES_PER_ELEMENT"].as<int>();
    if (bpe == 2) {
      m_d16.resize(n);
      if (!copyTyped(depth, m_d16.data(), n)) {
        m_err = "depth array shorter than dw*dh";
        return false;
      }
      for (unsigned i = 0; i < dh; ++i) {
        const double y = (i - cy) / fy;
        const uint16_t *row = &m_d16[static_cast<size_t>(i) * dw];
        for (unsigned j = 0; j < dw; ++j, pc += 3) {
          const double Z = row[j] * scale;
          pc[0] = (j - cx) / fx * Z;
          pc[1] = y * Z;
          pc[2] = Z;
        }
      }
    }
    else if (bpe == 4) {
      m_d32.resize(n);
      if (!copyTyped(depth, m_d32.data(), n)) {
        m_err = "depth array shorter than dw*dh";
        return false;
      }
      for (unsigned i = 0; i < dh; ++i) {
        const double y = (i - cy) / fy;
        const float *row = &m_d32[static_cast<size_t>(i) * dw];
        for (unsigned j = 0; j < dw; ++j, pc += 3) {
          const double Z = row[j] * scale;
          pc[0] = (j - cx) / fx * Z;
          pc[1] = y * Z;
          pc[2] = Z;
        }
      }
    }
    else {
      m_err = "depth must be a Uint16Array or Float32Array";
      return false;
    }
    return true;
  }

  std::unique_ptr<vpMbGenericTracker> m_t;
  int m_colorType = vpMbGenericTracker::EDGE_TRACKER;
  int m_depthType = 0;
  vpCameraParameters m_cam, m_depthCam;
  bool m_camSet = false, m_depthCamSet = false;
  unsigned m_depthW = 0, m_depthH = 0;
  vpHomogeneousMatrix m_depthMcolor;
  std::string m_colorXml, m_depthXml, m_model, m_err;
  bool m_inited = false;
  vpImage<unsigned char> m_I, m_Idummy;
  std::vector<unsigned char> m_rgba;
  std::vector<uint16_t> m_d16;
  std::vector<float> m_d32;
  vpMatrix m_pc;
};

EMSCRIPTEN_BINDINGS(visp_mbt)
{
  emscripten::class_<MbtTracker>("MbtTracker")
    .constructor<>()
    .function("getLastError", &MbtTracker::getLastError)
    .function("setTrackerType", &MbtTracker::setTrackerType)
    .function("hasDepth", &MbtTracker::hasDepth)
    .function("setCamera", &MbtTracker::setCamera)
    .function("setDepthCamera", &MbtTracker::setDepthCamera)
    .function("setDepthMcolor", &MbtTracker::setDepthMcolor)
    .function("loadConfigXml", &MbtTracker::loadConfigXml)
    .function("loadModel", &MbtTracker::loadModel)
    .function("setMovingEdgeParams", &MbtTracker::setMovingEdgeParams)
    .function("setKltParams", &MbtTracker::setKltParams)
    .function("setDepthSamplingStep", &MbtTracker::setDepthSamplingStep)
    .function("setClipping", &MbtTracker::setClipping)
    .function("setAngles", &MbtTracker::setAngles)
    .function("setScanLineVisibilityTest", &MbtTracker::setScanLineVisibilityTest)
    .function("setGoodMovingEdgesRatioThreshold", &MbtTracker::setGoodMovingEdgesRatioThreshold)
    .function("setDisplayFeatures", &MbtTracker::setDisplayFeatures)
    .function("initFromPose", &MbtTracker::initFromPose)
    .function("track", &MbtTracker::track)
    .function("trackRGBD", &MbtTracker::trackRGBD)
    .function("getPose", &MbtTracker::getPose)
    .function("getProjectionError", &MbtTracker::getProjectionError)
    .function("getNbFeatures", &MbtTracker::getNbFeatures)
    .function("getModelForDisplay", &MbtTracker::getModelForDisplay)
    .function("getFeaturesForDisplay", &MbtTracker::getFeaturesForDisplay);
}
