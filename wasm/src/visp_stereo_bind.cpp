// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Stereo model-based tracking: vpMbGenericTracker with two colour cameras -> `StereoMbtTracker`.
// Same set-up as ViSP's tutorial-mb-generic-tracker-stereo.cpp: one tracker per camera
// ("Camera1" = left = reference camera, "Camera2" = right), the same CAD model for both, and the
// rigid transformation between them (setCameraTransformationMatrix: Camera1 = identity,
// Camera2 = c2Mc1, X_c2 = c2Mc1 * X_c1). Both views are used in one virtual visual servoing
// minimisation of the single pose c1Mo. Poses in and out are left-camera c1Mo.
// No C++ exception crosses into JS (methods that can fail return a boolean, see getLastError()).

#include "visp_js_common.h"

#include <visp3/core/vpCameraParameters.h>
#include <visp3/core/vpMath.h>
#include <visp3/mbt/vpMbGenericTracker.h>

#include <iostream>
#include <map>
#include <memory>

using namespace vispjs;

namespace
{
// [px, py, u0, v0] or {px, py, u0, v0}
bool camFromJS(const val &v, vpCameraParameters &cam)
{
  if (v.isUndefined() || v.isNull())
    return false;
  double px, py, u0, v0;
  if (v["px"].isNumber()) {
    px = v["px"].as<double>();
    py = v["py"].as<double>();
    u0 = v["u0"].as<double>();
    v0 = v["v0"].as<double>();
  }
  else {
    std::vector<double> d;
    if (!readDoubles(v, d) || d.size() < 4)
      return false;
    px = d[0];
    py = d[1];
    u0 = d[2];
    v0 = d[3];
  }
  if (!(px > 0 && py > 0))
    return false;
  cam.initPersProjWithoutDistortion(px, py, u0, v0);
  return true;
}

const char *const CAM[2] = { "Camera1", "Camera2" };
} // namespace

class StereoMbtTracker
{
public:
  StereoMbtTracker() { rebuild(); }
  const std::string &getLastError() const { return m_err.msg; }

  // ---- configuration -----------------------------------------------------------------------

  // Same feature types for both cameras (ViSP's tutorial: --tracker 1 1 = edge, 2 2 = KLT, 3 3 = both).
  // Re-creates the tracker; config files, cameras, c2Mc1 and model given before are re-applied.
  bool setTrackerType(bool edge, bool klt)
  {
    int t = (edge ? vpMbGenericTracker::EDGE_TRACKER : 0) | (klt ? vpMbGenericTracker::KLT_TRACKER : 0);
    if (t == 0)
      return m_err.fail("edge and/or klt must be enabled");
    m_type = t;
    return rebuild();
  }

  bool setCameras(val left, val right)
  {
    vpCameraParameters l, r;
    if (!camFromJS(left, l) || !camFromJS(right, r))
      return m_err.fail("setCameras: need [px, py, u0, v0] or {px, py, u0, v0} for each camera");
    m_cam[0] = l;
    m_cam[1] = r;
    m_camSet = true;
    return m_err.guard([&] { applyCameras(); });
  }

  // 16 numbers, row-major: X_right = c2Mc1 * X_left (ViSP's cRightMcLeft).
  bool setCameraTransformation(val m)
  {
    vpHomogeneousMatrix M;
    if (!matFromJS(m, M))
      return m_err.fail("setCameraTransformation: need 16 numbers");
    m_c2Mc1 = M;
    return m_err.guard([&] { applyTransform(); });
  }

  // Paths in Module.FS; rightXml may be "" (= leftXml).
  bool loadConfigXml(const std::string &leftXml, const std::string &rightXml)
  {
    m_xml[0] = leftXml;
    m_xml[1] = rightXml.empty() ? leftXml : rightXml;
    return m_err.guard([&] {
      applyConfig();
      applyCameras();
    });
  }

  // One CAD model for both cameras (object frame).
  bool loadModel(const std::string &path)
  {
    m_model = path;
    return m_err.guard([&] { applyModel(); });
  }

  bool setMovingEdgeParams(unsigned maskSize, unsigned maskNumber, unsigned range, double threshold, double mu1,
                           double mu2, double sampleStep)
  {
    return m_err.guard([&] {
      vpMe me = m_t->getMovingEdge();
      me.setMaskSize(maskSize);
      me.setMaskNumber(maskNumber);
      me.setRange(range);
      me.setThreshold(threshold);
      me.setMu1(mu1);
      me.setMu2(mu2);
      me.setSampleStep(sampleStep);
      m_t->setMovingEdge(me); // all cameras
    });
  }

  bool setKltParams(unsigned maxFeatures, unsigned winSize, double quality, double minDistance,
                    unsigned pyramidLevels, unsigned maskBorder)
  {
    return m_err.guard([&] {
      vpKltOpencv k = m_t->getKltOpencv();
      k.setMaxFeatures(static_cast<int>(maxFeatures));
      k.setWindowSize(static_cast<int>(winSize));
      k.setQuality(quality);
      k.setMinDistance(minDistance);
      k.setPyramidLevels(static_cast<int>(pyramidLevels));
      m_t->setKltOpencv(k); // all cameras
      m_t->setKltMaskBorder(maskBorder);
    });
  }

  bool setClipping(double nearDist, double farDist)
  {
    return m_err.guard([&] {
      m_t->setNearClippingDistance(nearDist);
      m_t->setFarClippingDistance(farDist);
    });
  }

  bool setAngles(double appearDeg, double disappearDeg)
  {
    return m_err.guard([&] {
      m_t->setAngleAppear(vpMath::rad(appearDeg));
      m_t->setAngleDisappear(vpMath::rad(disappearDeg));
    });
  }

  bool setScanLineVisibilityTest(bool on)
  {
    return m_err.guard([&] { m_t->setScanLineVisibilityTest(on); });
  }

  bool setGoodMovingEdgesRatioThreshold(double r)
  {
    return m_err.guard([&] { m_t->setGoodMovingEdgesRatioThreshold(r); });
  }

  bool setDisplayFeatures(bool on)
  {
    return m_err.guard([&] { m_t->setDisplayFeatures(on); });
  }

  // ---- tracking ---------------------------------------------------------------------------

  // left / right: Uint8Array w*h (grey) or RGBA 4*w*h; both images w x h. c1Mo: left-camera pose
  // (16 numbers, row-major); the right pose follows from c2Mc1 (as ViSP's initFromPose does when only
  // the reference camera pose is given).
  bool initFromPose(val left, val right, unsigned w, unsigned h, val c1Mo)
  {
    if (!loadImages(left, right, w, h))
      return false;
    vpHomogeneousMatrix M;
    if (!matFromJS(c1Mo, M))
      return m_err.fail("initFromPose: c1Mo needs 16 numbers");
    return m_err.guard([&] {
      std::map<std::string, const vpImage<unsigned char> *> imgs;
      imgs[CAM[0]] = &m_img[0].I;
      imgs[CAM[1]] = &m_img[1].I;
      std::map<std::string, vpHomogeneousMatrix> poses;
      poses[CAM[0]] = M;
      m_t->initFromPose(imgs, poses);
      m_inited = true;
    });
  }

  bool track(val left, val right, unsigned w, unsigned h)
  {
    if (!m_inited)
      return m_err.fail("not initialised: call initFromPose first");
    if (!loadImages(left, right, w, h))
      return false;
    return m_err.guard([&] { m_t->track(m_img[0].I, m_img[1].I); });
  }

  // ---- results ----------------------------------------------------------------------------

  val getPose() const // left camera c1Mo
  {
    vpHomogeneousMatrix M;
    try {
      M = m_t->getPose();
    }
    catch (...) {
    }
    return matToJS(M);
  }

  val getPoseRight() const // c2Mo = c2Mc1 * c1Mo
  {
    vpHomogeneousMatrix c1Mo, c2Mo;
    try {
      m_t->getPose(c1Mo, c2Mo);
    }
    catch (...) {
    }
    return matToJS(c2Mo);
  }

  double getProjectionError() const { return m_t->getProjectionError(); }

  // Totals over both cameras; per camera with getFeaturesForDisplay(cam).
  val getNbFeatures() const
  {
    val o = val::object();
    o.set("edge", m_t->getNbFeaturesEdge());
    o.set("klt", m_t->getNbFeaturesKlt());
    return o;
  }

  // cam 0 = left, 1 = right. Same output as MbtTracker.getModelForDisplay, in that camera's image.
  val getModelForDisplay(unsigned cam, unsigned w, unsigned h, bool fullModel)
  {
    std::vector<double> lines, ell;
    m_err.guard([&] {
      if (cam > 1)
        throw vpException(vpException::badValue, "camera index must be 0 (left) or 1 (right)");
      std::map<std::string, std::vector<std::vector<double> > > models;
      std::map<std::string, unsigned int> ws, hs;
      std::map<std::string, vpHomogeneousMatrix> poses;
      std::map<std::string, vpCameraParameters> cams;
      vpHomogeneousMatrix c1Mo, c2Mo;
      m_t->getPose(c1Mo, c2Mo);
      poses[CAM[0]] = c1Mo;
      poses[CAM[1]] = c2Mo;
      vpCameraParameters c1, c2;
      m_t->getCameraParameters(c1, c2);
      cams[CAM[0]] = c1;
      cams[CAM[1]] = c2;
      ws[CAM[0]] = ws[CAM[1]] = w;
      hs[CAM[0]] = hs[CAM[1]] = h;
      m_t->getModelForDisplay(models, ws, hs, poses, cams, fullModel);
      for (const auto &p : models[CAM[cam]]) {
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
    });
    val o = val::object();
    o.set("lines", toF64(lines));
    o.set("ellipses", toF64(ell));
    return o;
  }

  // cam 0 = left, 1 = right: {edges: [x, y, state, ...] (state 0 = kept), klt: [x, y, id, ...]}.
  val getFeaturesForDisplay(unsigned cam)
  {
    std::vector<double> edges, klt;
    m_err.guard([&] {
      if (cam > 1)
        throw vpException(vpException::badValue, "camera index must be 0 (left) or 1 (right)");
      std::map<std::string, std::vector<std::vector<double> > > f;
      m_t->getFeaturesForDisplay(f);
      for (const auto &p : f[CAM[cam]]) {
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
    });
    val o = val::object();
    o.set("edges", toF64(edges));
    o.set("klt", toF64(klt));
    return o;
  }

private:
  bool rebuild()
  {
    return m_err.guard([&] {
      m_inited = false;
      std::vector<int> types(2, m_type);
      m_t.reset(new vpMbGenericTracker(types)); // cameras "Camera1" (reference) and "Camera2"
      m_t->setProjectionErrorComputation(true);
      m_t->setDisplayFeatures(true);
      if (!m_xml[0].empty())
        applyConfig();
      applyCameras();
      applyTransform();
      if (!m_model.empty())
        applyModel();
    });
  }

  void applyConfig() { m_t->loadConfigFile(m_xml[0], m_xml[1], false); }

  void applyCameras()
  {
    if (m_camSet)
      m_t->setCameraParameters(m_cam[0], m_cam[1]);
  }

  void applyTransform()
  {
    std::map<std::string, vpHomogeneousMatrix> m;
    m[CAM[0]] = vpHomogeneousMatrix();
    m[CAM[1]] = m_c2Mc1;
    m_t->setCameraTransformationMatrix(m);
  }

  void applyModel()
  {
    // Silence the "> N points / lines ..." lines of ViSP's .cao parser (as MbtTracker does).
    struct MuteCout
    {
      std::streambuf *old = std::cout.rdbuf(nullptr);
      ~MuteCout()
      {
        std::cout.clear();
        std::cout.rdbuf(old);
      }
    } mute;
    m_t->loadModel(m_model, m_model, false);
    m_inited = false;
  }

  bool loadImages(const val &left, const val &right, unsigned w, unsigned h)
  {
    return m_img[0].load(left, w, h, m_err) && m_img[1].load(right, w, h, m_err);
  }

  std::unique_ptr<vpMbGenericTracker> m_t;
  int m_type = vpMbGenericTracker::EDGE_TRACKER;
  vpCameraParameters m_cam[2];
  bool m_camSet = false;
  vpHomogeneousMatrix m_c2Mc1;
  std::string m_xml[2], m_model;
  bool m_inited = false;
  GrayLoader m_img[2];
  Err m_err;
};

EMSCRIPTEN_BINDINGS(visp_stereo)
{
  emscripten::class_<StereoMbtTracker>("StereoMbtTracker")
    .constructor<>()
    .function("getLastError", &StereoMbtTracker::getLastError)
    .function("setTrackerType", &StereoMbtTracker::setTrackerType)
    .function("setCameras", &StereoMbtTracker::setCameras)
    .function("setCameraTransformation", &StereoMbtTracker::setCameraTransformation)
    .function("loadConfigXml", &StereoMbtTracker::loadConfigXml)
    .function("loadModel", &StereoMbtTracker::loadModel)
    .function("setMovingEdgeParams", &StereoMbtTracker::setMovingEdgeParams)
    .function("setKltParams", &StereoMbtTracker::setKltParams)
    .function("setClipping", &StereoMbtTracker::setClipping)
    .function("setAngles", &StereoMbtTracker::setAngles)
    .function("setScanLineVisibilityTest", &StereoMbtTracker::setScanLineVisibilityTest)
    .function("setGoodMovingEdgesRatioThreshold", &StereoMbtTracker::setGoodMovingEdgesRatioThreshold)
    .function("setDisplayFeatures", &StereoMbtTracker::setDisplayFeatures)
    .function("initFromPose", &StereoMbtTracker::initFromPose)
    .function("track", &StereoMbtTracker::track)
    .function("getPose", &StereoMbtTracker::getPose)
    .function("getPoseRight", &StereoMbtTracker::getPoseRight)
    .function("getProjectionError", &StereoMbtTracker::getProjectionError)
    .function("getNbFeatures", &StereoMbtTracker::getNbFeatures)
    .function("getModelForDisplay", &StereoMbtTracker::getModelForDisplay)
    .function("getFeaturesForDisplay", &StereoMbtTracker::getFeaturesForDisplay);
}
