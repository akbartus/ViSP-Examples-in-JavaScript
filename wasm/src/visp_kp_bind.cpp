// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Keypoint-based object detection and localisation: vpKeyPoint -> `KeypointDetector`.
// Same flow as ViSP's tutorial-detection-object-mbt(2).cpp: ORB keypoints of a reference image are
// kept when they fall on a visible face of the CAD model (vpMbGenericTracker::getPolygonFaces +
// vpKeyPoint::compute3DForPointsInPolygons), giving 2D descriptor <-> 3D point pairs; in a new image
// ORB keypoints are matched (brute-force Hamming, ratio test) and the pose comes from RANSAC + VVS
// (vpKeyPoint::matchPoint(I, cam, cMo, error, elapsedTime)).
// ORB only (OpenCV features2d); no SIFT/SURF (nonfree / xfeatures2d are not built).

#include "visp_js_common.h"

#include <visp3/core/vpCameraParameters.h>
#include <visp3/core/vpMath.h>
#include <visp3/core/vpPolygon.h>
#include <visp3/mbt/vpMbGenericTracker.h>
#include <visp3/vision/vpKeyPoint.h>

#include <opencv2/features2d.hpp>

#include <iostream>
#include <memory>
#include <set>
#include <utility>

using namespace vispjs;

class KeypointDetector
{
public:
  KeypointDetector() { reset(); }
  const std::string &getLastError() const { return m_err.msg; }

  // Forget the reference and re-create detector / extractor / matcher with the current settings.
  void reset()
  {
    m_kp.reset(new vpKeyPoint("ORB", "ORB", "BruteForce-Hamming"));
    m_nbRefs = 0;
    m_refCounts.clear();
    m_trainPts.clear();
    m_trainIds.clear();
    m_hasDetect = false;
    applySettings();
  }

  // ORB settings (cv::ORB): maxFeatures (default 1000), nLevels (8), scaleFactor (1.2), fastThreshold (20).
  // Applied to the reference built afterwards and to detection; call before learn().
  bool setOrbParams(int maxFeatures, int nLevels, double scaleFactor, int fastThreshold)
  {
    m_orbMax = maxFeatures;
    m_orbLevels = nLevels;
    m_orbScale = scaleFactor;
    m_orbFast = fastThreshold;
    return m_err.guard([&] { applySettings(); });
  }
  // Lowe's ratio test threshold (best / second best distance), default 0.8 as in the ViSP tutorial.
  void setMatchingRatio(double r)
  {
    m_ratio = r;
    m_err.guard([&] { applySettings(); });
  }
  // RANSAC: iterations (default 1000), inlier threshold in the normalized image plane (0.005, i.e. 3 px
  // at a 600 px focal length), early-stop consensus as a percentage of the matches (default 50; 0 = always
  // run all iterations), minInliers (default 15): detect() is ok only with at least that many inliers.
  void setRansac(int iterations, double threshold, double consensusPercent, int minInliers)
  {
    m_ransacIter = iterations;
    m_ransacThreshold = threshold;
    m_ransacPercent = consensusPercent;
    m_ransacMin = minInliers;
    m_err.guard([&] { applySettings(); });
  }
  // Face visibility used while learning (degrees, defaults 70 / 80, as ViSP's teabox.xml).
  void setLearningAngles(double appearDeg, double disappearDeg)
  {
    m_angleAppear = appearDeg;
    m_angleDisappear = disappearDeg;
  }

  // Add one reference view. gray: Uint8Array w*h or RGBA; cMo: 16 numbers (row-major) = pose of the
  // object in this image; cam: [px, py, u0, v0] or {px, py, u0, v0}; caoPath: CAD model in Module.FS.
  // May be called several times (views are appended). Returns {ok, nbKeypoints, nbReference, ms, error}.
  val learn(val gray, unsigned w, unsigned h, val cMo, val cam, const std::string &caoPath)
  {
    val r = val::object();
    double t0 = nowMs();
    unsigned kept = 0, detected = 0;
    vpHomogeneousMatrix M;
    vpCameraParameters c;
    bool ok = m_img.load(gray, w, h, m_err);
    if (ok && !matFromJS(cMo, M))
      ok = m_err.fail("cMo needs 16 numbers");
    if (ok && !camFromJS(cam, c))
      ok = m_err.fail("cam needs [px, py, u0, v0]");
    if (ok) {
      m_cam = c;
      m_camSet = true;
    }
    if (ok)
      ok = m_err.guard([&] {
        vpMbGenericTracker tracker(vpMbGenericTracker::EDGE_TRACKER);
        tracker.setCameraParameters(c);
        tracker.setAngleAppear(vpMath::rad(m_angleAppear));
        tracker.setAngleDisappear(vpMath::rad(m_angleDisappear));
        tracker.setNearClippingDistance(0.01);
        tracker.setFarClippingDistance(100.0);
        tracker.setClipping(tracker.getClipping() | vpMbtPolygon::FOV_CLIPPING);
        {
          struct MuteCout
          {
            std::streambuf *old = std::cout.rdbuf(nullptr);
            ~MuteCout()
            {
              std::cout.clear();
              std::cout.rdbuf(old);
            }
          } mute;
          tracker.loadModel(caoPath, false);
        }
        tracker.initFromPose(m_img.I, M); // sets the pose and the face visibility

        std::vector<cv::KeyPoint> kps;
        double el = 0;
        m_kp->detect(m_img.I, kps, el);
        detected = static_cast<unsigned>(kps.size());

        std::pair<std::vector<vpPolygon>, std::vector<std::vector<vpPoint> > > faces = tracker.getPolygonFaces(false);
        std::vector<cv::Point3f> pts3;
        vpKeyPoint::compute3DForPointsInPolygons(M, c, kps, faces.first, faces.second, pts3);
        if (kps.empty())
          throw vpException(vpException::fatalError, "no keypoint on a visible face of the model");
        // Descriptors are computed here rather than by buildReference(I, kps, pts3): cv::ORB::compute
        // returns the keypoints sorted by pyramid level, and vpKeyPoint (3.7.0) re-pairs the 3D points
        // only when keypoints were removed, not when they were reordered. Tag each keypoint with its
        // index (class_id survives compute) and re-pair explicitly.
        for (size_t i = 0; i < kps.size(); ++i)
          kps[i].class_id = static_cast<int>(i);
        cv::Mat desc;
        double elx = 0;
        m_kp->extract(m_img.I, kps, desc, elx);
        std::vector<cv::Point3f> pts3b;
        pts3b.reserve(kps.size());
        for (const cv::KeyPoint &k : kps) {
          if (k.class_id < 0 || static_cast<size_t>(k.class_id) >= pts3.size())
            throw vpException(vpException::fatalError, "keypoint lost its index during description");
          pts3b.push_back(pts3[static_cast<size_t>(k.class_id)]);
        }
        kept = m_kp->buildReference(m_img.I, kps, desc, pts3b, m_nbRefs > 0, static_cast<int>(m_nbRefs));
        for (size_t i = 0; i < kps.size(); ++i) {
          m_trainPts.push_back(kps[i].pt.x);
          m_trainPts.push_back(kps[i].pt.y);
          m_trainIds.push_back(m_nbRefs);
        }
        m_refCounts.push_back(static_cast<unsigned>(kps.size()));
        ++m_nbRefs;
      });
    r.set("ok", ok);
    r.set("nbDetected", detected);
    r.set("nbKeypoints", ok ? static_cast<unsigned>(m_refCounts.back()) : 0u);
    r.set("nbReference", static_cast<unsigned>(m_trainIds.size()));
    r.set("ms", nowMs() - t0);
    r.set("error", m_err.msg);
    (void)kept;
    return r;
  }

  unsigned getNbReferenceImages() const { return m_nbRefs; }
  unsigned getNbReferencePoints() const { return static_cast<unsigned>(m_trainIds.size()); }

  // Learned keypoints of reference view `ref` (-1 = all): Float64Array [u, v, ...] in that view's pixels.
  val getReferenceKeypoints(int ref) const
  {
    std::vector<double> o;
    for (size_t i = 0; i < m_trainIds.size(); ++i)
      if (ref < 0 || static_cast<int>(m_trainIds[i]) == ref) {
        o.push_back(m_trainPts[2 * i]);
        o.push_back(m_trainPts[2 * i + 1]);
      }
    return toF64(o);
  }
  // 3D points (object frame) of the reference: Float64Array [X, Y, Z, ...].
  val getReferencePoints3D() const
  {
    std::vector<double> o;
    m_err.guard([&] {
      std::vector<cv::Point3f> p;
      m_kp->getTrainPoints(p);
      for (const cv::Point3f &q : p) {
        o.push_back(q.x);
        o.push_back(q.y);
        o.push_back(q.z);
      }
    });
    return toF64(o);
  }

  // Camera used by detect(); learn() sets it too.
  void setCamera(double px, double py, double u0, double v0)
  {
    m_cam.initPersProjWithoutDistortion(px, py, u0, v0);
    m_camSet = true;
  }

  // Detect + match + pose in a new image, with the camera of setCamera() / the last learn().
  // {ok, cMo, nbKeypoints, nbMatches, nbInliers, reprojError (mean inlier reprojection error, px),
  //  ms, msDetect, msExtract, msMatch, msPose, error}
  val detect(val gray, unsigned w, unsigned h)
  {
    val r = val::object();
    double t0 = nowMs();
    const vpCameraParameters &c = m_cam;
    vpHomogeneousMatrix cMo;
    double reproj = -1, el = 0;
    bool found = false;
    m_hasDetect = false;
    bool ok = m_img.load(gray, w, h, m_err);
    if (ok && !m_camSet)
      ok = m_err.fail("no camera: call setCamera() or learn() first");
    if (ok && m_nbRefs == 0)
      ok = m_err.fail("no reference: call learn() first");
    if (ok)
      ok = m_err.guard([&] {
        struct MuteCerr
        {
          std::streambuf *old = std::cerr.rdbuf(nullptr);
          ~MuteCerr()
          {
            std::cerr.clear();
            std::cerr.rdbuf(old);
          }
        } mute;
        found = m_kp->matchPoint(m_img.I, c, cMo, reproj, el);
        m_hasDetect = true;
      });
    if (ok && !found && m_err.msg.empty())
      m_err.msg = "not enough RANSAC inliers";
    std::vector<cv::KeyPoint> q;
    if (m_hasDetect)
      m_err.guard([&] { m_kp->getQueryKeyPoints(q, false); });
    unsigned nbMatches = m_hasDetect ? static_cast<unsigned>(m_kp->getMatches().size()) : 0u;
    unsigned nbInliers = m_hasDetect ? static_cast<unsigned>(m_kp->getRansacInliers().size()) : 0u;
    if (found && nbInliers < static_cast<unsigned>(m_ransacMin)) {
      found = false;
      m_err.msg = "not enough RANSAC inliers";
    }
    r.set("ok", ok && found);
    r.set("cMo", matToJS(cMo));
    r.set("nbKeypoints", static_cast<unsigned>(q.size()));
    r.set("nbMatches", nbMatches);
    r.set("nbInliers", nbInliers);
    r.set("reprojError", found ? reproj : NAN);
    r.set("ms", nowMs() - t0);
    r.set("msDetect", m_hasDetect ? m_kp->getDetectionTime() : 0.0);
    r.set("msExtract", m_hasDetect ? m_kp->getExtractionTime() : 0.0);
    r.set("msMatch", m_hasDetect ? m_kp->getMatchingTime() : 0.0);
    r.set("msPose", m_hasDetect ? m_kp->getPoseTime() : 0.0);
    r.set("error", m_err.msg);
    return r;
  }

  // Of the last detect(): {query: [u, v, ...] current-image keypoints of the matches, train: [u, v, ...]
  // their reference keypoints (in reference-view pixels), ref: [view index, ...], inlier: [0|1, ...],
  // keypoints: [u, v, ...] all ORB keypoints of the current image}.
  val getMatchesForDisplay() const
  {
    val r = val::object();
    std::vector<double> qv, tv, rv, iv, kv;
    if (m_hasDetect)
      m_err.guard([&] {
        std::vector<std::pair<cv::KeyPoint, cv::KeyPoint> > m = m_kp->getMatchQueryToTrainKeyPoints();
        std::vector<vpImagePoint> inl = m_kp->getRansacInliers();
        std::set<std::pair<float, float> > in;
        for (const vpImagePoint &p : inl)
          in.insert(std::make_pair(static_cast<float>(p.get_u()), static_cast<float>(p.get_v())));
        for (const auto &pr : m) {
          qv.push_back(pr.first.pt.x);
          qv.push_back(pr.first.pt.y);
          tv.push_back(pr.second.pt.x);
          tv.push_back(pr.second.pt.y);
          rv.push_back(pr.second.class_id);
          iv.push_back(in.count(std::make_pair(pr.first.pt.x, pr.first.pt.y)) ? 1 : 0);
        }
        std::vector<cv::KeyPoint> all;
        m_kp->getQueryKeyPoints(all, false);
        for (const cv::KeyPoint &k : all) {
          kv.push_back(k.pt.x);
          kv.push_back(k.pt.y);
        }
      });
    r.set("query", toF64(qv));
    r.set("train", toF64(tv));
    r.set("ref", toF64(rv));
    r.set("inlier", toF64(iv));
    r.set("keypoints", toF64(kv));
    return r;
  }

private:
  static bool camFromJS(const val &cam, vpCameraParameters &c)
  {
    if (cam.isUndefined() || cam.isNull())
      return false;
    double px, py, u0, v0;
    if (!cam["px"].isUndefined()) {
      px = cam["px"].as<double>();
      py = cam["py"].as<double>();
      u0 = cam["u0"].as<double>();
      v0 = cam["v0"].as<double>();
    }
    else {
      std::vector<double> d;
      if (!readDoubles(cam, d) || d.size() < 4)
        return false;
      px = d[0], py = d[1], u0 = d[2], v0 = d[3];
    }
    if (!(px > 0) || !(py > 0))
      return false;
    c.initPersProjWithoutDistortion(px, py, u0, v0);
    return true;
  }

  void applySettings()
  {
    cv::Ptr<cv::ORB> det = m_kp->getDetector("ORB").dynamicCast<cv::ORB>();
    if (det) {
      det->setMaxFeatures(m_orbMax);
      det->setNLevels(m_orbLevels);
      det->setScaleFactor(m_orbScale);
      det->setFastThreshold(m_orbFast);
    }
    cv::Ptr<cv::ORB> ext = m_kp->getExtractor("ORB").dynamicCast<cv::ORB>();
    if (ext) {
      ext->setMaxFeatures(m_orbMax);
      ext->setNLevels(m_orbLevels);
      ext->setScaleFactor(m_orbScale);
      ext->setFastThreshold(m_orbFast);
    }
    m_kp->setFilterMatchingType(vpKeyPoint::ratioDistanceThreshold);
    m_kp->setMatchingRatioThreshold(m_ratio);
    m_kp->setUseRansacVVS(true);
    m_kp->setRansacParallel(false);
    m_kp->setRansacIteration(m_ransacIter);
    m_kp->setRansacThreshold(m_ransacThreshold);
    // vpPose's RANSAC keeps the best consensus and stops early once it reaches the "consensus" count;
    // minInliers is checked afterwards, in detect().
    if (m_ransacPercent > 0) {
      m_kp->setUseRansacConsensusPercentage(true);
      m_kp->setRansacConsensusPercentage(m_ransacPercent);
    }
    else {
      m_kp->setUseRansacConsensusPercentage(false);
      m_kp->setRansacMinInlierCount(1 << 30); // never stop early: run all iterations
    }
  }

  mutable Err m_err;
  vpCameraParameters m_cam;
  bool m_camSet = false;
  std::unique_ptr<vpKeyPoint> m_kp;
  GrayLoader m_img;
  unsigned m_nbRefs = 0;
  std::vector<unsigned> m_refCounts;
  std::vector<double> m_trainPts;
  std::vector<unsigned> m_trainIds;
  bool m_hasDetect = false;
  int m_orbMax = 1000, m_orbLevels = 8, m_orbFast = 20;
  double m_orbScale = 1.2;
  double m_ratio = 0.8;
  int m_ransacIter = 1000;
  double m_ransacThreshold = 0.005, m_ransacPercent = 50.0;
  int m_ransacMin = 15;
  double m_angleAppear = 70, m_angleDisappear = 80;
};

EMSCRIPTEN_BINDINGS(visp_keypoint)
{
  emscripten::class_<KeypointDetector>("KeypointDetector")
    .constructor<>()
    .function("getLastError", &KeypointDetector::getLastError)
    .function("reset", &KeypointDetector::reset)
    .function("setOrbParams", &KeypointDetector::setOrbParams)
    .function("setMatchingRatio", &KeypointDetector::setMatchingRatio)
    .function("setRansac", &KeypointDetector::setRansac)
    .function("setLearningAngles", &KeypointDetector::setLearningAngles)
    .function("learn", &KeypointDetector::learn)
    .function("getNbReferenceImages", &KeypointDetector::getNbReferenceImages)
    .function("getNbReferencePoints", &KeypointDetector::getNbReferencePoints)
    .function("getReferenceKeypoints", &KeypointDetector::getReferenceKeypoints)
    .function("getReferencePoints3D", &KeypointDetector::getReferencePoints3D)
    .function("setCamera", &KeypointDetector::setCamera)
    .function("detect", &KeypointDetector::detect)
    .function("getMatchesForDisplay", &KeypointDetector::getMatchesForDisplay);
}
