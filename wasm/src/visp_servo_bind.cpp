// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Visual-servoing simulator core -> `Servo`.
// vpServo (EYEINHAND_CAMERA) with either
//   IBVS: one vpFeaturePoint per 3D point (built with vpFeatureBuilder from the point projected by
//         cMo / cdMo), as in ViSP's tutorial-ibvs-4pts.cpp, or
//   PBVS: vpFeatureTranslation(cdMc) + vpFeatureThetaU(cdRc), as in servoSimu3D_cdMc_CamVelocity.cpp.
// The free-flying camera is simulated like vpSimulatorCamera: wMc <- wMc * expmap(v, dt), i.e.
// cMo <- expmap(v, dt)^-1 * cMo.

#include "visp_js_common.h"

#include <visp3/core/vpExponentialMap.h>
#include <visp3/core/vpPoint.h>
#include <visp3/visual_features/vpFeatureBuilder.h>
#include <visp3/visual_features/vpFeaturePoint.h>
#include <visp3/visual_features/vpFeatureThetaU.h>
#include <visp3/visual_features/vpFeatureTranslation.h>
#include <visp3/vs/vpAdaptiveGain.h>
#include <visp3/vs/vpServo.h>

#include <memory>

using namespace vispjs;

class Servo
{
public:
  Servo()
    : m_cMo(0.15, -0.1, 1., vpMath::rad(10), vpMath::rad(-10), vpMath::rad(50)), m_cdMo(0, 0, 0.75, 0, 0, 0)
  {
    // Default target: the 20 cm square of tutorial-ibvs-4pts.cpp.
    const double s = 0.1;
    m_obj = { vpPoint(-s, -s, 0), vpPoint(s, -s, 0), vpPoint(s, s, 0), vpPoint(-s, s, 0) };
    m_gain.initFromConstant(0.5);
  }
  const std::string &getLastError() const { return m_err.msg; }

  bool setMode(const std::string &mode)
  {
    if (mode != "IBVS" && mode != "PBVS")
      return m_err.fail("mode must be IBVS or PBVS");
    m_pbvs = (mode == "PBVS");
    m_dirty = true;
    return true;
  }
  // [X, Y, Z, ...] object points in metres (IBVS needs at least 3; 4 is the classic case).
  bool setPoints(val obj)
  {
    std::vector<double> d;
    if (!readDoubles(obj, d) || d.size() < 9 || d.size() % 3)
      return m_err.fail("need 3N numbers, N >= 3");
    m_obj.clear();
    for (size_t i = 0; i < d.size(); i += 3)
      m_obj.emplace_back(d[i], d[i + 1], d[i + 2]);
    m_dirty = true;
    return true;
  }
  bool setPose(val cMo)
  {
    if (!matFromJS(cMo, m_cMo))
      return m_err.fail("need 16 numbers");
    return true;
  }
  bool setDesiredPose(val cdMo)
  {
    if (!matFromJS(cdMo, m_cdMo))
      return m_err.fail("need 16 numbers");
    m_dirty = true;
    return true;
  }
  val getPose() const { return matToJS(m_cMo); }
  val getDesiredPose() const { return matToJS(m_cdMo); }

  void setLambda(double l)
  {
    m_gain.initFromConstant(l);
    if (m_task)
      m_task->setLambda(m_gain);
  }
  // lambda(|e|) = (gain0 - gainInf) * exp(-slope0 / (gain0 - gainInf) * |e|) + gainInf
  void setAdaptiveLambda(double gain0, double gainInf, double slope0)
  {
    m_gain.initStandard(gain0, gainInf, slope0);
    if (m_task)
      m_task->setLambda(m_gain);
  }
  bool setInteractionMatrixType(const std::string &t)
  {
    if (t == "CURRENT")
      m_Ltype = vpServo::CURRENT;
    else if (t == "DESIRED")
      m_Ltype = vpServo::DESIRED;
    else if (t == "MEAN")
      m_Ltype = vpServo::MEAN;
    else
      return m_err.fail("CURRENT, DESIRED or MEAN");
    m_dirty = true;
    return true;
  }

  // Velocity screw (vx, vy, vz, wx, wy, wz) in the camera frame for the current pose.
  val computeControlLaw()
  {
    vpColVector v(6);
    if (!m_err.guard([&] { v = control(); }))
      return val::null();
    return toF64(v.data, 6);
  }
  // computeControlLaw() + move the camera for dt seconds. Returns {v, errorNorm (before the move)}.
  val step(double dt)
  {
    val r = val::object();
    vpColVector v(6);
    if (!m_err.guard([&] {
          v = control();
          m_cMo = vpExponentialMap::direct(v, dt).inverse() * m_cMo;
        }))
      return val::null();
    r.set("v", toF64(v.data, 6));
    r.set("errorNorm", m_errNorm);
    return r;
  }
  // Run up to maxIter steps until the error norm is below eps. Returns {iterations, errorNorm, converged}.
  val run(double dt, unsigned maxIter, double eps)
  {
    val r = val::object();
    unsigned i = 0;
    bool ok = m_err.guard([&] {
      for (; i < maxIter; ++i) {
        vpColVector v = control();
        if (m_errNorm < eps)
          break;
        m_cMo = vpExponentialMap::direct(v, dt).inverse() * m_cMo;
      }
    });
    r.set("iterations", i);
    r.set("errorNorm", m_errNorm);
    r.set("converged", ok && m_errNorm < eps);
    return r;
  }

  val getError() const { return toF64(m_e.data, m_e.size()); }
  double getErrorNorm() const { return m_errNorm; }
  // Current and desired image points, normalized coordinates [x, y, ...] (both modes; for display).
  val getImagePoints() const
  {
    val o = val::object();
    o.set("current", project(m_cMo));
    o.set("desired", project(m_cdMo));
    return o;
  }

private:
  val project(const vpHomogeneousMatrix &M) const
  {
    std::vector<double> d;
    for (vpPoint P : m_obj) {
      P.track(M);
      d.push_back(P.get_x());
      d.push_back(P.get_y());
    }
    return toF64(d);
  }

  void rebuild()
  {
    m_task.reset(new vpServo());
    m_task->setServo(vpServo::EYEINHAND_CAMERA);
    m_task->setInteractionMatrixType(m_Ltype, vpServo::PSEUDO_INVERSE);
    m_task->setLambda(m_gain);
    if (m_pbvs) {
      m_t.reset(new vpFeatureTranslation(vpFeatureTranslation::cdMc));
      m_tu.reset(new vpFeatureThetaU(vpFeatureThetaU::cdRc));
      m_td.reset(new vpFeatureTranslation(vpFeatureTranslation::cdMc));
      m_tud.reset(new vpFeatureThetaU(vpFeatureThetaU::cdRc));
      vpHomogeneousMatrix I;
      m_td->buildFrom(I);
      m_tud->buildFrom(I);
      updateFeatures();
      m_task->addFeature(*m_t, *m_td);
      m_task->addFeature(*m_tu, *m_tud);
    }
    else {
      m_p.assign(m_obj.size(), vpFeaturePoint());
      m_pd.assign(m_obj.size(), vpFeaturePoint());
      for (size_t i = 0; i < m_obj.size(); ++i) {
        vpPoint P = m_obj[i];
        P.track(m_cdMo);
        vpFeatureBuilder::create(m_pd[i], P);
      }
      updateFeatures();
      for (size_t i = 0; i < m_obj.size(); ++i)
        m_task->addFeature(m_p[i], m_pd[i]);
    }
    m_dirty = false;
  }

  void updateFeatures()
  {
    if (m_pbvs) {
      vpHomogeneousMatrix cdMc = m_cdMo * m_cMo.inverse();
      m_t->buildFrom(cdMc);
      m_tu->buildFrom(cdMc);
    }
    else {
      for (size_t i = 0; i < m_obj.size(); ++i) {
        vpPoint P = m_obj[i];
        P.track(m_cMo);
        if (P.get_Z() <= 0)
          throw vpException(vpException::fatalError, "a point is behind the camera");
        vpFeatureBuilder::create(m_p[i], P);
      }
    }
  }

  vpColVector control()
  {
    if (m_dirty || !m_task)
      rebuild();
    else
      updateFeatures();
    vpColVector v = m_task->computeControlLaw();
    m_e = m_task->getError();
    m_errNorm = m_e.frobeniusNorm();
    return v;
  }

  Err m_err;
  std::vector<vpPoint> m_obj;
  vpHomogeneousMatrix m_cMo, m_cdMo;
  bool m_pbvs = false;
  bool m_dirty = true;
  vpServo::vpServoIteractionMatrixType m_Ltype = vpServo::CURRENT;
  vpAdaptiveGain m_gain;
  // Features must outlive the task, which keeps pointers to them: the task is declared last
  // so it is destroyed first.
  std::vector<vpFeaturePoint> m_p, m_pd;
  std::unique_ptr<vpFeatureTranslation> m_t, m_td;
  std::unique_ptr<vpFeatureThetaU> m_tu, m_tud;
  vpColVector m_e;
  double m_errNorm = 0;
  std::unique_ptr<vpServo> m_task;
};

EMSCRIPTEN_BINDINGS(visp_servo)
{
  emscripten::class_<Servo>("Servo")
    .constructor<>()
    .function("getLastError", &Servo::getLastError)
    .function("setMode", &Servo::setMode)
    .function("setPoints", &Servo::setPoints)
    .function("setPose", &Servo::setPose)
    .function("setDesiredPose", &Servo::setDesiredPose)
    .function("getPose", &Servo::getPose)
    .function("getDesiredPose", &Servo::getDesiredPose)
    .function("setLambda", &Servo::setLambda)
    .function("setAdaptiveLambda", &Servo::setAdaptiveLambda)
    .function("setInteractionMatrixType", &Servo::setInteractionMatrixType)
    .function("computeControlLaw", &Servo::computeControlLaw)
    .function("step", &Servo::step)
    .function("run", &Servo::run)
    .function("getError", &Servo::getError)
    .function("getErrorNorm", &Servo::getErrorNorm)
    .function("getImagePoints", &Servo::getImagePoints);
}
