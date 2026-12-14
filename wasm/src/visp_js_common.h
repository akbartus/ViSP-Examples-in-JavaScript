// Embind bindings for ViSP. Copyright (C) 2026 Akbar S. GPL-3.0-or-later.
//
// This program is free software: you can redistribute it and/or modify it under the terms of the
// GNU General Public License as published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version. This program is distributed in the hope that it
// will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// Small helpers shared by the demo bindings (visp_me_bind.cpp, visp_blob_bind.cpp, visp_tt_bind.cpp,
// visp_pose_bind.cpp, visp_servo_bind.cpp). Header-only; everything is inline.

#pragma once

#include <emscripten/bind.h>
#include <emscripten/emscripten.h>
#include <emscripten/val.h>

#include <visp3/core/vpException.h>
#include <visp3/core/vpHomogeneousMatrix.h>
#include <visp3/core/vpImage.h>
#include <visp3/core/vpImageConvert.h>

#include <exception>
#include <string>
#include <vector>

namespace vispjs
{
using emscripten::val;
#ifdef ENABLE_VISP_NAMESPACE
using namespace VISP_NAMESPACE_NAME;
#endif

// Copy the first n elements of a JS typed array into dst (one TypedArray.prototype.set call).
template <typename T> inline bool copyTyped(const val &arr, T *dst, size_t n)
{
  if (arr.isUndefined() || arr.isNull())
    return false;
  size_t len = arr["length"].as<size_t>();
  if (len < n)
    return false;
  if (n == 0)
    return true;
  val view(emscripten::typed_memory_view(n, dst));
  if (len == n)
    view.call<void>("set", arr);
  else
    view.call<void>("set", arr.call<val>("subarray", 0, static_cast<double>(n)));
  return true;
}

// Any JS array-like of numbers (Array, typed array) -> std::vector<double>.
inline bool readDoubles(const val &arr, std::vector<double> &out)
{
  if (arr.isUndefined() || arr.isNull())
    return false;
  val f = val::global("Float64Array").call<val>("from", arr);
  size_t n = f["length"].as<size_t>();
  out.resize(n);
  return copyTyped(f, out.data(), n);
}

// Copy into a fresh Float64Array owned by JS.
inline val toF64(const double *d, size_t n)
{
  return val::global("Float64Array").new_(emscripten::typed_memory_view(n, d));
}
inline val toF64(const std::vector<double> &v) { return toF64(v.data(), v.size()); }

inline bool matFromJS(const val &arr, vpHomogeneousMatrix &M)
{
  std::vector<double> d;
  if (!readDoubles(arr, d) || d.size() < 16)
    return false;
  for (unsigned r = 0; r < 4; ++r)
    for (unsigned c = 0; c < 4; ++c)
      M[r][c] = d[r * 4 + c];
  return true;
}

inline val matToJS(const vpHomogeneousMatrix &M)
{
  double d[16];
  for (unsigned r = 0; r < 4; ++r)
    for (unsigned c = 0; c < 4; ++c)
      d[r * 4 + c] = M[r][c];
  return toF64(d, 16);
}

inline double nowMs() { return emscripten_get_now(); }

// Error holder: every bound method runs its body through guard(); no C++ exception reaches JS.
struct Err
{
  std::string msg;
  template <typename F> bool guard(F f)
  {
    try {
      f();
      msg.clear();
      return true;
    }
    catch (const vpException &e) {
      msg = e.getStringMessage();
      if (msg.empty())
        msg = e.what();
    }
    catch (const std::exception &e) {
      msg = e.what();
    }
    catch (...) {
      msg = "unknown C++ exception";
    }
    return false;
  }
  bool fail(const std::string &m)
  {
    msg = m;
    return false;
  }
};

// Gray image from a Uint8Array of w*h, or RGBA of 4*w*h (e.g. ImageData.data, converted).
struct GrayLoader
{
  vpImage<unsigned char> I;
  std::vector<unsigned char> rgba;
  bool load(const val &arr, unsigned w, unsigned h, Err &err)
  {
    if (w == 0 || h == 0 || arr.isUndefined() || arr.isNull())
      return err.fail("bad image");
    size_t n = static_cast<size_t>(w) * h;
    size_t len = arr["length"].as<size_t>();
    if (I.getWidth() != w || I.getHeight() != h)
      I.resize(h, w);
    if (len >= 4 * n) {
      rgba.resize(4 * n);
      copyTyped(arr, rgba.data(), 4 * n);
      vpImageConvert::RGBaToGrey(rgba.data(), I.bitmap, static_cast<unsigned>(n));
      return true;
    }
    if (!copyTyped(arr, I.bitmap, n))
      return err.fail("image array shorter than w*h");
    return true;
  }
};
} // namespace vispjs
