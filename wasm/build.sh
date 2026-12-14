#!/usr/bin/env bash
# Rebuilds wasm/visp_mbt.js: ViSP v3.7.0 model-based tracker + minimal OpenCV 4.10.0,
# compiled to WebAssembly with Emscripten, plus our embind bindings (all of wasm/src/*.cpp).
#
# Usage: wasm/build.sh [WORK_DIR] [STEP]
#   WORK_DIR  where sources and build trees go (default: ~/Downloads/visp-wasm-build)
#   STEP      all (default) | opencv | visp | bind
# Needs: emcc/emcmake/emmake (Emscripten), cmake, git, make.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$HOME/Downloads/visp-wasm-build}"
STEP="${2:-all}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}"
VISP_TAG=v3.7.0
OPENCV_TAG=4.10.0
EXC="-fwasm-exceptions"   # ViSP reports errors with C++ exceptions; must match across all objects
EXC="$EXC -ffile-prefix-map=$WORK=/build"   # keep local folder paths (from __FILE__ in error messages) out of the output

mkdir -p "$WORK"
cd "$WORK"

fetch() {
  [ -d opencv-src ] || git clone -q --depth 1 --branch "$OPENCV_TAG" https://github.com/opencv/opencv.git opencv-src
  [ -d visp-src ]   || git clone -q --depth 1 --branch "$VISP_TAG"   https://github.com/lagadic/visp.git visp-src
  # ViSP only looks for OpenCV via its iOS/naoqi finder when a toolchain file is set (as emcmake does).
  # Let it use the regular OpenCVConfig.cmake under Emscripten.
  # (the file has CRLF line endings, hence the optional \r)
  perl -pi -e 's/^if\(CMAKE_TOOLCHAIN_FILE\)(\r?)$/if(CMAKE_TOOLCHAIN_FILE AND NOT EMSCRIPTEN)$1/' visp-src/CMakeLists.txt
  grep -q 'CMAKE_TOOLCHAIN_FILE AND NOT EMSCRIPTEN' visp-src/CMakeLists.txt
  # vpKltOpencv is compiled only when OpenCV highgui exists and includes its header, but never uses it.
  # Drop that requirement so the KLT tracker builds against our highgui-free OpenCV.
  perl -pi -e 's/defined\(HAVE_OPENCV_HIGHGUI\) && (defined\(HAVE_OPENCV_IMGPROC\) && defined\(HAVE_OPENCV_VIDEO\))/$1/; s{^#include <opencv2/highgui/highgui.hpp>}{// (highgui include removed for the wasm build)}' \
    visp-src/modules/tracker/klt/include/visp3/klt/vpKltOpencv.h visp-src/modules/tracker/klt/src/vpKltOpencv.cpp
}

build_opencv() {
  mkdir -p opencv-build
  (cd opencv-build && emcmake cmake ../opencv-src \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/opencv-install" \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,video,features2d,flann,calib3d \
    -DBUILD_opencv_dnn=OFF -DBUILD_opencv_imgcodecs=OFF -DBUILD_opencv_videoio=OFF -DBUILD_opencv_highgui=OFF \
    -DBUILD_opencv_js=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_world=OFF \
    -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_PTHREADS_PF=OFF -DWITH_OPENCL=OFF -DWITH_TBB=OFF -DWITH_OPENMP=OFF \
    -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF -DWITH_QUIRC=OFF -DWITH_FFMPEG=OFF \
    -DWITH_GTK=OFF -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF \
    -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF -DWITH_IMGCODEC_HDR=OFF -DBUILD_ZLIB=ON \
    -DCV_ENABLE_INTRINSICS=OFF -DCPU_BASELINE= -DCPU_DISPATCH= -DCV_TRACE=OFF -DOPENCV_ENABLE_NONFREE=OFF \
    -DENABLE_PIC=FALSE -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
    -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DBUILD_opencv_python2=OFF -DOPENCV_GENERATE_PKGCONFIG=OFF \
    -DBUILD_PACKAGE=OFF -DCMAKE_CXX_FLAGS="$EXC" -DCMAKE_C_FLAGS="$EXC" \
    && emmake make -j"$JOBS" && make install)
}

build_visp() {
  local off=()
  # Built: core me vision visual_features klt mbt (+ blob tt vs for later bindings).
  for m in gui io robot sensor ar detection imgproc java python tt_mi dnn_tracker rbt; do
    off+=("-DBUILD_MODULE_visp_$m=OFF")
  done
  local use_off=()
  for u in X11 GDI DIRECT3D GTK2 COIN3D OGRE OIS PANDA3D OPENMP THREADS EIGEN3 LAPACK GSL MKL OPENBLAS NETLIB ATLAS \
           PYLON REALSENSE2 PCL NLOHMANN_JSON XML2 ZLIB JPEG PNG ZBAR DMTX ARIA YARP TENSORRT LIBFREENECT LIBUSB_1 \
           V4L2 DC1394 FLYCAPTURE UEYE COMEDI OCCIPITAL_STRUCTURE UR_RTDE VIRTUOSE FRANKA MAVSDK PYBIND11 ARSDK \
           FTIITSDK BICLOPS PTU46 FLIRPTUSDK CMU1394 QUALISYS VICON JACOSDK SOQT SOXT SOWIN; do
    use_off+=("-DUSE_$u=OFF")
  done
  mkdir -p visp-build
  (cd visp-build && emcmake cmake ../visp-src \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/visp-install" -DBUILD_SHARED_LIBS=OFF \
    "${off[@]}" "${use_off[@]}" \
    -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_TUTORIALS=OFF -DBUILD_DEMOS=OFF -DBUILD_APPS=OFF \
    -DBUILD_JAVA=OFF -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_DEPRECATED_FUNCTIONS=OFF \
    -DUSE_OPENCV=ON -DOpenCV_DIR="$WORK/opencv-install/lib/cmake/opencv4" \
    -DWITH_LAPACK=OFF -DWITH_CLIPPER=OFF -DWITH_PUGIXML=ON -DWITH_SIMDLIB=OFF -DWITH_STBIMAGE=OFF \
    -DWITH_TINYEXR=OFF -DWITH_APRILTAG=OFF -DWITH_MINIZ=OFF -DWITH_ATIDAQ=OFF -DWITH_QBDEVICE=OFF \
    -DWITH_TAKKTILE2=OFF -DWITH_CATCH2=OFF -DWITH_POLOLU=OFF \
    -DENABLE_SSE2=OFF -DENABLE_SSE3=OFF -DENABLE_SSSE3=OFF \
    -DCMAKE_CXX_FLAGS="$EXC" -DCMAKE_C_FLAGS="$EXC" \
    && emmake make -j"$JOBS" && make install)
}

build_bind() {
  local VI="$WORK/visp-install" OI="$WORK/opencv-install"
  local libs=()
  for m in mbt tt vs blob klt vision me visual_features core; do libs+=("$(ls "$VI"/lib/libvisp_${m}*.a | head -1)"); done
  local extra=("$VI"/lib/visp*/3rdparty/*.a "$VI"/lib/3rdparty/*.a)
  local cvlibs=()
  for m in calib3d features2d flann video imgproc core; do cvlibs+=("$OI/lib/libopencv_$m.a"); done
  cvlibs+=("$OI"/lib/opencv4/3rdparty/*.a)
  local existing=()
  for f in "${extra[@]}"; do [ -f "$f" ] && existing+=("$f"); done
  # Link to a temp file next to the output, then rename.
  local tmp="$HERE/.visp_mbt.js.tmp.$$.js"
  em++ -O3 -std=c++17 $EXC \
    -I"$VI/include" -I"$OI/include/opencv4" \
    "$HERE"/src/*.cpp \
    "${libs[@]}" "${existing[@]+"${existing[@]}"}" "${cvlibs[@]}" \
    -lembind \
    -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createViSP -sSINGLE_FILE=1 \
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=1GB -sENVIRONMENT=web,worker,node \
    -sEXPORTED_RUNTIME_METHODS=['FS'] -sFORCE_FILESYSTEM=1 \
    -o "$tmp"
  mv -f "$tmp" "$HERE/visp_mbt.js"   # atomic replace: pages loading the old file never see a partial one
  ls -l "$HERE/visp_mbt.js"
}

case "$STEP" in
  all)    fetch; build_opencv; build_visp; build_bind ;;
  opencv) fetch; build_opencv ;;
  visp)   fetch; build_visp ;;
  bind)   build_bind ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac
