#!/usr/bin/env bash
# Builds wasm/visp_rbt.js: the feature trackers of ViSP v3.7.0's render-based tracker (modules/tracker/rbt)
# compiled without Panda3D, plus our driver wasm/src/visp_rbt_bind.cpp (rendering is done in the browser).
# Needs the static ViSP/OpenCV libraries made by wasm/build.sh in WORK_DIR, and emcc/em++.
#
# Usage: wasm/build_rbt.sh [WORK_DIR]     (default: ~/Downloads/visp-wasm-build)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$HOME/Downloads/visp-wasm-build}"
VI="$WORK/visp-install" OI="$WORK/opencv-install"
SRC="$WORK/rbt-src" OBJ="$WORK/rbt-build"
FLAGS="-O3 -std=c++17 -fwasm-exceptions -ffile-prefix-map=$WORK=/build -ffile-prefix-map=$HERE=/src"

# 1. Copy of the rbt module (ViSP disables it without Panda3D), with two guards relaxed:
#    - vpRBSilhouettePointsExtractionSettings only reads render buffers: drop its Panda3D guard;
#    - vpRBKltTracker never uses OpenCV highgui: drop that requirement (as build.sh does for vpKltOpencv).
rm -rf "$SRC" && cp -R "$WORK/visp-src/modules/tracker/rbt" "$SRC"
perl -pi -e 's/^#if defined\(VISP_HAVE_PANDA3D\)$/#if 1 \/\/ (Panda3D guard removed for the wasm build)/' \
  "$SRC/include/visp3/rbt/vpRBSilhouettePointsExtractionSettings.h"
perl -pi -e 's/defined\(HAVE_OPENCV_HIGHGUI\) && //' "$SRC/include/visp3/rbt/vpRBKltTracker.h"
grep -q 'Panda3D guard removed' "$SRC/include/visp3/rbt/vpRBSilhouettePointsExtractionSettings.h"
! grep -q HAVE_OPENCV_HIGHGUI "$SRC/include/visp3/rbt/vpRBKltTracker.h"

# 2. Compile the Panda3D-free part of the module. Not compiled: rendering/* (Panda3D renderer and depth filters),
#    core/vpRBTracker.cpp (needs the renderer; mirrored in the binding), core/vpRBInitializationHelper.cpp,
#    core/vpRBConvergenceMetric.cpp, drift/*, vo/*, the factories (JSON only), the depth tracker and depth masks.
RBT_FILES=(core/vpRBSilhouetteControlPoint core/vpRBSilhouettePointsExtractionSettings core/vpTemporalWeighting
  core/vpRBTrackingResult features/vpRBFeatureTracker features/vpRBSilhouetteMeTracker
  features/vpRBSilhouetteCCDTracker features/vpRBKltTracker mask/vpColorHistogram mask/vpColorHistogramMask
  mask/vpObjectMask)
mkdir -p "$OBJ"
INC=(-I"$SRC/include" -I"$VI/include" -I"$OI/include/opencv4")
objs=()
for f in "${RBT_FILES[@]}"; do
  o="$OBJ/$(basename "$f").o"
  em++ $FLAGS "${INC[@]}" -c "$SRC/src/$f.cpp" -o "$o"
  objs+=("$o")
done

# 3. Link with our binding and the ViSP/OpenCV static libraries.
libs=()
for m in klt vision me visual_features core; do libs+=("$(ls "$VI"/lib/libvisp_${m}*.a | head -1)"); done
for m in calib3d features2d flann video imgproc core; do libs+=("$OI/lib/libopencv_$m.a"); done
for f in "$VI"/lib/visp*/3rdparty/*.a "$OI"/lib/opencv4/3rdparty/*.a; do [ -f "$f" ] && libs+=("$f"); done
tmp="$HERE/.visp_rbt.js.tmp.$$.js"
em++ $FLAGS -DVISPJS_BUILD_RBT "${INC[@]}" "$HERE/src/visp_rbt_bind.cpp" "${objs[@]}" "${libs[@]}" \
  -lembind -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createViSPRBT -sSINGLE_FILE=1 \
  -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=1GB -sENVIRONMENT=web,worker,node -o "$tmp"

# 4. Keep local folder paths out of the output (same-length replacement, the file stays valid).
perl -pi -e 's{\Q'"$WORK"'\E}{"/build" . ("/." x ((length("'"$WORK"'") - 7) / 2)) . "/"}ge' "$tmp"
if grep -q "/Users/" "$tmp"; then echo "local paths left in the output" >&2; exit 1; fi
mv -f "$tmp" "$HERE/visp_rbt.js"
ls -l "$HERE/visp_rbt.js"
