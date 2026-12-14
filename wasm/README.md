# ViSP model-based tracker for the browser (WebAssembly)

`visp_mbt.js` is a single self-contained ES module (WebAssembly embedded, no opencv.js needed) that
exposes ViSP's generic model-based tracker (`vpMbGenericTracker`: moving edges, KLT, depth-normal and
depth-dense features) to plain JavaScript as the class `MbtTracker`, plus the demo classes `MeLine`,
`MeEllipse`, `DotBlob`, `TemplateTracker`, `Pose`, `Servo` and `KeypointDetector` (below). It runs in browsers, workers and Node.

Inside: ViSP v3.7.0 modules core, me, vision, visual_features, klt, mbt, blob, tt, vs, a minimal static OpenCV 4.10.0 (core, imgproc, video, features2d,
flann, calib3d), ViSP's built-in pugixml (XML config) and the Emscripten runtime. No threads, no SIMD,
no Lapack/Eigen (ViSP uses OpenCV for SVD/inverse), no clipper (ViSP's documented fallback is used for
the KLT face masks).

## Usage

```js
import createViSP from './wasm/visp_mbt.js';
const V = await createViSP();
V.FS.mkdirTree('/m/chateau_parts');
V.FS.writeFile('/m/chateau.cao', caoBytes);            // Uint8Array or string; also the parts, XMLs
const t = new V.MbtTracker();
t.setTrackerType(true, true, false, true);              // edge, klt, depthNormal, depthDense
t.loadConfigXml('/m/chateau.xml', '/m/chateau_depth.xml');
t.setCamera(px, py, u0, v0);
t.setDepthCamera(dpx, dpy, du0, dv0, dw, dh);           // only with depth
t.setDepthMcolor(depth_M_color16);                     // 16 numbers, row-major
t.loadModel('/m/chateau.cao');
t.initFromPose(gray, w, h, cMo16) || console.error(t.getLastError());
// per frame
t.trackRGBD(gray, w, h, depthU16, dw, dh, scaleToMetres);  // or t.track(gray, w, h) without depth
const cMo = t.getPose();                                 // Float64Array(16), row-major, colour camera
const err = t.getProjectionError();                      // degrees (0..90), ViSP's own metric
const { lines, ellipses } = t.getModelForDisplay(w, h, false);
const { edges, klt } = t.getFeaturesForDisplay();
t.delete();                                              // free the C++ object
```

Full API (all methods that can fail return `true/false`; the reason is in `getLastError()`; no C++
exception ever reaches JS):

| method | notes |
|---|---|
| `setTrackerType(edge, klt, depthNormal, depthDense)` | recreates the tracker; re-applies config/cameras/model given before. At least edge or klt. With depth: two cameras (colour + depth) as in ViSP's `mbtGenericTrackingDepth`. |
| `hasDepth()` | |
| `setCamera(px, py, u0, v0)` / `setDepthCamera(px, py, u0, v0, w, h)` | pinhole, no distortion; override the XML `<camera>` |
| `setDepthMcolor(m16)` | X_depth = depth_M_color · X_color |
| `loadConfigXml(colorXml, depthXml)` / `loadModel(caoPath)` | paths in `Module.FS`; `.cao` `load("...")` includes are resolved relative to the file |
| `setMovingEdgeParams(maskSize, maskNumber, range, threshold, mu1, mu2, sampleStep)` | optional |
| `setKltParams(maxFeatures, winSize, quality, minDistance, pyramidLevels, maskBorder)` | optional |
| `setDepthSamplingStep(stepX, stepY)`, `setClipping(near, far)`, `setAngles(appearDeg, disappearDeg)`, `setScanLineVisibilityTest(b)`, `setGoodMovingEdgesRatioThreshold(r)`, `setDisplayFeatures(b)` | optional |
| `initFromPose(gray, w, h, cMo16)` | `gray`: Uint8Array w·h, or RGBA (e.g. `ImageData.data`, converted inside) |
| `track(gray, w, h)` | without depth |
| `trackRGBD(gray, w, h, depth, dw, dh, scale)` | `depth`: Uint16Array (raw · scale = metres) or Float32Array (value · scale = metres); 0 = no data. Point cloud built inside with the depth pinhole intrinsics (lens distortion ignored). |
| `getPose()` | Float64Array(16) |
| `getProjectionError()` | degrees |
| `getNbFeatures()` | `{edge, klt, depthNormal, depthDense}` |
| `getModelForDisplay(w, h, fullModel)` | `{lines: [x1,y1,x2,y2,…], ellipses: [xc,yc,n20,n11,n02,…]}` |
| `getFeaturesForDisplay()` | `{edges: [x,y,state,…] (state 0 = valid), klt: [x,y,id,…]}` |

`loadModel` silences ViSP's own `> N points / lines / cylinders …` console lines (std::cout is muted
while the `.cao` file is parsed); failures still come back through `getLastError()`.

## Demo classes

Same conventions as `MbtTracker`: create with `new V.X()`, free with `.delete()`; methods that can fail
return `true/false` (or an object with `ok`/`error`) and the reason is in `getLastError()`; no C++
exception reaches JS. `gray` is a Uint8Array of w·h or RGBA (4·w·h). Image points are `(u, v)` =
(column, row) pixels; flat arrays are `[u, v, u, v, …]`. All embind arguments are required.

**`MeLine`** (vpMeLine) and **`MeEllipse`** (vpMeEllipse), moving edges:

| method | notes |
|---|---|
| `setMe(range, threshold, sampleStep, maskSize)` | defaults 20, 20, 10, 5; threshold on ViSP's NORMALIZED_THRESHOLD scale. Call before `init`. |
| `setNormalizedThreshold(b)` | `false` = legacy OLD_THRESHOLD scale |
| `MeLine.init(gray, w, h, u1, v1, u2, v2)` | two points on the edge |
| `MeEllipse.init(gray, w, h, pts, circle)` | ≥ 5 contour points (≥ 3 for a circle), spread around it |
| `MeEllipse.initFromParams(gray, w, h, uc, vc, n20, n11, n02, circle)` | |
| `track(gray, w, h)` | |
| `MeLine.getLine()` | `{rho, theta, a, b, c, u1, v1, u2, v2, nbPoints}`; ViSP convention `i·cosθ + j·sinθ = ρ`, `a·i + b·j + c = 0` with i = v, j = u. Also `getRho()`, `getTheta()`, `getNbPoints()`. |
| `MeEllipse.getEllipse()` | `{uc, vc, n20, n11, n02, a, b, e, area, nbPoints, expectedDensity}` (a, b semi-axes in px, e in rad) |
| `getSites()` | Float64Array `[u, v, state, …]`, state 0 = tracked (vpMeSite::NO_SUPPRESSION) |

Edge positions match geometry drawn with the pixel-area convention (pixel u spans [u, u+1)).

**`DotBlob`** (vpDot2):

| method | notes |
|---|---|
| `setPrecision(grayLevel, size, ellipsoidShape)` | in [0, 1], ViSP defaults 0.8, 0.65, 0.65 (shape 0 = no shape test) |
| `setEllipsoidBadPointsPercentage(p)`, `setMaxSizeSearchDistPrecision(p)` | optional |
| `initTracking(gray, w, h, u, v, size)` | seed inside the blob; size 0 = unknown |
| `initTrackingLevels(gray, w, h, u, v, grayMin, grayMax, size)` | explicit gray range |
| `track(gray, w, h)` | |
| `getCog()` `{u, v}`, `getArea()`, `getWidth()`, `getHeight()`, `getBBox()` `{left, top, width, height}`, `getMoments()` `{n20, n11, n02}`, `getGrayLevels()` `{min, max, mean}`, `getEdges()` `[u, v, …]` | area = contour polygon area |
| `setModel(width, height, area, grayMin, grayMax)` | blob model for searching without a tracked blob |
| `searchDotsInArea(gray, w, h, u, v, aw, ah)` | `[{u, v, area, left, top, width, height}]` of blobs like this one (aw or ah 0 = whole image); may include the tracked blob itself |

**`TemplateTracker`** (module tt; the ESM variants are not bound):

| method | notes |
|---|---|
| `setType(tracker, warp)` | tracker `SSD_INVERSE_COMPOSITIONAL` (default), `SSD_FORWARD_COMPOSITIONAL`, `ZNCC_INVERSE_COMPOSITIONAL`; warp `HOMOGRAPHY` (default, 8 params) or `AFFINE` (6). Recreates the tracker. |
| `setSampling(si, sj)`, `setLambda(l)`, `setIterationMax(n)`, `setPyramidal(levels, levelToStop)`, `setThresholdGradient(t)`, `setGain(g)` | ViSP tutorial: 2, 2 / 0.001 / 200 / 2, 1. Before `init`. |
| `init(gray, w, h, pts, delaunay)` | reference image; `delaunay=false`: each 3 points a triangle (a rectangle = 6 points); `true`: polygon (4 points = 2 triangles, more = Delaunay) |
| `track(gray, w, h)` | |
| `getParams()` / `setParams(p)` | warp parameters (ViSP's p) |
| `getHomography()` | 3×3 row-major, reference pixel → current pixel (affine: last row 0 0 1) |
| `getCorners()` | the distinct init points, warped (Float64Array `[u, v, …]`) |
| `warpPoints(pts)`, `getNbIteration()`, `getDiverge()`, `getNbParam()` | |

**`Pose`** (vpPose):

| method | notes |
|---|---|
| `setCamera(px, py, u0, v0)` | for pixel input and `rmsPx` |
| `setPoints(obj, img, pixel)` | obj `[X, Y, Z, …]` (m), img `[x, y, …]` normalized or `[u, v, …]` pixels |
| `setInitialPose(cMo16)` | required by `VIRTUAL_VS` |
| `setRansac(threshold, nbInliersConsensus, maxTrials)` | threshold in the normalized plane (px / focal); defaults 1e-4, 4, 1000 |
| `setVvs(lambda, iterMax)` | defaults 0.9, 200 |
| `compute(method)` | `LAGRANGE`, `DEMENTHON`, `VIRTUAL_VS`, `DEMENTHON_VIRTUAL_VS`, `LAGRANGE_VIRTUAL_VS`, `DEMENTHON_LAGRANGE_VIRTUAL_VS`, `RANSAC` → `{ok, cMo (Float64Array 16), residual (Σ squared normalized errors over all points), rmsPx, ms, inliers (RANSAC indices), error}` |

**`Servo`** (vpServo, EYEINHAND_CAMERA, free-flying camera simulated like vpSimulatorCamera:
`cMo ← expmap(v, dt)⁻¹ · cMo`). Defaults are those of ViSP's tutorial-ibvs-4pts.cpp (20 cm square,
cMo = (0.15, −0.1, 1 m, 10°, −10°, 50°), cdMo = (0, 0, 0.75 m), λ = 0.5, CURRENT).

| method | notes |
|---|---|
| `setMode('IBVS' \| 'PBVS')` | IBVS: one vpFeaturePoint per 3D point (vpFeatureBuilder); PBVS: vpFeatureTranslation(cdMc) + vpFeatureThetaU(cdRc) |
| `setPoints(obj)` | `[X, Y, Z, …]`, N ≥ 3 |
| `setPose(cMo16)`, `setDesiredPose(cdMo16)`, `getPose()`, `getDesiredPose()` | |
| `setLambda(l)` / `setAdaptiveLambda(gain0, gainInf, slope0)` | constant / vpAdaptiveGain |
| `setInteractionMatrixType('CURRENT' \| 'DESIRED' \| 'MEAN')` | pseudo-inverse |
| `computeControlLaw()` | Float64Array(6) `(vx, vy, vz, wx, wy, wz)` camera frame, without moving |
| `step(dt)` | control law + move: `{v, errorNorm}` (error before the move) |
| `run(dt, maxIter, eps)` | loop in C++: `{iterations, errorNorm, converged}` |
| `getError()`, `getErrorNorm()`, `getImagePoints()` `{current, desired}` (normalized `[x, y, …]`) | |

**`KeypointDetector`** (vpKeyPoint, modules/vision; ORB detector + ORB descriptor + brute-force Hamming matcher with
Lowe's ratio test, pose by RANSAC + VVS). Same flow as ViSP's `tutorial-detection-object-mbt(2).cpp`: learn from
reference images whose object pose is known, then find the object and its pose in any image.

| method | notes |
|---|---|
| `setOrbParams(maxFeatures, nLevels, scaleFactor, fastThreshold)` | defaults 1000, 8, 1.2, 20; call before `learn` |
| `setMatchingRatio(r)` | best / second-best distance, default 0.8 |
| `setRansac(iterations, threshold, consensusPercent, minInliers)` | defaults 1000, 0.005 (normalized plane, ≈ 3 px at f = 600), 50 (stop early once this % of the matches agree; 0 = always run all iterations), 15 (`detect` is ok only with at least this many inliers) |
| `setLearningAngles(appearDeg, disappearDeg)` | face visibility while learning, defaults 70 / 80 |
| `learn(gray, w, h, cMo16, cam, caoPath)` | `cam` = `[px, py, u0, v0]` or `{px, py, u0, v0}`. Detects ORB keypoints, keeps those on visible faces of the CAD model at `cMo` (`vpMbGenericTracker::getPolygonFaces` + `vpKeyPoint::compute3DForPointsInPolygons`), stores descriptors + 3D points (`buildReference`). Call once per reference view (appended). → `{ok, nbDetected, nbKeypoints, nbReference, ms, error}`. Also sets the detection camera. |
| `setCamera(px, py, u0, v0)` | camera of the images given to `detect` (may differ from the reference camera) |
| `detect(gray, w, h)` | `vpKeyPoint::matchPoint(I, cam, cMo, error, elapsedTime)` → `{ok, cMo, nbKeypoints, nbMatches, nbInliers, reprojError (px), ms, msDetect, msExtract, msMatch, msPose, error}` |
| `getMatchesForDisplay()` | of the last `detect`: `{query, train: [u, v, …], ref: [view index, …], inlier: [0/1, …], keypoints: [u, v, …] (all ORB keypoints of the image)}`; `train` in reference-view pixels |
| `getReferenceKeypoints(view)` (−1 = all), `getReferencePoints3D()`, `getNbReferenceImages()`, `getNbReferencePoints()`, `reset()` | |

Note: `learn` computes the descriptors itself and re-pairs keypoints and 3D points by index, because
`cv::ORB::compute` returns the keypoints reordered by pyramid level while vpKeyPoint 3.7.0's
`buildReference(I, keypoints, points3f)` only re-pairs when keypoints were removed (with ORB, most 3D
points would end up attached to the wrong keypoints). ViSP's RANSAC (`vpPose`) stops as soon as the
consensus count is reached and otherwise keeps the best consensus, hence the separate early-stop
percentage and minimum inlier count.

## Test

`node wasm/test_me.mjs`, `test_blob.mjs`, `test_tt.mjs`, `test_pose.mjs`, `test_servo.mjs` exercise the
demo classes on synthetic data (moving line / ellipse / disks, a textured plane warped by known
homographies, noisy point projections with outliers, 4-point IBVS/PBVS) and exit non-zero on failure.

`node wasm/test_box.mjs` learns the five reference views of `data/box`, detects the box at frame 0 without an
initial pose, tracks it, loses it while it is out of view, detects it again and checks the error against the ground truth.

`node wasm/test_castle.mjs` tracks the 30 frames of `data/castle` in four modes (edge, edge+KLT,
edge+KLT+depth-dense, edge+KLT+depth-normal) and prints per-frame projection error, translation and
time. `DUMP_DIR=/some/dir node wasm/test_castle.mjs` also writes PGM overlays.

## Rebuild

`wasm/build.sh [WORK_DIR] [all|opencv|visp|bind]` (default work dir `~/Downloads/visp-wasm-build`,
outside this repo) clones OpenCV 4.10.0 and ViSP v3.7.0 at their tags, applies two small build
patches to the ViSP checkout (let ViSP find OpenCV under Emscripten; drop the unused OpenCV-highgui
requirement of `vpKltOpencv`), builds both as static wasm libraries and links `wasm/visp_mbt.js`.
Needs Emscripten (tested with 6.0.12), CMake, git, make, perl.

Link flags: `-O3 -fwasm-exceptions -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createViSP
-sSINGLE_FILE=1 -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=1GB -sENVIRONMENT=web,worker,node
-sEXPORTED_RUNTIME_METHODS=['FS'] -sFORCE_FILESYSTEM=1 -lembind`. ViSP signals errors with C++
exceptions, so native WebAssembly exception handling is used for every object (supported by all
current browsers).

## Licences

`visp_mbt.js` as a whole is distributed under **GPL-3.0-or-later** (our bindings
`src/*.cpp`, `src/visp_js_common.h` are GPL-3.0-or-later; ViSP is GPL-2.0-or-later, used under the "or later" option).
Bundled third-party components and their licence texts in `licenses/`:

| component | licence | file |
|---|---|---|
| ViSP 3.7.0 (Inria) | GPL-2.0-or-later | `ViSP-LICENSE.txt` |
| OpenCV 4.10.0 | Apache-2.0 | `OpenCV-LICENSE.txt` |
| zlib (built into OpenCV core) | zlib | `zlib-LICENSE.txt` |
| pugixml 1.14 (ViSP 3rdparty) | MIT | `pugixml-LICENSE.txt` |
| Emscripten runtime/JS glue | MIT / NCSA | `Emscripten-LICENSE.txt` |
| musl libc (via Emscripten) | MIT | `musl-COPYRIGHT.txt` |
| libc++ / libc++abi (via Emscripten) | Apache-2.0 WITH LLVM-exception | `libcxx-LICENSE.txt`, `libcxxabi-LICENSE.txt` |

Not included: clipper (Boost), Lapack, Eigen, OpenCV highgui/imgcodecs/videoio/dnn, opencv_contrib (xfeatures2d), nonfree code (no SIFT/SURF: `KeypointDetector` uses ORB from features2d).
