# Credits

## Inside wasm/visp_mbt.js

- ViSP 3.7.0 (modules core, me, vision, visual_features, klt, mbt, blob, tt, vs): Inria. GPL-2.0-or-later. https://github.com/lagadic/visp. Two small build patches are applied: let ViSP find OpenCV under Emscripten, and drop an unused OpenCV highgui include in `vpKltOpencv`. Licence text: `wasm/licenses/ViSP-LICENSE.txt`.
- OpenCV 4.10.0 (core, imgproc, video, features2d, flann, calib3d): OpenCV team. Apache-2.0. https://github.com/opencv/opencv. Unmodified. `wasm/licenses/OpenCV-LICENSE.txt`.
- zlib (built into OpenCV core): Jean-loup Gailly and Mark Adler. zlib licence. https://zlib.net. `wasm/licenses/zlib-LICENSE.txt`.
- pugixml 1.14 (bundled with ViSP): Arseny Kapoulkine. MIT. https://pugixml.org. `wasm/licenses/pugixml-LICENSE.txt`.
- Emscripten runtime and JS glue: Emscripten contributors. MIT / NCSA. https://github.com/emscripten-core/emscripten. `wasm/licenses/Emscripten-LICENSE.txt`.
- musl libc (via Emscripten): Rich Felker and contributors. MIT. https://musl.libc.org. `wasm/licenses/musl-COPYRIGHT.txt`.
- libc++ and libc++abi (via Emscripten): LLVM project. Apache-2.0 WITH LLVM-exception. https://libcxx.llvm.org. `wasm/licenses/libcxx-LICENSE.txt`, `wasm/licenses/libcxxabi-LICENSE.txt`.
- JavaScript bindings (`wasm/src/`): this repository. GPL-3.0-or-later.

## Inside wasm/visp_rbt.js

- ViSP 3.7.0 render-based tracker (modules/tracker/rbt: silhouette moving-edge, silhouette colour (CCD) and KLT feature trackers, colour histogram and mask), compiled without Panda3D; its tracking loop, clipping and silhouette extraction are re-implemented in our driver (`wasm/src/visp_rbt_bind.cpp`, GPL-3.0-or-later); rendering is done in the browser with WebGL2. Inria. GPL-2.0-or-later. Linked with the same ViSP, OpenCV, zlib, pugixml and Emscripten components as `wasm/visp_mbt.js` (licence texts in `wasm/licenses/`).

## Ported JavaScript helpers (visp/)

All derived from ViSP (Inria, GPL-2.0-or-later) and distributed here under GPL-3.0-or-later. Changes: translated to JavaScript, simplified as noted in each file header. Source: https://github.com/lagadic/visp

- `visp/camera.js`: from `vpCameraParameters`, `vpMeterPixelConversion`, `vpPixelMeterConversion` (modules/core). Only the perspective models are kept.
- `visp/math.js`: from `vpMath`, `vpRotationMatrix`, `vpThetaUVector`, `vpHomogeneousMatrix`, `vpVelocityTwistMatrix`, `vpExponentialMap`, `vpRobust` (modules/core). SVD and inverse are rewritten.
- `visp/cao.js`: from the CAO loader in `vpMbTracker.cpp` (modules/tracker/mbt). Asynchronous, returns a plain model object, no VRML.
- `visp/model.js`: from `vpPolygon3D`, `vpMbtPolygon`, `vpMbHiddenFaces`, `vpMbtDistanceLine`, `vpMbEdgeTracker`, `vpMbTracker`. No scan-line visibility, no moving edges.
- `visp/draw.js`: this repository (GPL-3.0-or-later), following the display conventions of `vpMbTracker::display()` and `vpDisplay::displayFrame()`.

## Shared UI (assets/)

- `assets/style.css` and `assets/ui.js`: from the author's OpenCV.js Examples repository. MIT, same author. Changes: adapted for these pages. `style.css` loads the Roboto fonts from Google Fonts at run time (Apache-2.0).
- `assets/model_upload.js` (OBJ, STL, PLY, GLB and .cao readers, mesh to .cao), `assets/synth_scene.js` (synthetic test renderer) and `assets/model_align.js` (drag-to-align start): this repository. GPL-3.0-or-later.

## Sample data (data/)

- `data/castle`: the "castel" RGB-D sequence, CAD model and tracker settings from ViSP-images. Inria. GPL-2.0. https://github.com/lagadic/visp-images (commit ca09c52fe0ff9bb0ddd0e5e24c6a635ce0fa8b43, folder mbt-depth/castel). Changes: colour PNGs renumbered, depth files stripped of their 8-byte header, model and config files unchanged; `.pfm`, `chateau.ppm` and `chateau_gantry.wrl` left out.
- `data/blob`: this repository's own rendering. GPL-3.0-or-later. Procedural, no third-party material.
- `data/tt`: this repository's own rendering. GPL-3.0-or-later. Procedural landscape, no third-party material.
- `data/bricks`: this repository's own rendering. GPL-3.0-or-later. Procedural, no third-party material.
- `data/box`: this repository's own rendering. GPL-3.0-or-later. Procedural, no third-party material.
- `data/car`: this repository's own rendering of a generic toy car, colour plus simulated depth-sensor images. GPL-3.0-or-later. Procedural, no third-party material.
- `data/cross`: this repository's own rendering of a light wooden block of the same shape as ViSP's model-based tracker example object (dimensions only; ViSP's own files are not used). GPL-3.0-or-later. Procedural, no third-party material.
- `data/stereo`: this repository's own stereo rendering of the toy car from `data/car`. GPL-3.0-or-later. Procedural, no third-party material.
- `data/models`: rubber duck and sitting rabbit, this repository's own procedural models (blended ellipsoids meshed and simplified with our own code; not derived from any existing model or scan). GPL-3.0-or-later. No third-party material.
- `data/me`: this repository's own rendering. GPL-3.0-or-later. Procedural, no third-party material.
- `data/pose`: printable target and its coordinates, made for this repository. GPL-3.0-or-later.
- The only third-party data is the castle sequence; no third-party textures, images or artwork are used anywhere else.

## Methods and references

- A.I. Comport, E. Marchand, M. Pressigout, F. Chaumette, "Real-time markerless tracking for augmented reality: the virtual visual servoing framework", IEEE Transactions on Visualization and Computer Graphics, 2006.
- S. Trinh, F. Spindler, E. Marchand, F. Chaumette, "A modular framework for model-based visual tracking using edge, texture and depth features", IEEE/RSJ IROS, 2018.
- E. Rublee, V. Rabaud, K. Konolige, G. Bradski, "ORB: an efficient alternative to SIFT or SURF", ICCV, 2011.
- M.A. Fischler, R.C. Bolles, "Random sample consensus", Communications of the ACM, 1981.
- P. Bouthemy, "A maximum likelihood framework for determining moving edges", IEEE Transactions on Pattern Analysis and Machine Intelligence, 1989.
- S. Baker, I. Matthews, "Lucas-Kanade 20 years on: a unifying framework", International Journal of Computer Vision, 2004.
- D. DeMenthon, L. Davis, "Model-based object pose in 25 lines of code", International Journal of Computer Vision, 1995.
- E. Marchand, F. Chaumette, "Virtual visual servoing: a framework for real-time augmented reality", Eurographics, 2002.
- F. Chaumette, S. Hutchinson, "Visual servo control, Part I: Basic approaches", IEEE Robotics & Automation Magazine, 2006.
- E. Marchand, F. Spindler, F. Chaumette, "ViSP for visual servoing: a generic software platform with a wide class of robot control skills", IEEE Robotics & Automation Magazine, 2005.
- A. Petit, E. Marchand, K. Kanani, "Combining complementary edge, point and color cues in model-based tracking for highly dynamic scenes", IEEE ICRA, 2014.
- R. Hanek, M. Beetz, "The Contracting Curve Density algorithm: fitting parametric curve models to images using local self-adapting separation criteria", International Journal of Computer Vision, 2004.
