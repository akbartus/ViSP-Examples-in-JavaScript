# Cross-shaped block (rendered test sequence)

A synthetic sequence with exact ground truth for markerless model-based tracking with moving edges: a plain, light wooden cross-shaped block (subtle procedural grain, low contrast) lies on a dark wooden desk among everyday clutter (a book, a cardboard box, a phone, a mug, a pen, a notepad), filmed by a hand-held-like camera at 22–40 cm that circles the block with strong perspective changes and two quick hand jerks (up to about 10 px per frame, with motion blur). It is the same kind of object as the one tracked in ViSP's model-based tracking example (8 x 8 cm, 19 mm thick). Everything here was made by this repository: own geometry, own ray tracer, procedural wood and clutter. No third-party images, textures or models are used.

**Licence:** GPL-3.0-or-later, as part of this repository. **Credits:** none needed (procedural content only).

## Contents

| file | what |
| --- | --- |
| `video.mp4` | 240 frames, 640x480, 30 fps, 8 s, H.264 (yuv420p, CRF 18) |
| `frames/0000.jpg` … `0239.jpg` | the same frames as JPEG (frame-exact access, used by the demo) |
| `gt_poses.json` | `cMo` (4x4, row-major, metres) of every frame at mid-exposure; object frame = CAO model frame |
| `manifest.json` | intrinsics, frame count, fps, `init_cMo` (= ground truth of frame 0), file names, object size |
| `model/cross.cao` | the block: 40 points, a 20-corner top and bottom face and 20 side faces (outward normals) |
| `model/cross.xml` | tracker settings (moving edges, KLT, face visibility, clipping), the values of ViSP's `tutorial-mb-generic-tracker-full.cpp` |
| `model/cross.init` | the 4 outer corners of the top face, for a click initialisation |
| `cross_template.pdf` | A4 template of the top face at true size (80 x 80 mm) with the click order, to make a real block for the live camera mode |

## Geometry and conventions

- Outline (metres, counter-clockwise seen from above): an 8 x 8 cm square with a notch 2 cm wide and 1.5 cm deep in the middle of each side; 20 corners from (-0.04, -0.04) to (-0.04, -0.01), see `model/cross.cao`. Thickness 0.019 m.
- Object frame: origin at the centre of the block, x and y along the sides, z up; the block spans z = -0.0095 … +0.0095 m and the desk is the plane z = -0.0095 m.
- Camera: pinhole without distortion, fx = fy = 600, cx = 320, cy = 240; pixel (j, i) has its centre at u = j, v = i (ViSP convention). Camera frame x right, y down, z forward; `X_c = cMo · X_o`.
- Block surface: light wood albedo with procedural grain (rings, fibres, a soft figure and pores), contrast about ±10 %.
- Rendering: 3x3 supersampling, each sub-sample at its own time within a half-frame shutter (motion blur), soft shadows from an area light; then Gaussian blur σ 0.6 px, vignetting, sensor noise and JPEG/H.264. The ground-truth pose is the pose at the middle of the exposure.

## Tracking check

With `wasm/visp_mbt.js` in a browser, from the frame-0 ground truth, settings of `model/cross.xml`, scan-line visibility on, all 240 frames (mean / worst):

| tracker | position (mm) | rotation (°) |
| --- | --- | --- |
| moving edges | 0.6 / 3.6 | 0.5 / 1.7 |
| KLT | 2.6 / 7.6 | 1.7 / 4.4 |
| edges + KLT | 0.6 / 2.3 | 0.5 / 1.4 |

The grain is faint, so the edges dominate; KLT alone follows the whole sequence but drifts by up to about 7 mm during the fast motion (frames 120–140).
