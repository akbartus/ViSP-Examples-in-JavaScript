# Printed box (rendered test sequence + printable box)

A synthetic sequence with exact ground truth for keypoint detection + model-based tracking: a closed box of 0.165 x 0.068 x 0.080 m (the size of ViSP's teabox) stands on a wooden table. Its five visible faces are printed with abstract artwork (rectangle mosaic, scattered shapes, block patterns, rows of pseudo-glyphs, a star emblem), rich in corners for ORB keypoints. A hand-held-like camera moves around it for 10 s; at about 5.1–7.3 s it swings away so that the box is completely out of the image in frames 173–190 (see `manifest.json`, `box_out_of_view`), then comes back, so re-detection can be tested.

Everything here was made by this repository's script `tools/asset_generators/box_gen.py` (Python 3 standard library + ffmpeg): own geometry, own software renderer, procedural table and procedural artwork. No third-party images, textures, models, text, brands or logos are used.

**Licence:** GPL-3.0-or-later, as part of this repository. **Media credits:** none needed (all procedural: wooden table from `brick_square_gen.py`, seed 7; face artwork seeds 101, 118, 135, 152, 169).

## Contents

| file | what |
| --- | --- |
| `video.mp4` | 300 frames, 640x480, 30 fps, 10 s, H.264 (yuv420p, CRF 23) |
| `frames/0000.jpg` … `0299.jpg` | the same frames as JPEG (decode-free access to single frames) |
| `reference/ref_0.jpg` … `ref_4.jpg` | five extra views for keypoint learning (not frames of the sequence); their poses are in `manifest.json` (`reference[k].cMo`) |
| `gt_poses.json` | `cMo` (4x4, row-major, metres) of every frame; object frame = CAO model frame |
| `manifest.json` | intrinsics, frame count, fps, reference views and poses, out-of-view frames, file names |
| `model/box.cao` | the box: 8 points, 6 four-point faces (outward normals) |
| `model/box.xml` | tracker settings (moving edges + KLT, camera, face visibility) |
| `model/box.init` | 4 points for a click initialisation (not used by the demo, which starts by detection) |
| `printable_box.pdf` | the same artwork at true size on two A4 pages (content also fits Letter): cut, fold and glue lines, glue tabs, 100 mm scale bar. Print at 100 % on thick paper or card to build a real box for the live-camera mode. |

## Geometry and conventions

- Object frame: origin at the centre of the bottom face (on the table), x along the 0.165 m side, y along the 0.068 m side, z up. Front = the y = −0.034 face (mosaic), back = y = +0.034 (shapes), left = x = −0.0825 (blocks + glyphs), right = x = +0.0825 (shapes + blocks), top = z = 0.08 (glyphs + emblem).
- Camera: pinhole without distortion, fx = fy = 600, cx = 320, cy = 240; pixel (j, i) has its centre at u = j, v = i (ViSP convention).
- Reference views: azimuth −140°, −85°, −30°, 25°, 80° around the box, elevation 40–46°, 0.34 m from the box centre; each sees the top and two sides.
- The camera look (Gaussian blur σ 0.6 px, vignetting, sensor noise, JPEG/H.264) is added after rendering; it does not move edges, so `gt_poses.json` is exact for the rendered geometry.

## Check

`node wasm/test_box.mjs` learns ORB keypoints from the five reference views (`KeypointDetector`), detects the box in frame 0 with no initial pose, tracks it with edges + KLT, declares it lost when ViSP's projection error exceeds 30°, detects again, and compares with `gt_poses.json`. Expected: detection at frame 0, loss during the swing away, re-detection within 20 frames of the box coming back, mean position error about 1 mm.
