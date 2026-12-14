# Dot card (rendered test sequence)

A white paper card with five black dots lying on a wooden desk, filmed by a hand-held-like camera (8 s, tilt up to about 30°, roll, distance 30–42 cm, light paper grain, soft shadow under the card, motion blur, sensor noise). Everything here was made by this repository's script `tools/asset_generators/blob_tt_gen.py` (Python 3 standard library + ffmpeg): own paper, ink and procedural wood, own software renderer. No third-party images or textures are used.

**Licence:** GPL-3.0-or-later, as part of this repository. **Credits:** none needed (procedural content only).

## Contents

| file | what |
| --- | --- |
| `video.mp4` | 240 frames, 640x480, 30 fps, 8 s, H.264 (yuv420p, CRF 20) |
| `frames/0000.jpg` … `0239.jpg` | the same frames as JPEG (frame-exact access, used by the demo) |
| `first_frame.jpg` | frame 0 at higher JPEG quality |
| `manifest.json` | intrinsics, frame count, the five dots (object coordinates, diameter, `seed` = centre in frame 0 in pixels), `learn_dot`, `init_cMo` |
| `gt_poses.json` | true `cMo` (4x4, row-major, metres) of every frame, at mid-exposure |
| `printable_dots.pdf` | the same card at true size on A4, with a 100 mm scale bar, for the live camera mode |

## Geometry and conventions

- Card 130 x 150 mm. Object frame: origin at the card centre, x right, y down the card, z into the desk.
- Dots A (-40, -50), B (40, -50), C (40, 30), D (-40, 30) mm: 20 mm diameter, on an 80 mm square. Dot E (0, 58) mm: 10 mm, marks the bottom side. `seed` positions are the projected dot centres in frame 0.
- Camera: pinhole without distortion, fx = fy = 600, cx = 320, cy = 240; pixel (j, i) has its centre at u = j, v = i (ViSP convention).
- Each frame is rendered at 1280x960 (four shutter times per 2x2 block, i.e. motion blur), averaged down by ffmpeg, then given a slight lighting change, vignetting, Gaussian blur (σ 0.55 px), noise and JPEG/H.264 compression.

## Tracking check

With `wasm/visp_mbt.js`, `DotBlob` (vpDot2) seeded at the five `seed` positions tracks all 240 frames without a failure; centres of gravity stay within 0.35 px of the projected true centres, and `Pose` (Dementhon + Lagrange + virtual visual servoing) from the five dots stays within 0.4 mm of `gt_poses.json`. `searchDotsInArea` with a blob learned on dot A finds A–D (E differs in size).
