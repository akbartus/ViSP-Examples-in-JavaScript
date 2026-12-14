# Toy car stereo (rendered test sequence)

A synthetic stereo sequence with exact ground truth for stereo model-based tracking: the generic toy car of `data/car` (red boxy body, cream hatchback cabin with dark windows, four round wheels; no brand, no text, no licence plate) on a light wooden table, filmed by two cameras on a hand-held bar that moves around it at about 35–45 cm, from the front-right to the left side. Every frame has a left and a right colour image and the true pose. Everything here was made by this repository: own geometry, own software renderer, procedural paint and wood grain. No third-party images, textures or models are used.

**Licence:** GPL-3.0-or-later, as part of this repository. **Texture credits:** none needed; the wood tabletop is procedural.

## Contents

| file | what |
| --- | --- |
| `left/0000.jpg` … `0199.jpg` | 200 left frames, 640x480, 8-bit sRGB JPEG |
| `right/0000.jpg` … `0199.jpg` | 200 right frames, 640x480, taken at the same instants |
| `video_side_by_side.mp4` | left and right side by side (1280x480, 30 fps, H.264; preview only, the demo uses the JPEGs) |
| `gt_poses.json` | left-camera pose `c1Mo` (4x4, row-major, metres) of every frame; object frame = CAO model frame |
| `manifest.json` | intrinsics of both cameras, `c2Mc1`, baseline, `init_cMo` (= ground truth of frame 0), file names |
| `model/car_left.xml`, `model/car_right.xml` | tracker settings of each camera: moving-edge, KLT and face-visibility settings of ViSP's stereo tutorial (`teabox_left.xml` / `teabox_right.xml`), camera intrinsics of this sequence |

The CAD model is the one of the RGB-D toy car sequence, `../car/model/car.cao` (+ `car_parts/wheel.cao`): the same object, not copied.

## Geometry and conventions

- Stereo rig: the two cameras sit on a bar, 10 cm apart (baseline), each turned by atan(5/40) ≈ 7.1° towards a point 40 cm in front of the middle of the bar (a slight toe-in so that the car is near the centre of both images). The bar is hand-held: it moves around the car with slow changes of height and distance, small wobble and up to about 7° of roll.
- `c2Mc1` maps left-camera points to right-camera points, X_right = c2Mc1 · X_left (ViSP's `cRightMcLeft`); right-camera pose c2Mo = c2Mc1 · c1Mo.
- Left camera: pinhole without distortion, fx = fy = 600, cx = 320, cy = 240. Right camera: fx = fy = 610, cx = 316, cy = 244 (slightly different on purpose, like two real cameras). Pixel (j, i) has its centre at u = j, v = i (ViSP convention).
- Object frame: origin on the table under the centre of the car, x towards the front, y to the left, z up (as in `data/car`).
- The camera look (Gaussian blur σ 0.6 px, vignetting, sensor noise, JPEG) is added after rendering; it does not move edges, so `gt_poses.json` and `c2Mc1` are exact for the rendered geometry. The images of both cameras are perfectly synchronised and the calibration is exact; with a real rig, calibration and synchronisation errors come on top.
- No depth images: the second camera is the only extra cue.
