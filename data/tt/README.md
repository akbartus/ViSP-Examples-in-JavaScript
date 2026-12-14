# Landscape postcard (rendered test sequence)

A procedural landscape postcard (sky, clouds, sun, mountains, lake, fir trees, white border) lying on a wooden desk, filmed by a hand-held-like camera with strong perspective changes (tilt up to about 30°) and a lighting change (the scene dims by up to about 16 % and a brightness gradient sweeps left and right). Everything here was made by this repository's script `tools/asset_generators/blob_tt_gen.py` (Python 3 standard library + ffmpeg): the picture, the paper and the wood are procedural, rendered by our own code. No third-party images, paintings or textures are used.

**Licence:** GPL-3.0-or-later, as part of this repository. **Credits:** none needed (procedural content only).

## Contents

| file | what |
| --- | --- |
| `video.mp4` | 240 frames, 640x480, 30 fps, 8 s, H.264 (yuv420p, CRF 20) |
| `frames/0000.jpg` … `0239.jpg` | the same frames as JPEG (frame-exact access, used by the demo) |
| `first_frame.jpg` | frame 0 at higher JPEG quality |
| `manifest.json` | intrinsics, frame count, postcard corners in frame 0 (the default template: the demo tracks the whole card), an alternative inner template `patch.rect` = [u0, v0, u1, v1] (frame-0 pixels) and the same rectangle as two triangles (`patch.triangles`) |
| `gt_homographies.json` | true homography (3x3 row-major) frame-0 pixel -> frame-k pixel for every frame, at mid-exposure |
| `printable_poster.pdf` | the postcard picture on an A4 landscape page, for the live camera mode (any print size works) |

## Conventions

- Postcard 160 x 110 mm with a 4 mm white border, lying flat, so every frame is the desk seen through a homography.
- Camera: pinhole without distortion, fx = fy = 600, cx = 320, cy = 240; pixel (j, i) has its centre at u = j, v = i (ViSP convention).
- Rendering as for `data/blob`: 2x supersampling with four shutter times (motion blur), Gaussian blur σ 0.55 px, noise, JPEG/H.264.

## Tracking check

With `wasm/visp_mbt.js`, `TemplateTracker` on `patch.triangles` (sampling 2x2, 2 pyramid levels down to full resolution): SSD inverse compositional and SSD forward compositional follow all 240 frames, with corner errors under 1 px when the light is unchanged and up to about 5 px while the lighting gradient is strongest; ZNCC inverse compositional, which is insensitive to brightness changes, stays within about 1.5 px. An affine warp cannot follow the perspective and is off by up to about 30 px.
