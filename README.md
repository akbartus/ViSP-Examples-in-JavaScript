# ViSP JavaScript Examples

Thirteen browser demos of [ViSP](https://visp.inria.fr)'s tracking and visual-servoing methods: plain HTML and JavaScript, with ViSP compiled to WebAssembly.

> [!NOTE]
> These examples are for learning: they show how ViSP's tracking and visual-servoing methods work. This is an unofficial port; ViSP is developed by Inria. Before reusing anything, check the licences of the code, models and media in [CREDITS.md](CREDITS.md).

## Live demos

https://akbartus.github.io/ViSP-Examples-in-JavaScript/

Every demo has a full page and a minimal barebones version (`index.barebones.html`), and every demo can use your webcam as well as its built-in sample data.

## Showcase

### Model-based 3D tracking

<table>
<tr>
<td align="center"><a href="cross_tracking/index.html"><img src="thumbs/cross_tracking__index.jpg" width="260" alt="Markerless 3D model-based tracking"><br>Markerless 3D model-based tracking</a></td>
<td align="center"><a href="stereo_tracking/index.html"><img src="thumbs/stereo_tracking__index.jpg" width="260" alt="Stereo tracking"><br>Stereo tracking</a></td>
<td align="center"><a href="rbt_tracking/index.html"><img src="thumbs/rbt_tracking__index.jpg" width="260" alt="Render-based tracking"><br>Render-based tracking (RBT)</a></td>
</tr>
<tr>
<td align="center"><a href="castle_tracking/index.html"><img src="thumbs/castle_tracking__index.jpg" width="260" alt="Castle tracking"><br>Castle tracking (RGB-D)</a></td>
<td align="center"><a href="car_rgbd_tracking/index.html"><img src="thumbs/car_rgbd_tracking__index.jpg" width="260" alt="Toy car tracking"><br>Toy car tracking (RGB-D, rendered)</a></td>
<td align="center"><a href="brick_square_tracking/index.html"><img src="thumbs/brick_square_tracking__index.jpg" width="260" alt="Toy-brick square tracking"><br>Toy-brick square tracking</a></td>
</tr>
<tr>
<td align="center"><a href="box_tracking/index.html"><img src="thumbs/box_tracking__index.jpg" width="260" alt="Box tracking with automatic start"><br>Box tracking with automatic start</a></td>
</tr>
</table>

### 2D tracking

<table>
<tr>
<td align="center"><a href="moving_edges_line/index.html"><img src="thumbs/moving_edges_line__index.jpg" width="260" alt="Moving-edges line tracking"><br>Moving-edges line tracking</a></td>
<td align="center"><a href="moving_edges_ellipse/index.html"><img src="thumbs/moving_edges_ellipse__index.jpg" width="260" alt="Moving-edges ellipse tracking"><br>Moving-edges ellipse tracking</a></td>
<td align="center"><a href="blob_tracking/index.html"><img src="thumbs/blob_tracking__index.jpg" width="260" alt="Blob tracking"><br>Blob tracking</a></td>
</tr>
<tr>
<td align="center"><a href="template_tracking/index.html"><img src="thumbs/template_tracking__index.jpg" width="260" alt="Template tracking"><br>Template tracking</a></td>
<td></td>
<td></td>
</tr>
</table>

### Pose estimation and visual servoing

<table>
<tr>
<td align="center"><a href="pose_from_points/index.html"><img src="thumbs/pose_from_points__index.jpg" width="260" alt="Pose from points"><br>Pose from points</a></td>
<td align="center"><a href="visual_servoing/index.html"><img src="thumbs/visual_servoing__index.jpg" width="260" alt="Visual servoing simulator"><br>Visual servoing simulator</a></td>
<td></td>
</tr>
</table>

Printable targets for the webcam mode:

- Box tracking: [printable_box.pdf](data/box/printable_box.pdf)
- Blob tracking: [printable_dots.pdf](data/blob/printable_dots.pdf)
- Template tracking: [printable_poster.pdf](data/tt/printable_poster.pdf)
- Pose from points and visual servoing: [printable_target.pdf](data/pose/printable_target.pdf)

## How it works

- ViSP's C++ code runs as WebAssembly: `wasm/visp_mbt.js` (about 4 MB) for most demos and `wasm/visp_rbt.js` (about 1.4 MB) for the render-based tracker, whose renders are drawn with WebGL2.
- Each page loads that file and calls it from plain JavaScript.
- Small JavaScript helpers (camera model, maths, CAD model, drawing) are in `visp/`.
- Sample data (rendered video sequences, models, the castle sequence) is in `data/`.
- There is no build step: the pages run as they are.

## Licence

This project is GPL-3.0-or-later (see [LICENSE](LICENSE)). ViSP is GPL-2.0-or-later (Inria). Third-party licence texts are in [wasm/licenses/](wasm/licenses/); details are in [CREDITS.md](CREDITS.md).
