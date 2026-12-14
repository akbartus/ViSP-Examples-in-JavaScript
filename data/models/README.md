# Example models: a rubber duck and a sitting rabbit

Two small, smooth example objects for the tracking demos (model picker of `rbt_tracking/` and `cross_tracking/`), made for this repository. They are not copies or remeshes of any existing model: each shape is a handful of ellipsoids (body, head, beak, wings, tail; body, haunches, paws, head, ears, tail) blended into one smooth surface with a signed distance function, meshed with our own surface-nets code, projected onto the surface and simplified with our own quadric edge-collapse code. Colours are assigned per triangle from the part it belongs to. No third-party models, scans, textures or meshing libraries are used.

**Licence:** GPL-3.0-or-later, as part of this repository (own work). **Credits:** none needed.

| file | what |
| --- | --- |
| `duck.obj`, `duck.mtl` | cartoon rubber duck, 9.5 × 6.5 × 7.5 cm (length × width × height); 3,002 vertices, 6,000 triangles; materials body (yellow), beak (orange), eye (black) |
| `rabbit.obj`, `rabbit.mtl` | sitting rabbit, 8.4 × 5.5 × 9.6 cm (length × width × height, ears included); 3,002 vertices, 6,000 triangles; materials body (light grey), white (muzzle, tail), inner (pink, inside of the ears), eye, nose |

## Conventions

- Units: metres. OBJ convention **Y up**; the front of the animal points to **+X**; the origin is on the ground under the centre of the bounding box. The demos turn it to their object frame (z up, x forward, y left).
- Both meshes are closed and watertight (every edge shared by exactly two triangles, consistent outward winding, Euler characteristic 2), so they render correctly from every side.
- Colours are plain `Kd` values in the `.mtl` (no textures).

They are smooth on purpose: they show where ViSP's render-based tracker (which follows the outline of the rendered mesh) works and where the classic edge tracker (which needs straight, sharp edges) does not.
