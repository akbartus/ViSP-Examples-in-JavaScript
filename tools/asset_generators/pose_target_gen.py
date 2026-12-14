#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Writes the printable 4-dot target used by the camera modes of pose_from_points and visual_servoing:
#   data/pose/printable_target.pdf  (A4, print at 100 % / "actual size")
#   data/pose/target.json           (3D coordinates of the dot centres, metres, object frame)
# Object frame: origin at the centre of the square, x to the right, y down the page, z into the paper.
# Dot 1 (top left) is larger than the others, so the dots can be numbered: 1 = large one, then clockwise.
# Plain Python, no dependencies.  Usage: python3 tools/asset_generators/pose_target_gen.py
import json, os

HALF = 60.0                      # mm, half side of the dot square (centres 120 mm apart)
D_BIG, D_SMALL = 30.0, 20.0      # dot diameters, mm
PT = 72 / 25.4                   # points per mm
PW, PH = 595.28, 841.89          # A4 in points
CX, CY = PW / 2, PH / 2 + 20     # page position of the square centre (points)
OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'pose')

dots = [(-HALF, -HALF, D_BIG), (HALF, -HALF, D_SMALL), (HALF, HALF, D_SMALL), (-HALF, HALF, D_SMALL)]

def circle(x, y, r):             # PDF path of a filled circle (4 Bezier arcs), page coordinates in points
    k = 0.5523 * r
    return (f'{x + r:.2f} {y:.2f} m {x + r:.2f} {y + k:.2f} {x + k:.2f} {y + r:.2f} {x:.2f} {y + r:.2f} c '
            f'{x - k:.2f} {y + r:.2f} {x - r:.2f} {y + k:.2f} {x - r:.2f} {y:.2f} c '
            f'{x - r:.2f} {y - k:.2f} {x - k:.2f} {y - r:.2f} {x:.2f} {y - r:.2f} c '
            f'{x + k:.2f} {y - r:.2f} {x + r:.2f} {y - k:.2f} {x + r:.2f} {y:.2f} c f\n')

def text(x, y, size, s):
    s = s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    return f'BT /F1 {size} Tf {x:.2f} {y:.2f} Td ({s}) Tj ET\n'

c = '0 g\n'
for (mx, my, d) in dots:        # mm (y down) -> PDF points (y up)
    c += circle(CX + mx * PT, CY - my * PT, d / 2 * PT)
c += '0.6 g\n'
for i, (mx, my, d) in enumerate(dots):
    c += text(CX + mx * PT - 3, CY - my * PT - (d / 2 + 7) * PT, 10, str(i + 1))
c += '0 g\n'
c += text(56, PH - 60, 16, 'ViSP JavaScript - 4-dot target (pose from points, visual servoing)')
c += text(56, PH - 80, 10, 'Print at 100 % ("actual size", no "fit to page"). The bar below must measure 10 cm.')
c += text(56, PH - 94, 10, 'Dot centres form a 12 cm square. Keep the page flat and the whole target in view.')
y0 = 90
c += f'0 g 2 w {56:.2f} {y0:.2f} m {56 + 100 * PT:.2f} {y0:.2f} l S\n'
for t in (0, 50, 100):
    c += f'{56 + t * PT:.2f} {y0 - 6:.2f} m {56 + t * PT:.2f} {y0 + 6:.2f} l S\n'
c += text(56, y0 - 22, 10, '10 cm')

objs = ['<< /Type /Catalog /Pages 2 0 R >>',
        '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PW} {PH}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>',
        f'<< /Length {len(c.encode())} >>\nstream\n{c}endstream',
        '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
pdf, offs = b'%PDF-1.4\n', []
for i, o in enumerate(objs):
    offs.append(len(pdf))
    pdf += f'{i + 1} 0 obj\n{o}\nendobj\n'.encode()
xref = len(pdf)
pdf += f'xref\n0 {len(objs) + 1}\n0000000000 65535 f \n'.encode()
pdf += ''.join(f'{o:010d} 00000 n \n' for o in offs).encode()
pdf += f'trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, 'printable_target.pdf'), 'wb').write(pdf)
json.dump({
    'description': '4-dot target printed from printable_target.pdf at 100 %. Object frame: origin at the square centre, '
                   'x right, y down the page, z into the paper. Dot 1 is the large one; the others follow clockwise.',
    'units': 'm',
    'points': [[mx / 1000, my / 1000, 0] for (mx, my, _) in dots],
    'diameters': [d / 1000 for (_, _, d) in dots],
}, open(os.path.join(OUT, 'target.json'), 'w'), indent=2)
print('wrote', OUT)
