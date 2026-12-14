#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the sample videos of the blob tracking and template tracking demos.

blob: a white paper card with five black dots (four on a 80 mm square + one small dot) lying on a wooden
      desk, filmed by a hand-held-like camera.
tt:   a procedural landscape postcard lying on the same desk, filmed with strong perspective changes and a
      lighting change (global dimming + a moving brightness gradient).

Everything is our own procedural content (paper, ink, wood, landscape); no third-party images.

Usage:
    python3 -I tools/asset_generators/blob_tt_gen.py [blob|tt|both] [--frames 240] [--fps 30] [--workers N]
                                                     [--preview DIR]

Python 3 standard library + the ffmpeg command line tool. No numpy. The scene is a plane (desk, card and
postcard are flat), so each frame is the desk texture seen through a homography; it is rendered at twice
the output size (each 2x2 block uses four shutter times: motion blur) and ffmpeg averages it down to
640x480 and adds lighting change, lens blur, sensor noise and JPEG/H.264 compression.

Outputs in data/blob and data/tt: frames/NNNN.jpg, video.mp4 (H.264), first_frame.jpg, manifest.json (seeds / default
patch), gt_poses.json (blob) or gt_homographies.json (tt), printable_dots.pdf (blob) or printable_poster.pdf (tt).

Conventions (as in ViSP): pinhole camera without distortion, fx = fy = 600, cx = 320, cy = 240; pixel (j, i)
has its centre at u = j, v = i. World/object frame: origin at the centre of the card (postcard), x right,
y down along the card, z into the desk; units in JSON are metres (poses) and pixels (image points).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import sys
import time
from array import array

W, H = 640, 480
W2, H2 = 2 * W, 2 * H
FX = FY = 600.0
CX, CY = 320.0, 240.0
SHUTTER = 0.5                       # fraction of the frame interval the shutter is open (motion blur)

# desk raster (world mm), shared by both scenes
DESK_X0, DESK_Y0, DESK_W, DESK_H, DESK_RES = -450.0, -360.0, 900.0, 720.0, 2.5   # px per mm

# blob card (mm), dots: id, centre (x, y), diameter
CARD_W, CARD_H, CARD_RES = 130.0, 150.0, 8.0
DOTS = [("A", -40.0, -50.0, 20.0), ("B", 40.0, -50.0, 20.0), ("C", 40.0, 30.0, 20.0), ("D", -40.0, 30.0, 20.0),
        ("E", 0.0, 58.0, 10.0)]
CARD_Y0 = -70.0                     # card spans x in [-65, 65], y in [-70, 80]

# postcard (mm)
POST_W, POST_H, POST_RES, POST_BORDER = 160.0, 110.0, 6.0, 4.0

G = {}                              # read-only state shared with the forked workers


# ---- noise ---------------------------------------------------------------------------------------
def make_lattice(seed, n=256):
    rnd = random.Random(seed)
    return [rnd.random() for _ in range(n * n)], n


def vnoise(L, x, y):
    lat, n = L
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    i0, j0 = ix % n, iy % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    a = lat[j0 * n + i0] + (lat[j0 * n + i1] - lat[j0 * n + i0]) * fx
    b = lat[j1 * n + i0] + (lat[j1 * n + i1] - lat[j1 * n + i0]) * fx
    return a + (b - a) * fy


def fbm(L, x, y, oct=4):
    s, a, f, tot = 0.0, 1.0, 1.0, 0.0
    for k in range(oct):
        s += a * vnoise(L, x * f + 17.3 * k, y * f + 9.1 * k)
        tot += a
        a *= 0.5
        f *= 2.03
    return s / tot


def pack(r, g, b):
    c = lambda v: 0 if v < 0 else 255 if v > 255 else int(v + 0.5)
    return c(r) | (c(g) << 8) | (c(b) << 16)          # little-endian uint32 = bytes r, g, b, 0 (rgb0)


def smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


# ---- textures (each row band computed by a worker; values are packed rgb0 ints) ----------------------
def desk_rows(args):
    j0, j1, scene = args
    Lw, Lt = G["lat_w"], G["lat_t"]
    nx = int(DESK_W * DESK_RES)
    out = []
    shadow_rect = G["shadow_rect"]
    for j in range(j0, j1):
        y = DESK_Y0 + (j + 0.5) / DESK_RES
        for i in range(nx):
            x = DESK_X0 + (i + 0.5) / DESK_RES
            warp = 9.0 * fbm(Lw, x / 70.0, y / 22.0, 3)
            r = (y + warp) / 7.5
            r -= math.floor(r)
            ring = r ** 5
            tone = 0.92 + 0.16 * vnoise(Lt, x / 30.0, y / 9.0) + 0.05 * vnoise(Lt, x / 2.0 + 50, y / 0.6)
            f = tone * (1.0 - 0.25 * ring)
            if shadow_rect:                                   # soft shadow of the card/postcard, offset +x +y
                x0, y0, x1, y1 = shadow_rect
                dx = max(x0 - x, 0.0, x - x1)
                dy = max(y0 - y, 0.0, y - y1)
                d = math.hypot(dx, dy)
                f *= 1.0 - 0.38 * (1.0 - smoothstep(0.0, 5.0, d))
            out.append(pack(150 * f, 98 * f, 58 * f))
    return out


def card_rows(args):
    j0, j1 = args
    Lp = G["lat_p"]
    nx = int(CARD_W * CARD_RES)
    out = []
    for j in range(j0, j1):
        y = CARD_Y0 + (j + 0.5) / CARD_RES
        for i in range(nx):
            x = -CARD_W / 2 + (i + 0.5) / CARD_RES
            paper = 226 + 10 * (vnoise(Lp, x / 0.35, y / 0.35) - 0.5) + 6 * (vnoise(Lp, x / 3.0 + 40, y / 1.2) - 0.5)
            ink = 0.0
            for _, dx, dy, dia in DOTS:
                d = math.hypot(x - dx, y - dy) - dia / 2
                if d < 0.2:
                    ink = max(ink, 1.0 - smoothstep(-0.15, 0.15, d))
            # slightly uneven ink, slightly warm paper
            inkv = 24 + 10 * vnoise(Lp, x / 0.8 + 90, y / 0.8)
            v = paper + (inkv - paper) * ink
            out.append(pack(v * 1.0, v * 0.985, v * 0.95))
    return out


def post_rows(args):
    """Procedural landscape postcard: sky with clouds and sun, two mountain ridges, lake with ripples,
    shore with fir trees, white border."""
    j0, j1 = args
    Lc, Lm = G["lat_c"], G["lat_m"]
    trees = G["trees"]
    nx = int(POST_W * POST_RES)
    ny = int(POST_H * POST_RES)
    b = POST_BORDER
    iw, ih = POST_W - 2 * b, POST_H - 2 * b
    out = []
    for j in range(j0, j1):
        ym = (j + 0.5) / POST_RES
        for i in range(nx):
            xm = (i + 0.5) / POST_RES
            if xm < b or xm > POST_W - b or ym < b or ym > POST_H - b:
                g = 238 + 6 * (vnoise(Lc, xm / 0.4, ym / 0.4) - 0.5)
                out.append(pack(g, g * 0.99, g * 0.96))
                continue
            u, v = (xm - b) / iw, (ym - b) / ih
            horizon = 0.60
            lake = v > horizon
            vs = 2 * horizon - v if lake else v          # mirror for the reflection
            # sky
            t = vs / horizon
            r, g, bl = 40 + 200 * t, 80 + 110 * t, 170 - 30 * t
            sd = math.hypot((u - 0.72) * 1.45, vs - 0.30)
            glow = math.exp(-sd * 9.0)
            r, g, bl = r + 120 * glow, g + 90 * glow, bl + 20 * glow
            if sd < 0.07:
                r, g, bl = 255, 236, 170
            cl = fbm(Lc, u * 7.0, vs * 14.0, 5)
            c = smoothstep(0.52, 0.72, cl) * (1.0 - smoothstep(0.35, 0.55, t))
            r, g, bl = r + (245 - r) * c, g + (240 - g) * c, bl + (235 - bl) * c
            # mountains (far ridge, near ridge)
            h1 = 0.30 + 0.16 * fbm(Lm, u * 3.0, 1.5, 4)
            h2 = 0.44 + 0.10 * fbm(Lm, u * 5.0 + 20.0, 7.5, 4)
            if vs > h1:
                sh = fbm(Lm, u * 18.0, vs * 18.0, 3)
                k = 0.75 + 0.5 * sh
                snow = smoothstep(0.02, 0.0, vs - h1 - 0.03 * sh) * 0.8
                r, g, bl = (95 * k) * (1 - snow) + 240 * snow, (105 * k) * (1 - snow) + 240 * snow, (140 * k) * (1 - snow) + 248 * snow
            if vs > h2:
                sh = fbm(Lm, u * 30.0 + 5.0, vs * 30.0, 3)
                k = 0.7 + 0.6 * sh
                r, g, bl = 45 * k, 85 * k, 60 * k
            if lake:
                rip = 0.5 + 0.5 * math.sin(v * 420.0 + 6.0 * fbm(Lc, u * 30.0, v * 60.0, 2))
                d = 0.62 + 0.18 * rip
                r, g, bl = r * d * 0.9, g * d * 0.95, bl * d + 18
            if v > 0.86 + 0.03 * math.sin(u * 17.0) + 0.02 * fbm(Lm, u * 25.0, 3.3, 2):
                gr = fbm(Lm, u * 120.0, v * 60.0, 2)
                r, g, bl = 50 + 40 * gr, 80 + 50 * gr, 30 + 15 * gr
            for tu, tb, th, tw in trees:                    # fir trees: stacked triangles
                if tb - th < v < tb and abs(u - tu) < tw:
                    q = (tb - v) / th                        # 0 at the base, 1 at the top
                    if q < 0.12:
                        if abs(u - tu) < tw * 0.12:
                            r, g, bl = 70, 45, 25
                    else:
                        lev = (q * 3.0) % 1.0
                        half = tw * (1.0 - q) * (0.55 + 0.45 * (1.0 - lev))
                        if abs(u - tu) < half:
                            sh = 0.8 + 0.4 * vnoise(Lm, u * 300.0, v * 300.0)
                            r, g, bl = 20 * sh, 60 * sh, 35 * sh
            out.append(pack(r, g, bl))
    return out


def build_raster(fn, ny, workers, extra=()):
    band = max(1, ny // (workers * 4))
    jobs = [(j, min(ny, j + band)) + tuple(extra) for j in range(0, ny, band)]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(fn, jobs)
    out = []
    for p in parts:
        out.extend(p)
    return out


# ---- camera ----------------------------------------------------------------------------------------
def rot(ax, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if ax == "x":
        return [[1, 0, 0], [0, c, -s], [0, s, c]]
    if ax == "y":
        return [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def sines(t, terms):
    return sum(a * math.sin(2 * math.pi * t / p + ph) for a, p, ph in terms)


def camera_pose(scene, t):
    """cMw (R 3x3, t mm) of the hand-held camera at time t (s)."""
    if scene == "blob":
        al = sines(t, [(16, 7.0, 0.3), (6, 2.9, 0.0), (0.25, 0.19, 0.0)])
        be = sines(t, [(18, 5.5, 1.2), (5, 2.3, 0.5), (0.25, 0.23, 1.0)])
        ga = sines(t, [(24, 9.0, 0.0), (7, 3.7, 0.8), (0.2, 0.17, 2.0)])
        d = 360 + sines(t, [(55, 6.0, 2.0), (12, 2.1, 0.0)])
        tx = sines(t, [(10, 4.4, 0.0), (3, 1.3, 0.0)])
        ty = 5 + sines(t, [(10, 5.1, 1.0), (3, 1.1, 0.4)])
    else:
        al = sines(t, [(22, 7.5, 0.0), (5, 2.7, 0.5), (0.2, 0.21, 0.0)])
        be = sines(t, [(26, 6.0, 0.0), (6, 2.5, 1.5), (0.2, 0.19, 1.0)])
        ga = sines(t, [(14, 9.5, 0.0), (5, 3.3, 1.0), (0.2, 0.15, 0.0)])
        d = 300 + sines(t, [(40, 7.0, 1.4), (8, 2.2, 0.0)])
        tx = sines(t, [(12, 5.0, 0.5), (3, 1.4, 0.0)])
        ty = sines(t, [(8, 4.2, 1.0), (3, 1.2, 0.4)])
    wRc = mm(mm(rot("y", be), rot("x", al)), rot("z", ga))
    axis = [wRc[0][2], wRc[1][2], wRc[2][2]]
    C = [tx - d * axis[0], ty - d * axis[1], 0.0 - d * axis[2]]
    R = [[wRc[j][i] for j in range(3)] for i in range(3)]        # cRw = wRc^T
    tt = [-sum(R[i][k] * C[k] for k in range(3)) for i in range(3)]
    return R, tt


def homography(scene, t):
    """world plane (x, y mm, z = 0) -> output pixel (u, v)."""
    R, tt = camera_pose(scene, t)
    K = [[FX, 0, CX], [0, FY, CY], [0, 0, 1]]
    M = [[R[0][0], R[0][1], tt[0]], [R[1][0], R[1][1], tt[1]], [R[2][0], R[2][1], tt[2]]]
    return mm(K, M)


def inv3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
    det = a * A + b * B + c * C
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
            [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]]


def apply(Hm, x, y):
    w = Hm[2][0] * x + Hm[2][1] * y + Hm[2][2]
    return ((Hm[0][0] * x + Hm[0][1] * y + Hm[0][2]) / w, (Hm[1][0] * x + Hm[1][1] * y + Hm[1][2]) / w)


# ---- frame rendering -------------------------------------------------------------------------------
def render_frame(i):
    scene, fps = G["scene"], G["fps"]
    S = [[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]]           # 2x render pixel -> output pixel
    # four shutter times, one per sub-pixel of each 2x2 block: (J & 1) + 2 (I & 1)
    Ms = []
    for q in range(4):
        dt = (q - 1.5) / 4.0 * SHUTTER / fps
        Ms.append(mm(inv3(homography(scene, i / fps + dt)), S))
    desk, card = G["desk"], G["card"]
    dnx, dny = int(DESK_W * DESK_RES), int(DESK_H * DESK_RES)
    if scene == "blob":
        cnx, cny, cres = int(CARD_W * CARD_RES), int(CARD_H * CARD_RES), CARD_RES
        cx0, cy0 = -CARD_W / 2, CARD_Y0
    else:
        cnx, cny, cres = int(POST_W * POST_RES), int(POST_H * POST_RES), POST_RES
        cx0, cy0 = -POST_W / 2, -POST_H / 2
    cx1, cy1 = cx0 + cnx / cres, cy0 + cny / cres
    bg = pack(30, 26, 22)
    rows = []
    for I in range(H2):
        row = [0] * W2
        for p in (0, 1):
            M = Ms[p + 2 * (I & 1)]
            x = M[0][0] * p + M[0][1] * I + M[0][2]
            y = M[1][0] * p + M[1][1] * I + M[1][2]
            w = M[2][0] * p + M[2][1] * I + M[2][2]
            ax, ay, aw = 2 * M[0][0], 2 * M[1][0], 2 * M[2][0]
            for J in range(p, W2, 2):
                iw = 1.0 / w
                X, Y = x * iw, y * iw
                if cx0 <= X < cx1 and cy0 <= Y < cy1:
                    row[J] = card[int((Y - cy0) * cres) * cnx + int((X - cx0) * cres)]
                else:
                    a, b = int((X - DESK_X0) * DESK_RES), int((Y - DESK_Y0) * DESK_RES)
                    row[J] = desk[b * dnx + a] if 0 <= a < dnx and 0 <= b < dny else bg
                x += ax
                y += ay
                w += aw
        rows.append(array("I", row).tobytes())
    return b"".join(rows)


def look(scene):
    """ffmpeg filter chain: 2x2 average -> lighting -> lens blur -> sensor noise."""
    down = "scale=640:480:flags=area"
    if scene == "blob":
        gain = "(1+0.05*sin(2*PI*T/5)-0.05*(X/W-0.5))"
    else:   # dimming to about -16 % and back, plus a moving left/right brightness gradient
        gain = "(1-0.08+0.08*cos(2*PI*T/6.5)+0.10*sin(2*PI*T/4.3)*(X/W-0.5))"
    geq = f"format=gbrp,geq=r='clip(r(X,Y)*{gain},0,255)':g='clip(g(X,Y)*{gain},0,255)':b='clip(b(X,Y)*{gain},0,255)'"
    return f"{down},{geq},vignette=angle=PI/5,gblur=sigma=0.55,noise=c0s=5:c0f=t+u:c1s=4:c1f=t+u:c2s=4:c2f=t+u,format=yuv444p"


# ---- printable targets (minimal hand-written PDF 1.4, standard Helvetica font, no embedding) -----------
PT = 72.0 / 25.4                    # points per mm


def write_pdf(path, page_w_mm, page_h_mm, content, image=None):
    """content: PDF page content stream (str, units = points). image: (jpeg bytes, width px, height px), drawn
    by the content stream as /Im1."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    res = "/Font << /F1 4 0 R >>"
    stream_bytes = content.encode("latin-1")
    objs.append(stream_bytes)                                       # 5: contents
    if image:
        objs.append(image)                                          # 6: image XObject
        res += " /XObject << /Im1 6 0 R >>"
    objs[2] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w_mm * PT:.2f} {page_h_mm * PT:.2f}] "
               f"/Resources << {res} >> /Contents 5 0 R >>")
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for k, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{k} 0 obj\n".encode()
        if isinstance(o, bytes):
            out += f"<< /Length {len(o)} >>\nstream\n".encode() + o + b"\nendstream"
        elif isinstance(o, tuple):
            data, w, h = o
            out += (f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
                    f"/BitsPerComponent 8 /Filter /DCTDecode /Length {len(data)} >>\nstream\n").encode() + data + b"\nendstream"
        else:
            out += o.encode()
        out += b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as f:
        f.write(out)


def pdf_text(x_mm, y_mm, size, text, gray=0.0):
    t = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT {gray:.2f} g /F1 {size} Tf {x_mm * PT:.2f} {y_mm * PT:.2f} Td ({t}) Tj ET\n"


def pdf_circle(cx, cy, r):
    k = 0.5523 * r
    P = lambda x, y: f"{x * PT:.3f} {y * PT:.3f}"
    return (f"{P(cx + r, cy)} m {P(cx + r, cy + k)} {P(cx + k, cy + r)} {P(cx, cy + r)} c "
            f"{P(cx - k, cy + r)} {P(cx - r, cy + k)} {P(cx - r, cy)} c "
            f"{P(cx - r, cy - k)} {P(cx - k, cy - r)} {P(cx, cy - r)} c "
            f"{P(cx + k, cy - r)} {P(cx + r, cy - k)} {P(cx + r, cy)} c f\n")


def write_dots_pdf(path):
    """A4 portrait: the dot card at true size (same layout as the rendered card), a 100 mm scale bar."""
    pw, ph = 210.0, 297.0
    ox, oy = pw / 2, 160.0                      # card origin on the page; card y (down) -> page y (up)
    to_page = lambda x, y: (ox + x, oy - y)
    c = "0.6 G 0.3 w [3 3] 0 d "
    x0, y0 = to_page(-CARD_W / 2, CARD_Y0)
    c += f"{x0 * PT:.2f} {(y0 - CARD_H) * PT:.2f} {CARD_W * PT:.2f} {CARD_H * PT:.2f} re S [] 0 d\n"
    c += "0 g\n"
    for name, x, y, dia in DOTS:
        px, py = to_page(x, y)
        c += "0 g " + pdf_circle(px, py, dia / 2)
        c += pdf_text(px + dia / 2 + 2.5, py - 1.2, 8, name, 0.6)
    c += pdf_text(20, 277, 14, "ViSP JavaScript - blob tracking target")
    c += pdf_text(20, 270, 9, "Dots A, B, C, D: 20 mm diameter, centres on an 80 mm square (A top left, clockwise).")
    c += pdf_text(20, 265, 9, "Dot E: 10 mm, centred 28 mm below the D-C line, marks the bottom side. Cut along the dashed line if you like.")
    c += pdf_text(20, 260, 9, "Print at 100 % (actual size, no 'fit to page'), then check the bar below: it must measure 100 mm.")
    c += "0 g 0.8 w\n"
    bx, by = 55.0, 40.0
    c += f"{bx * PT:.2f} {by * PT:.2f} {100 * PT:.2f} {1.5 * PT:.2f} re f\n"
    for k in range(11):
        c += f"{(bx + 10 * k) * PT:.2f} {(by + 1.5) * PT:.2f} m {(bx + 10 * k) * PT:.2f} {(by + (4 if k % 5 == 0 else 2.5)) * PT:.2f} l S\n"
    c += pdf_text(bx, by - 6, 9, "0", 0.3) + pdf_text(bx + 96, by - 6, 9, "100 mm", 0.3)
    c += pdf_text(20, 18, 7, "Generated by tools/asset_generators/blob_tt_gen.py (GPL-3.0-or-later); own design, no third-party content.", 0.5)
    write_pdf(path, pw, ph, c)


def write_poster_pdf(path, tex, nx, ny, tmpdir):
    """A4 landscape: the procedural postcard picture, 1.6x its rendered size, as an embedded JPEG."""
    ppm = os.path.join(tmpdir, "poster.ppm")
    jpg = os.path.join(tmpdir, "poster.jpg")
    with open(ppm, "wb") as f:
        f.write(f"P6 {nx} {ny} 255\n".encode())
        f.write(bytes(b for v in tex for b in (v & 255, (v >> 8) & 255, (v >> 16) & 255)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", ppm, "-q:v", "2", jpg], check=True)
    with open(jpg, "rb") as f:
        data = f.read()
    pw, ph = 297.0, 210.0
    iw = POST_W * 1.6
    ih = iw * ny / nx
    x0, y0 = (pw - iw) / 2, (ph - ih) / 2 + 4
    c = f"q {iw * PT:.2f} 0 0 {ih * PT:.2f} {x0 * PT:.2f} {y0 * PT:.2f} cm /Im1 Do Q\n"
    c += "0.6 G 0.3 w [3 3] 0 d " + f"{x0 * PT:.2f} {y0 * PT:.2f} {iw * PT:.2f} {ih * PT:.2f} re S [] 0 d\n"
    c += pdf_text(x0, y0 + ih + 5, 11, "ViSP JavaScript - template tracking poster (any print size works)")
    c += pdf_text(x0, 9, 7, "Procedural landscape generated by tools/asset_generators/blob_tt_gen.py (GPL-3.0-or-later); "
                  "no third-party content.", 0.5)
    write_pdf(path, pw, ph, c, (data, *_jpeg_size(data)))
    os.remove(ppm)
    os.remove(jpg)


def _jpeg_size(data):
    k = 2
    while k < len(data):
        if data[k] != 0xFF:
            k += 1
            continue
        m = data[k + 1]
        if m in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[k + 7:k + 9], "big"), int.from_bytes(data[k + 5:k + 7], "big")
        k += 2 + int.from_bytes(data[k + 2:k + 4], "big")
    raise ValueError("no SOF in JPEG")


def mat_round(M, n=9):
    return [[round(v, n) for v in row] for row in M]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("which", nargs="?", default="both", choices=["blob", "tt", "both"])
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--preview", help="only render frames 0, middle and last as PNG into this directory")
    ap.add_argument("--jpeg-q", type=int, default=4)
    ap.add_argument("--crf", type=int, default=20)
    a = ap.parse_args()
    scenes = ["blob", "tt"] if a.which == "both" else [a.which]
    G["lat_w"], G["lat_t"] = make_lattice(11), make_lattice(12)
    G["lat_p"], G["lat_c"], G["lat_m"] = make_lattice(13), make_lattice(14), make_lattice(15)
    rnd = random.Random(5)
    G["trees"] = sorted([(rnd.uniform(0.02, 0.98), rnd.uniform(0.93, 1.0), rnd.uniform(0.12, 0.22), rnd.uniform(0.025, 0.045))
                         for _ in range(9)], key=lambda t: t[1])
    for scene in scenes:
        t0 = time.time()
        G["scene"], G["fps"] = scene, a.fps
        if scene == "blob":
            G["shadow_rect"] = (-CARD_W / 2 + 2.5, CARD_Y0 + 3.5, CARD_W / 2 + 2.5, CARD_Y0 + CARD_H + 3.5)
            G["card"] = build_raster(card_rows, int(CARD_H * CARD_RES), a.workers)
        else:
            G["shadow_rect"] = (-POST_W / 2 + 2.0, -POST_H / 2 + 3.0, POST_W / 2 + 2.0, POST_H / 2 + 3.0)
            G["card"] = build_raster(post_rows, int(POST_H * POST_RES), a.workers)
        G["desk"] = build_raster(desk_rows, int(DESK_H * DESK_RES), a.workers, (scene,))
        print(f"{scene}: textures in {time.time() - t0:.1f} s", flush=True)

        # keep the object well inside the image in every frame
        if scene == "blob":
            pts = [(x + dia / 2 * math.cos(k * math.pi / 4), y + dia / 2 * math.sin(k * math.pi / 4))
                   for _, x, y, dia in DOTS for k in range(8)]
            margin = 20
        else:
            pts = [(sx * POST_W / 2, sy * POST_H / 2) for sx in (-1, 1) for sy in (-1, 1)]
            margin = 8
        for i in range(a.frames):
            Hm = homography(scene, i / a.fps)
            for x, y in pts:
                u, v = apply(Hm, x, y)
                if not (margin <= u <= W - margin and margin <= v <= H - margin):
                    sys.exit(f"{scene} frame {i}: point ({x},{y}) projects to ({u:.0f},{v:.0f}), outside the image")

        ctx = mp.get_context("fork")
        if a.preview:
            os.makedirs(a.preview, exist_ok=True)
            ids = [0, a.frames // 2, a.frames - 1]
            with ctx.Pool(3) as pool:
                imgs = pool.map(render_frame, ids)
            for i, img in zip(ids, imgs):
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb0", "-s", f"{W2}x{H2}",
                                "-i", "-", "-vf", look(scene), "-frames:v", "1", os.path.join(a.preview, f"{scene}_{i:04d}.png")],
                               input=img, check=True)
            print(f"{scene}: preview in {time.time() - t0:.1f} s")
            continue

        out = os.path.join(root, "data", scene)
        os.makedirs(out, exist_ok=True)
        if scene == "blob":
            write_dots_pdf(os.path.join(out, "printable_dots.pdf"))
        else:
            write_poster_pdf(os.path.join(out, "printable_poster.pdf"), G["card"], int(POST_W * POST_RES),
                             int(POST_H * POST_RES), out)
        fdir = os.path.join(out, "frames")
        if os.path.isdir(fdir):
            shutil.rmtree(fdir)
        os.makedirs(fdir)
        title = "Dot card test sequence" if scene == "blob" else "Postcard test sequence"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb0", "-s", f"{W2}x{H2}",
               "-r", f"{a.fps:g}", "-i", "-",
               "-filter_complex", f"[0:v]{look(scene)},split=3[a][b][c]",
               "-map", "[a]", "-q:v", str(a.jpeg_q), "-start_number", "0", os.path.join(fdir, "%04d.jpg"),
               "-map", "[b]", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-metadata", f"title={title}", os.path.join(out, "video.mp4"),
               "-map", "[c]", "-frames:v", "1", "-q:v", "2", os.path.join(out, "first_frame.jpg")]
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        with ctx.Pool(a.workers) as pool:
            for i, img in enumerate(pool.imap(render_frame, range(a.frames), chunksize=2)):
                ff.stdin.write(img)
                if i % 30 == 0:
                    print(f"{scene}: frame {i}/{a.frames}  {time.time() - t0:.1f} s", flush=True)
        ff.stdin.close()
        if ff.wait() != 0:
            sys.exit("ffmpeg failed")

        cam = {"width": W, "height": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY, "distortion": None,
               "dir": "frames", "ext": "jpg", "format": "8-bit sRGB JPEG, NNNN.jpg from 0000; pixel (j,i) centre at u=j, v=i"}
        man = {"frames": a.frames, "fps": a.fps, "video": "video.mp4", "first_frame": "first_frame.jpg", "color": cam}
        if scene == "blob":
            poses = []
            for i in range(a.frames):
                R, tt = camera_pose(scene, i / a.fps)
                poses.append([R[0] + [tt[0] / 1000], R[1] + [tt[1] / 1000], R[2] + [tt[2] / 1000], [0, 0, 0, 1]])
            H0 = homography(scene, 0)
            dots = []
            for name, x, y, dia in DOTS:
                u, v = apply(H0, x, y)
                dots.append({"id": name, "obj": [x / 1000, y / 1000, 0.0], "diameter_m": dia / 1000,
                             "seed": [round(u, 2), round(v, 2)], "auto": dia == DOTS[0][3]})
            with open(os.path.join(out, "gt_poses.json"), "w") as f:
                json.dump({"format": "cMo per frame (mid-exposure), 4x4 row-major, metres; object frame = card frame",
                           "cMo": [mat_round(P) for P in poses]}, f)
            man.update({
                "name": "Dot card (rendered)",
                "card": {"width_m": CARD_W / 1000, "height_m": CARD_H / 1000,
                         "x_range_m": [-CARD_W / 2000, CARD_W / 2000], "y_range_m": [CARD_Y0 / 1000, (CARD_Y0 + CARD_H) / 1000]},
                "dots": dots,
                "learn_dot": "A",
                "seeds_note": "seed = centre of each dot in frame 0 (pixels); 'auto': found by searchDotsInArea from a "
                              "blob learned on dot A (same size); E is half the size, so only a click adds it",
                "init_cMo": mat_round(poses[0]),
                "gt_poses": "gt_poses.json",
            })
        else:
            H0i = inv3(homography(scene, 0))
            Hs = []
            for i in range(a.frames):
                M = mm(homography(scene, i / a.fps), H0i)
                Hs.append(mat_round([[v / M[2][2] for v in row] for row in M], 10))
            corners = [apply(homography(scene, 0), sx * POST_W / 2, sy * POST_H / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            # default patch: the largest axis-aligned rectangle inside the picture (inside the white border) in frame 0
            inner = [apply(homography(scene, 0), sx * (POST_W / 2 - POST_BORDER - 2), sy * (POST_H / 2 - POST_BORDER - 2))
                     for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            u0 = math.ceil(max(inner[0][0], inner[3][0]))
            u1 = math.floor(min(inner[1][0], inner[2][0]))
            v0 = math.ceil(max(inner[0][1], inner[1][1]))
            v1 = math.floor(min(inner[2][1], inner[3][1]))
            with open(os.path.join(out, "gt_homographies.json"), "w") as f:
                json.dump({"format": "per frame: 3x3 row-major homography frame-0 pixel -> frame-k pixel (mid-exposure)",
                           "H": Hs}, f)
            man.update({
                "name": "Landscape postcard (rendered)",
                "postcard": {"width_m": POST_W / 1000, "height_m": POST_H / 1000, "border_m": POST_BORDER / 1000,
                             "corners_frame0": [[round(u, 2), round(v, 2)] for u, v in corners]},
                "patch": {"rect": [u0, v0, u1, v1],
                          "note": "default template: rectangle [u0, v0, u1, v1] in frame-0 pixels, inside the picture",
                          "triangles": [u0, v0, u1, v0, u1, v1, u1, v1, u0, v1, u0, v0]},
                "gt_homographies": "gt_homographies.json",
            })
        man["generator"] = "tools/asset_generators/blob_tt_gen.py"
        man["licence"] = "GPL-3.0-or-later (part of this repository; procedural content only)"
        with open(os.path.join(out, "manifest.json"), "w") as f:
            json.dump(man, f, indent=2)
            f.write("\n")
        print(f"{scene}: {a.frames} frames in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
