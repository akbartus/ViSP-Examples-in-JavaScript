#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the "printed cardboard box" test sequence used by the box tracking (automatic start) demo.

A closed cardboard box (0.165 x 0.068 x 0.080 m, the size of ViSP's teabox) stands on a wooden table.
Its five visible faces carry printed abstract artwork (procedural: mosaics, shapes, block patterns and
pseudo-glyphs, rich in corners for keypoint detection; no text, brands or logos). A hand-held-like
camera moves around it for 10 s; from about 5.1 s the camera swings away so that the box leaves the
image for half a second, then comes back (re-detection test). Five reference views with known poses
are rendered as reference images for keypoint learning.

Usage:
    python3 -I tools/asset_generators/box_gen.py [--out data/box] [--frames 300] [--fps 30]
                                                [--workers N] [--preview DIR --preview-frames 0,150]

Python 3 standard library + the ffmpeg command line tool. Reuses the procedural wooden table, tone
curve and small vector helpers of brick_square_gen.py. Renderer: per-pixel ray casting (table plane +
box slabs), 3x3 supersampling where the box is, nearest-texel textures at 0.4 mm, Lambert shading,
baked soft shadow + contact darkening on the table. Camera look (blur, vignetting, noise) by ffmpeg,
which does not move edges: the ground-truth poses stay exact.

Outputs in --out:
    model/box.cao, model/box.xml, model/box.init
    frames/NNNN.jpg, video.mp4 (H.264), reference/ref_K.jpg, gt_poses.json, manifest.json,
    printable_box.pdf (the same artwork at true size, two A4/Letter sheets, to build the real box)

Conventions (same as ViSP):
  * Object frame = CAO model frame: origin at the centre of the box bottom (on the table), x along the
    0.165 m side, y along the 0.068 m side, z up (box in z >= 0).
  * Pinhole camera without distortion, u = cx + fx * X/Z, v = cy + fy * Y/Z, pixel (j, i) has its
    centre at u = j, v = i. Camera frame: x right, y down, z forward.
  * cMo maps object points to camera points: X_c = cMo * X_o (4x4, row-major in JSON).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brick_square_gen as bsg  # noqa: E402  (wood texture, tone curve, vector helpers)

_norm, cross, dot, sub, pose_matrix = bsg._norm, bsg.cross, bsg.dot, bsg.sub, bsg.pose_matrix

W, H = 640, 480
FX = FY = 600.0
CX, CY = 320.0, 240.0

# ---- geometry (metres) ------------------------------------------------------------------------------
LX, LY, LZ = 0.165, 0.068, 0.080
A, B = LX / 2, LY / 2
BOX_PTS = [(-A, -B, 0), (A, -B, 0), (A, B, 0), (-A, B, 0),
           (-A, -B, LZ), (A, -B, LZ), (A, B, LZ), (-A, B, LZ)]
# 4-point faces, counter-clockwise seen from outside (outward normal), as in brick_square_gen.py
BOX_FACES = [((0, 3, 2, 1), "bottom"), ((4, 5, 6, 7), "top"), ((0, 1, 5, 4), "front"),
             ((3, 7, 6, 2), "back"), ((0, 4, 7, 3), "left"), ((1, 2, 6, 5), "right")]

# Texture frame of each printed face: origin (top-left seen from outside), right axis U, down axis V,
# size along U and V. Face ids used by the renderer: 0 top, 1 front (-y), 2 back (+y), 3 left (-x), 4 right (+x).
FACES = [
    ("top",   (-A, B, LZ),  (1, 0, 0),  (0, -1, 0), LX, LY, (0, 0, 1)),
    ("front", (-A, -B, LZ), (1, 0, 0),  (0, 0, -1), LX, LZ, (0, -1, 0)),
    ("back",  (A, B, LZ),   (-1, 0, 0), (0, 0, -1), LX, LZ, (0, 1, 0)),
    ("left",  (-A, B, LZ),  (0, -1, 0), (0, 0, -1), LY, LZ, (-1, 0, 0)),
    ("right", (A, -B, LZ),  (0, 1, 0),  (0, 0, -1), LY, LZ, (1, 0, 0)),
]
TEXEL = 0.0004                                   # 0.4 mm per texel

# ---- light -------------------------------------------------------------------------------------------
LIGHT = _norm((-0.35, -0.55, 0.76))              # direction towards the key light (object frame)
AMB, KD = 0.42, 0.70
SS = 3                                            # supersampling where the box is
SH_RES, SH_HALF = 0.001, 0.26                     # baked table shadow map, 1 mm over [-26, 26] cm
SH_N = int(round(2 * SH_HALF / SH_RES))

# ---- printed artwork ------------------------------------------------------------------------------------
INKS = {  # linear RGB
    "black": (0.015, 0.015, 0.02), "red": (0.55, 0.035, 0.03), "blue": (0.02, 0.06, 0.32),
    "teal": (0.01, 0.22, 0.20), "yellow": (0.80, 0.55, 0.04), "cream": (0.80, 0.74, 0.58),
    "white": (0.86, 0.85, 0.82), "green": (0.05, 0.25, 0.06), "orange": (0.75, 0.25, 0.03),
}


class Tex:
    def __init__(self, w_m, h_m, seed, texel=TEXEL):
        self.texel = texel
        self.nw, self.nh = int(round(w_m / texel)), int(round(h_m / texel))
        self.rnd = random.Random(seed)            # artwork: positions in mm, same at any texel size
        fib = random.Random(seed + 1000)          # fibre noise
        kraft = (0.42, 0.27, 0.14)
        self.px = []
        for j in range(self.nh):                  # kraft cardboard with fibre streaks
            streak = 1.0 + 0.04 * math.sin(j * 0.9 * TEXEL / texel + fib.uniform(0, 0.3))
            for i in range(self.nw):
                f = streak * (1.0 + fib.uniform(-0.05, 0.05))
                self.px.append((kraft[0] * f, kraft[1] * f, kraft[2] * f))

    def put(self, i, j, c):
        if 0 <= i < self.nw and 0 <= j < self.nh:
            self.px[j * self.nw + i] = c

    def fill(self, x0, y0, x1, y1, test, c):
        """Fill texels whose centre (mm) is inside test(x, y), within the bbox (mm)."""
        s = self.texel * 1000
        for j in range(max(0, int(y0 / s)), min(self.nh, int(y1 / s) + 2)):
            y = (j + 0.5) * s
            for i in range(max(0, int(x0 / s)), min(self.nw, int(x1 / s) + 2)):
                x = (i + 0.5) * s
                if test(x, y):
                    self.px[j * self.nw + i] = c

    def rect(self, x0, y0, x1, y1, c):
        self.fill(x0, y0, x1, y1, lambda x, y: x0 <= x < x1 and y0 <= y < y1, c)

    def disk(self, cx, cy, r, c, r_in=0.0):
        self.fill(cx - r, cy - r, cx + r, cy + r,
                  lambda x, y: r_in * r_in <= (x - cx) ** 2 + (y - cy) ** 2 <= r * r, c)

    def poly(self, pts, c):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        n = len(pts)

        def inside(x, y):
            k = False
            for a in range(n):
                (xa, ya), (xb, yb) = pts[a], pts[(a + 1) % n]
                if (ya > y) != (yb > y) and x < xa + (y - ya) * (xb - xa) / (yb - ya):
                    k = not k
            return k
        self.fill(min(xs), min(ys), max(xs), max(ys), inside, c)

    def ngon(self, cx, cy, r, n, rot, c, star=False):
        pts = []
        for k in range(n * (2 if star else 1)):
            rr = r if (not star or k % 2 == 0) else r * 0.45
            a = rot + math.pi * k / (n if star else n / 2)
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        self.poly(pts, c)


def label(t, m, w, h, c="cream"):
    """Printed background, full bleed (m is unused: no margin or frame line near the box edges, which
    would give the moving-edge tracker a second, parallel edge to latch onto)."""
    t.rect(0, 0, w, h, INKS[c])


def art_mosaic(t, x0, y0, x1, y1, depth=0):
    """Random rectangle subdivision with black lines (unequal parts, so no symmetry)."""
    rnd = t.rnd
    w, h = x1 - x0, y1 - y0
    if depth >= 5 or (w < 18 and h < 18) or (depth > 1 and rnd.random() < 0.18):
        col = rnd.choice(["white", "white", "cream", "red", "blue", "yellow", "teal", "black"])
        t.rect(x0 + 0.8, y0 + 0.8, x1 - 0.8, y1 - 0.8, INKS[col])
        if col in ("white", "cream") and min(w, h) > 9 and rnd.random() < 0.5:
            t.disk((x0 + x1) / 2 + rnd.uniform(-2, 2), (y0 + y1) / 2, min(w, h) * 0.28, INKS[rnd.choice(["red", "blue", "black"])])
        return
    if w > h:
        s = x0 + w * rnd.uniform(0.28, 0.72)
        art_mosaic(t, x0, y0, s, y1, depth + 1)
        art_mosaic(t, s, y0, x1, y1, depth + 1)
    else:
        s = y0 + h * rnd.uniform(0.28, 0.72)
        art_mosaic(t, x0, y0, x1, s, depth + 1)
        art_mosaic(t, x0, s, x1, y1, depth + 1)


def art_shapes(t, x0, y0, x1, y1, n, inks):
    rnd = t.rnd
    for _ in range(n):
        r = rnd.uniform(3.0, 9.0)
        cx, cy = rnd.uniform(x0 + r, x1 - r), rnd.uniform(y0 + r, y1 - r)
        c = INKS[rnd.choice(inks)]
        kind = rnd.randrange(6)
        rot = rnd.uniform(0, math.pi)
        if kind == 0:
            t.disk(cx, cy, r, c)
        elif kind == 1:
            t.disk(cx, cy, r, c, r_in=r * 0.55)
        elif kind == 2:
            t.ngon(cx, cy, r, 3, rot, c)
        elif kind == 3:
            t.ngon(cx, cy, r, 5, rot, c, star=True)
        elif kind == 4:
            t.ngon(cx, cy, r, 4, rot, c)
        else:  # cross
            d = r * 0.3
            ca, sa = math.cos(rot), math.sin(rot)
            for (ax, ay) in ((ca, sa), (-sa, ca)):
                t.poly([(cx + ax * r - ay * d, cy + ay * r + ax * d), (cx + ax * r + ay * d, cy + ay * r - ax * d),
                        (cx - ax * r + ay * d, cy - ay * r - ax * d), (cx - ax * r - ay * d, cy - ay * r + ax * d)], c)


def art_blocks(t, x0, y0, x1, y1, cell, ink, density):
    rnd = t.rnd
    nx, ny = int((x1 - x0) / cell), int((y1 - y0) / cell)
    ox, oy = x0 + ((x1 - x0) - nx * cell) / 2, y0 + ((y1 - y0) - ny * cell) / 2
    for j in range(ny):
        for i in range(nx):
            if rnd.random() < density:
                t.rect(ox + i * cell, oy + j * cell, ox + (i + 1) * cell, oy + (j + 1) * cell, INKS[ink])


def art_glyphs(t, x0, y0, x1, y1, size, ink):
    """Rows of pseudo-glyphs: random strokes on a 3x4 grid (abstract marks, not letters of any script)."""
    rnd = t.rnd
    y = y0
    while y + size * 1.3 < y1:
        x = x0
        while x + size < x1:
            if rnd.random() < 0.12:               # word gap
                x += size * 0.8
                continue
            g = size / 4
            for _ in range(rnd.randint(2, 4)):
                if rnd.random() < 0.5:
                    a = rnd.randrange(4)
                    b = rnd.randrange(a + 1, 5)
                    col = rnd.randrange(4)
                    t.rect(x + col * g * 0.75, y + a * g, x + col * g * 0.75 + g * 0.55, y + b * g, INKS[ink])
                else:
                    row = rnd.randrange(5)
                    t.rect(x, y + row * g * 0.9, x + g * 2.8, y + row * g * 0.9 + g * 0.55, INKS[ink])
            x += size * 0.95
        y += size * 1.5


def build_textures(texel=TEXEL):
    texs = []
    for k, (name, _, _, _, su, sv, _) in enumerate(FACES):
        t = Tex(su, sv, seed=101 + 17 * k, texel=texel)
        w, h = su * 1000, sv * 1000
        if name == "top":
            label(t, 4, w, h, "white")
            art_glyphs(t, 9, 9, 100, h - 8, 7.0, "black")
            t.disk(130, h / 2, 21, INKS["blue"])
            t.disk(130, h / 2, 16, INKS["white"])
            t.ngon(130, h / 2, 14, 7, 0.3, INKS["red"], star=True)
            t.disk(130, h / 2, 4, INKS["yellow"])
        elif name == "front":
            label(t, 3, w, h, "white")
            art_mosaic(t, 5, 5, w - 5, h - 5)
        elif name == "back":
            label(t, 3, w, h, "cream")
            art_shapes(t, 6, 6, w - 6, h - 6, 34, ["black", "red", "teal", "blue", "orange"])
        elif name == "left":
            label(t, 3, w, h, "white")
            art_blocks(t, 6, 6, w - 6, h * 0.62, 4.5, "black", 0.45)
            art_glyphs(t, 7, h * 0.66, w - 6, h - 6, 6.0, "red")
        else:  # right
            label(t, 3, w, h, "cream")
            art_shapes(t, 6, 6, w - 6, h * 0.5, 7, ["green", "black", "orange"])
            art_blocks(t, 6, h * 0.52, w - 6, h - 6, 5.0, "blue", 0.5)
        texs.append((t.nw, t.nh, t.px))
    return texs


# ---- table shadow ----------------------------------------------------------------------------------------
def ray_box(px, py, pz, dx, dy, dz):
    """Entry distance s >= 0 of the ray p + s d into the box, or None."""
    t0, t1 = 0.0, 1e9
    for p, d, lo, hi in ((px, dx, -A, A), (py, dy, -B, B), (pz, dz, 0.0, LZ)):
        if abs(d) < 1e-15:
            if p < lo or p > hi:
                return None
            continue
        ta, tb = (lo - p) / d, (hi - p) / d
        if ta > tb:
            ta, tb = tb, ta
        if ta > t0:
            t0 = ta
        if tb < t1:
            t1 = tb
        if t0 > t1:
            return None
    return t0


def build_shadow_map():
    up = (0.0, 0.0, 1.0)
    e1 = _norm(cross(LIGHT, up))
    e2 = cross(LIGHT, e1)
    samples = []
    NS = 24
    for s in range(NS):
        r = 0.16 * math.sqrt((s + 0.5) / NS)
        a = s * 2.399963
        samples.append(_norm(tuple(LIGHT[i] + r * (math.cos(a) * e1[i] + math.sin(a) * e2[i]) for i in range(3))))
    lit = KD * LIGHT[2]
    out = [AMB + lit] * (SH_N * SH_N)
    reach = LZ / LIGHT[2] * math.hypot(LIGHT[0], LIGHT[1]) + 0.03
    for j in range(SH_N):
        y = -SH_HALF + (j + 0.5) * SH_RES
        for i in range(SH_N):
            x = -SH_HALF + (i + 0.5) * SH_RES
            dx, dy = max(abs(x) - A, 0.0), max(abs(y) - B, 0.0)
            dist = math.hypot(dx, dy)
            if dist == 0.0:
                continue                           # under the box
            if dist > reach + 0.03:
                continue
            ao = 1.0 - 0.55 * math.exp(-dist / 0.006)
            hit = 0
            if dist < reach:
                for (lx, ly, lz) in samples:
                    if ray_box(x, y, 1e-6, lx, ly, lz) is not None:
                        hit += 1
            out[j * SH_N + i] = AMB * ao + lit * (1.0 - hit / NS)
    return out


# ---- camera trajectory ------------------------------------------------------------------------------------
def smoothstep(a, b, x):
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    s = (x - a) / (b - a)
    return s * s * (3 - 2 * s)


PAN_OUT, PAN_HOLD, PAN_BACK = (5.10, 5.75), (5.75, 6.35), (6.35, 7.35)   # seconds: swing away, out, back


def look_at(C, tgt, roll_deg):
    z = _norm(sub(tgt, C))
    x = _norm(cross(z, (0.0, 0.0, 1.0)))
    y = cross(z, x)
    roll = math.radians(roll_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    x, y = (tuple(cr * x[k] + sr * y[k] for k in range(3)), tuple(-sr * x[k] + cr * y[k] for k in range(3)))
    R = (x, y, z)
    t = tuple(-dot(R[k], C) for k in range(3))
    return R, t


def orbit_pose(az_deg, el_deg, r, tgt=(0.0, 0.0, LZ / 2), roll=0.0):
    az, el = math.radians(az_deg), math.radians(el_deg)
    C = (tgt[0] + r * math.cos(el) * math.cos(az), tgt[1] + r * math.cos(el) * math.sin(az), tgt[2] + r * math.sin(el))
    return look_at(C, tgt, roll)


def camera_pose(i, fps):
    """cMo (3x3 R, t) of frame i: orbit + hand-held wobble + one swing away from the box."""
    tau = i / fps
    T = 10.0
    sweep = 0.5 - 0.5 * math.cos(math.pi * min(tau / T, 1.0))
    jit = lambda a, f, ph: a * math.sin(2 * math.pi * f * tau + ph)
    az = math.radians(-128.0 + 200.0 * sweep + 5.0 * math.sin(2 * math.pi * tau / 4.3))
    el = math.radians(44.0 + 9.0 * math.sin(2 * math.pi * tau / 6.1 + 0.4))
    r = 0.35 + 0.05 * math.sin(2 * math.pi * tau / 7.3 + 1.0)
    C = (r * math.cos(el) * math.cos(az) + jit(0.002, 1.3, 0.2) + jit(0.001, 3.1, 1.1),
         r * math.cos(el) * math.sin(az) + jit(0.002, 1.7, 2.0) + jit(0.001, 2.7, 0.3),
         LZ / 2 + r * math.sin(el) + jit(0.0015, 1.1, 0.9))
    tgt = [0.012 * math.sin(2 * math.pi * tau / 4.1) + jit(0.0015, 2.3, 0.5),
           0.010 * math.cos(2 * math.pi * tau / 5.3) + jit(0.0015, 1.9, 1.7),
           LZ / 2]
    # swing away: the look-at point moves sideways (to the camera's right) by up to 0.5 m and back
    pan = smoothstep(*PAN_OUT, tau) - smoothstep(*PAN_BACK, tau)
    if pan > 0:
        z = _norm(sub(tgt, C))
        xr = _norm(cross(z, (0.0, 0.0, 1.0)))
        for k in range(3):
            tgt[k] += 0.50 * pan * xr[k]
        tgt[2] -= 0.06 * pan
    roll = 4.0 * math.sin(2 * math.pi * tau / 3.7) + jit(0.4, 2.9, 0.1)
    return look_at(C, tuple(tgt), roll)


# Reference views for keypoint learning (azimuth, elevation, distance): five views around the box
# (each sees the top and two sides), at poses not used in the sequence.
REF_VIEWS = [(-140.0, 40.0, 0.34), (-85.0, 46.0, 0.34), (-30.0, 40.0, 0.34), (25.0, 46.0, 0.34), (80.0, 40.0, 0.34)]


def ref_pose(k):
    az, el, r = REF_VIEWS[k]
    return orbit_pose(az, el, r)


# ---- rendering --------------------------------------------------------------------------------------------
G = {}


def render_pose(R, t):
    Rt = ((R[0][0], R[1][0], R[2][0]), (R[0][1], R[1][1], R[2][1]), (R[0][2], R[1][2], R[2][2]))
    Co = tuple(-dot(Rt[k], t) for k in range(3))
    (TR, TG, TB), (TR2, TG2, TB2) = G["wood"]
    SMAP = G["smap"]
    lit0 = AMB + KD * LIGHT[2]
    N, N2 = bsg.TEX_N, bsg.TEX_N // 4
    inv_res, inv_res2 = 1.0 / bsg.TEX_RES, 1.0 / (4 * bsg.TEX_RES)
    sh_inv = 1.0 / SH_RES
    out_r = [0.0] * (W * H)
    out_g = [0.0] * (W * H)
    out_b = [0.0] * (W * H)
    cx, cy, cz = Co
    ax, ay, az = Rt[0][0] / FX, Rt[1][0] / FX, Rt[2][0] / FX

    # ---- table ----
    for v in range(H):
        yv = (v - CY) / FY
        bx = Rt[0][0] * (-CX / FX) + Rt[0][1] * yv + Rt[0][2]
        by = Rt[1][0] * (-CX / FX) + Rt[1][1] * yv + Rt[1][2]
        bz = Rt[2][0] * (-CX / FX) + Rt[2][1] * yv + Rt[2][2]
        row = v * W
        d2y = yv * yv + 1.0
        for u in range(W):
            dz = bz + az * u
            if dz >= -1e-6:
                o = row + u
                out_r[o], out_g[o], out_b[o] = 0.30, 0.31, 0.33     # wall far away (never in view here)
                continue
            s = -cz / dz
            X = cx + s * (bx + ax * u)
            Y = cy + s * (by + ay * u)
            xu = (u - CX) / FX
            fp = cz * (xu * xu + d2y) / (FX * dz * dz)
            if fp > 0.0011:
                tx = int(X * inv_res2 + 1e6) % (2 * N2)
                ty = int(Y * inv_res2 + 1e6) % (2 * N2)
                if tx >= N2:
                    tx = 2 * N2 - 1 - tx
                if ty >= N2:
                    ty = 2 * N2 - 1 - ty
                k = ty * N2 + tx
                r, g, b = TR2[k], TG2[k], TB2[k]
            else:
                tx = int(X * inv_res + 1e6) % (2 * N)
                ty = int(Y * inv_res + 1e6) % (2 * N)
                if tx >= N:
                    tx = 2 * N - 1 - tx
                if ty >= N:
                    ty = 2 * N - 1 - ty
                k = ty * N + tx
                r, g, b = TR[k], TG[k], TB[k]
            if -SH_HALF < X < SH_HALF and -SH_HALF < Y < SH_HALF:
                m = SMAP[int((Y + SH_HALF) * sh_inv) * SH_N + int((X + SH_HALF) * sh_inv)]
            else:
                m = lit0
            o = row + u
            out_r[o], out_g[o], out_b[o] = r * m, g * m, b * m

    # ---- box (3x3 supersampled ray casting inside its projected bounding box) ----
    us, vs = [], []
    for p in BOX_PTS:
        q = tuple(dot(R[k], p) + t[k] for k in range(3))
        if q[2] <= 0.01:
            us, vs = [0, W - 1], [0, H - 1]
            break
        us.append(FX * q[0] / q[2] + CX)
        vs.append(FY * q[1] / q[2] + CY)
    u0, u1 = max(int(math.floor(min(us))) - 1, 0), min(int(math.ceil(max(us))) + 1, W - 1)
    v0, v1 = max(int(math.floor(min(vs))) - 1, 0), min(int(math.ceil(max(vs))) + 1, H - 1)
    if u0 <= u1 and v0 <= v1:
        texs = G["tex"]
        shade = []
        for (_, O, U, Vv, su, sv, n) in FACES:
            shade.append(AMB + KD * max(dot(n, LIGHT), 0.0))
        offs = [(k + 0.5) / SS - 0.5 for k in range(SS)]
        inv = 1.0 / (SS * SS)
        for v in range(v0, v1 + 1):
            for u in range(u0, u1 + 1):
                acc_r = acc_g = acc_b = 0.0
                nmiss = 0
                for dv in offs:
                    yv = (v + dv - CY) / FY
                    for du in offs:
                        xu = (u + du - CX) / FX
                        dx = Rt[0][0] * xu + Rt[0][1] * yv + Rt[0][2]
                        dy = Rt[1][0] * xu + Rt[1][1] * yv + Rt[1][2]
                        dz = Rt[2][0] * xu + Rt[2][1] * yv + Rt[2][2]
                        # slabs; remember the entry axis
                        t0, t1, axis = 0.0, 1e9, -1
                        hit = True
                        for k_ax, (p, d, lo, hi) in enumerate(((cx, dx, -A, A), (cy, dy, -B, B), (cz, dz, 0.0, LZ))):
                            if -1e-15 < d < 1e-15:
                                if p < lo or p > hi:
                                    hit = False
                                    break
                                continue
                            ta, tb = (lo - p) / d, (hi - p) / d
                            if ta > tb:
                                ta, tb = tb, ta
                            if ta > t0:
                                t0, axis = ta, k_ax
                            if tb < t1:
                                t1 = tb
                            if t0 > t1:
                                hit = False
                                break
                        if not hit or axis < 0:
                            nmiss += 1
                            continue
                        X, Y, Z = cx + t0 * dx, cy + t0 * dy, cz + t0 * dz
                        if axis == 2:
                            f = 0 if dz < 0 else -1        # top (bottom never seen)
                        elif axis == 1:
                            f = 1 if dy > 0 else 2         # entering through y = -B: front
                        else:
                            f = 3 if dx > 0 else 4         # entering through x = -A: left
                        if f < 0:
                            nmiss += 1
                            continue
                        _, O, U, Vv, _, _, _ = FACES[f]
                        P = (X - O[0], Y - O[1], Z - O[2])
                        nw, nh, px = texs[f]
                        ti = int((P[0] * U[0] + P[1] * U[1] + P[2] * U[2]) / TEXEL)
                        tj = int((P[0] * Vv[0] + P[1] * Vv[1] + P[2] * Vv[2]) / TEXEL)
                        ti = 0 if ti < 0 else (nw - 1 if ti >= nw else ti)
                        tj = 0 if tj < 0 else (nh - 1 if tj >= nh else tj)
                        c = px[tj * nw + ti]
                        m = shade[f]
                        if f:
                            m *= 1.0 - 0.30 * math.exp(-Z / 0.004)   # contact darkening at the bottom
                        acc_r += c[0] * m
                        acc_g += c[1] * m
                        acc_b += c[2] * m
                if nmiss == SS * SS:
                    continue
                o = v * W + u
                out_r[o] = (acc_r + nmiss * out_r[o]) * inv
                out_g[o] = (acc_g + nmiss * out_g[o]) * inv
                out_b[o] = (acc_b + nmiss * out_b[o]) * inv

    lut = G["lut"]
    buf = bytearray(W * H * 3)
    for o in range(W * H):
        k = int(out_r[o] * 1024)
        buf[3 * o] = lut[(k if k < 2048 else 2048) if k > 0 else 0]
        k = int(out_g[o] * 1024)
        buf[3 * o + 1] = lut[(k if k < 2048 else 2048) if k > 0 else 0]
        k = int(out_b[o] * 1024)
        buf[3 * o + 2] = lut[(k if k < 2048 else 2048) if k > 0 else 0]
    return bytes(buf)


def render_frame(i):
    return render_pose(*camera_pose(i, G["fps"]))


def render_ref(k):
    return render_pose(*ref_pose(k))


# ---- model files --------------------------------------------------------------------------------------------
HEADER = "# SPDX-License-Identifier: GPL-3.0-or-later\n# Generated by tools/asset_generators/box_gen.py\n"


def write_model(out):
    md = os.path.join(out, "model")
    os.makedirs(md, exist_ok=True)
    lines = [HEADER.rstrip("\n"),
             f"# Closed cardboard box {LX:g} x {LY:g} x {LZ:g} m standing on a table.",
             "# Object frame: origin at the centre of the bottom face, x along the long side, z up.",
             "V1", "# 3D Points", "8                  # Number of points"]
    for k, p in enumerate(BOX_PTS):
        lines.append(f"{p[0]:<9g}{p[1]:<9g}{p[2]:<9g} # Point {k}")
    lines += ["# 3D Lines", "0                  # Number of lines",
              "# Faces from 3D lines", "0                  # Number of faces",
              "# Faces from 3D points (counter-clockwise seen from outside: outward normal)",
              "6                  # Number of faces"]
    for idx, tag in BOX_FACES:
        lines.append(f"4 {idx[0]} {idx[1]} {idx[2]} {idx[3]}          # {tag}")
    lines += ["# 3D cylinders", "0                  # Number of cylinders",
              "# 3D circles", "0                  # Number of circles", ""]
    with open(os.path.join(md, "box.cao"), "w") as f:
        f.write("\n".join(lines))

    xml = f"""<?xml version="1.0"?>
<!-- SPDX-License-Identifier: GPL-3.0-or-later. Tracker settings for the printed cardboard box sequence. -->
<conf>
  <ecm>
    <mask>
      <size>5</size>
      <nb_mask>180</nb_mask>
    </mask>
    <range>
      <tracking>10</tracking>
    </range>
    <contrast>
      <edge_threshold_type>1</edge_threshold_type>
      <edge_threshold>20</edge_threshold>
      <mu1>0.5</mu1>
      <mu2>0.5</mu2>
    </contrast>
    <sample>
      <step>4</step>
    </sample>
  </ecm>
  <klt>
    <mask_border>5</mask_border>
    <max_features>300</max_features>
    <window_size>5</window_size>
    <quality>0.015</quality>
    <min_distance>8</min_distance>
    <harris>0.01</harris>
    <size_block>3</size_block>
    <pyramid_lvl>3</pyramid_lvl>
  </klt>
  <camera>
    <u0>{CX:g}</u0>
    <v0>{CY:g}</v0>
    <px>{FX:g}</px>
    <py>{FY:g}</py>
  </camera>
  <face>
    <angle_appear>70</angle_appear>
    <angle_disappear>80</angle_disappear>
    <near_clipping>0.05</near_clipping>
    <far_clipping>2</far_clipping>
    <fov_clipping>1</fov_clipping>
  </face>
</conf>
"""
    with open(os.path.join(md, "box.xml"), "w") as f:
        f.write(xml)

    pts = [((-A, -B, LZ), "top corner, front-left"), ((A, -B, LZ), "top corner, front-right"),
           ((A, B, LZ), "top corner, back-right"), ((-A, -B, 0.0), "bottom corner, front-left")]
    init = [HEADER.rstrip("\n"),
            "# 3D points (object frame, metres) for a manual initialisation (not needed by the demo:",
            "# it starts by keypoint detection). Front = the y = -0.034 face (mosaic artwork).",
            f"{len(pts)}"]
    for p, what in pts:
        init.append(f"{p[0]:g} {p[1]:g} {p[2]:g}   # {what}")
    with open(os.path.join(md, "box.init"), "w") as f:
        f.write("\n".join(init) + "\n")


# ---- printable box (PDF) ------------------------------------------------------------------------------------
MM = 72.0 / 25.4
PRINT_TEXEL = 0.00015                              # 0.15 mm per texel = 169 dpi


def _srgb8(c):
    out = []
    for x in c:
        x = min(max(x / 0.86, 0.0), 1.0)           # paper white -> 1
        s = 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        out.append(int(round(s * 255)))
    return bytes(out)


def write_printable_pdf(path):
    """Two A4 pages (content kept inside the Letter area too): the five printed faces at true size,
    plus a blank bottom, with cut lines, dashed fold lines and glue tabs."""
    texs = build_textures(PRINT_TEXEL)
    names = [f[0] for f in FACES]
    imgs = {}
    for k, (nw, nh, px) in enumerate(texs):
        raw = bytearray()
        for j in range(nh):
            raw += b"".join(_srgb8(px[j * nw + i]) for i in range(nw))
        imgs[names[k]] = (nw, nh, zlib.compress(bytes(raw), 9))
    PW, PH = 210.0, 297.0
    pages = []

    def esc(t):
        return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    class Page:
        def __init__(self):
            self.ops, self.imgs = [], []

        def text(self, x, y, size, t, bold=False):  # y from the top of the sheet, mm
            self.ops.append(f"BT /{'F2' if bold else 'F1'} {size} Tf {x * MM:.2f} {(PH - y) * MM:.2f} Td ({esc(t)}) Tj ET")

        def line(self, x0, y0, x1, y1, dash=False, wdt=0.25):
            d = "[2 1.5] 0 d" if dash else "[] 0 d"
            self.ops.append(f"{d} {wdt * MM:.2f} w {x0 * MM:.2f} {(PH - y0) * MM:.2f} m {x1 * MM:.2f} {(PH - y1) * MM:.2f} l S")

        def poly(self, pts, fill=None):
            path = " ".join(f"{x * MM:.2f} {(PH - y) * MM:.2f} {'m' if i == 0 else 'l'}" for i, (x, y) in enumerate(pts))
            if fill:
                self.ops.append(f"{fill} rg [] 0 d 0.25 w {path} h B 0 0 0 rg")
            else:
                self.ops.append(f"[] 0 d {0.25 * MM:.2f} w {path} h S")

        def face(self, name, x, y, w, h):         # image with its top-left corner at (x, y) mm
            self.imgs.append(name)
            self.ops.append(f"q {w * MM:.3f} 0 0 {h * MM:.3f} {x * MM:.3f} {(PH - y - h) * MM:.3f} cm /Im_{name} Do Q")

        def tab(self, x0, y0, x1, y1, side, depth=10.0):
            """Glue tab on the edge (x0,y0)-(x1,y1), outward towards `side` (unit vector), trapezoid."""
            sx, sy = side
            ex, ey = x1 - x0, y1 - y0
            L = math.hypot(ex, ey)
            ux, uy = ex / L, ey / L
            ins = min(depth, L / 4)
            pts = [(x0, y0), (x0 + ux * ins + sx * depth, y0 + uy * ins + sy * depth),
                   (x1 - ux * ins + sx * depth, y1 - uy * ins + sy * depth), (x1, y1)]
            self.poly(pts, fill="0.93 0.93 0.93")
            self.line(x0, y0, x1, y1, dash=True)
            mx, my = (pts[1][0] + pts[2][0]) / 2 - sx * depth / 2, (pts[1][1] + pts[2][1]) / 2 - sy * depth / 2
            self.text(mx - 4, my + 1, 6, "glue")

    a, b, hh = LX * 1000, LY * 1000, LZ * 1000      # 165, 68, 80 mm
    # ---- sheet 1: top / front / bottom strip
    p = Page()
    x0, y0 = (PW - a) / 2, 40.0
    p.text(14, 18, 12, "Printed box for the ViSP JavaScript box tracking demo - sheet 1 of 2", bold=True)
    p.text(14, 24, 7.5, f"Print at 100 % (actual size, no 'fit to page') on A4 or Letter, thick paper or card. Box {a:g} x {b:g} x {hh:g} mm.")
    p.text(14, 28.5, 7.5, "Cut along solid lines, fold along dashed lines (printed side out). Check the scale bar: it must measure 100 mm.")
    p.face("top", x0, y0, a, b)
    p.face("front", x0, y0 + b, a, hh)
    p.poly([(x0, y0 + b + hh), (x0 + a, y0 + b + hh), (x0 + a, y0 + 2 * b + hh), (x0, y0 + 2 * b + hh)], fill="0.97 0.96 0.93")
    p.text(x0 + a / 2 - 12, y0 + b + hh + b / 2, 8, "BOTTOM (not printed)")
    p.poly([(x0, y0), (x0 + a, y0), (x0 + a, y0 + 2 * b + hh), (x0, y0 + 2 * b + hh)])
    p.line(x0, y0 + b, x0 + a, y0 + b, dash=True)
    p.line(x0, y0 + b + hh, x0 + a, y0 + b + hh, dash=True)
    p.text(x0 + a + 2, y0 + b / 2, 6.5, "TOP")
    p.text(x0 + a + 2, y0 + b + hh / 2, 6.5, "FRONT")
    p.text(x0 + a + 2, y0 + b + hh + b / 2, 6.5, "BOTTOM")
    p.text(x0 - 13, y0 + 3, 6.5, "back")
    p.text(x0 - 13, y0 + 6, 6.5, "edge")
    ys = y0 + 2 * b + hh + 12
    p.line(x0, ys, x0 + 100, ys, wdt=0.5)
    for k in range(11):
        p.line(x0 + 10 * k, ys - (2 if k % 5 else 3.5), x0 + 10 * k, ys, wdt=0.3)
    p.text(x0 + 103, ys + 1, 7, "100 mm")
    p.text(14, ys + 10, 7.5, "Assembly: fold the strip into a U (top, front, bottom). Sheet 2: glue the back face's tabs inside the free")
    p.text(14, ys + 14, 7.5, "edges of the top and bottom, then the two end faces (LEFT at the front face's left end, RIGHT at its right end;")
    p.text(14, ys + 18, 7.5, "their 'top' edge against the top face). The model is in data/box/model/box.cao (origin: bottom centre).")
    pages.append(p)
    # ---- sheet 2: back with tabs, left and right ends with tabs
    p = Page()
    p.text(14, 18, 12, "Printed box - sheet 2 of 2", bold=True)
    p.text(14, 24, 7.5, "Cut along solid lines (tabs included), fold tabs back along dashed lines, glue tabs inside the box.")
    x0, y0 = (PW - a) / 2, 44.0
    p.face("back", x0, y0, a, hh)
    p.poly([(x0, y0), (x0 + a, y0), (x0 + a, y0 + hh), (x0, y0 + hh)])
    p.tab(x0, y0, x0 + a, y0, (0, -1))
    p.tab(x0, y0 + hh, x0 + a, y0 + hh, (0, 1))
    p.text(x0, y0 - 13, 6.5, "BACK  (this edge: to the top face)")
    y1 = y0 + hh + 34
    for k, nm in enumerate(("left", "right")):
        x1 = PW / 2 - b - 18 + k * (b + 36)
        p.face(nm, x1, y1, b, hh)
        p.poly([(x1, y1), (x1 + b, y1), (x1 + b, y1 + hh), (x1, y1 + hh)])
        p.tab(x1, y1, x1 + b, y1, (0, -1))
        p.tab(x1, y1 + hh, x1 + b, y1 + hh, (0, 1))
        if nm == "left":
            p.tab(x1 + b, y1, x1 + b, y1 + hh, (1, 0))
        else:
            p.tab(x1, y1, x1, y1 + hh, (-1, 0))
        p.text(x1, y1 - 13, 6.5, f"{nm.upper()} end (top edge up)")
    p.text(14, y1 + hh + 24, 7.5, "The LEFT end's side tab and the RIGHT end's side tab glue inside the front face; the back face closes the box.")
    p.text(14, y1 + hh + 28.5, 7.5, "Artwork: procedural abstract patterns made by tools/asset_generators/box_gen.py (GPL-3.0-or-later). No text or logos.")
    pages.append(p)

    # ---- serialise
    objs = []

    def add(b):
        objs.append(b)
        return len(objs)

    cat = add(None)
    pages_id = add(None)
    f1 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    img_ids = {}
    for nm, (nw, nh, data) in imgs.items():
        img_ids[nm] = add(f"<< /Type /XObject /Subtype /Image /Width {nw} /Height {nh} /ColorSpace /DeviceRGB "
                          f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")
    kids = []
    for pg in pages:
        content = zlib.compress("\n".join(pg.ops).encode("latin-1"), 9)
        cid = add(f"<< /Length {len(content)} /Filter /FlateDecode >>\nstream\n".encode() + content + b"\nendstream")
        xo = " ".join(f"/Im_{n} {img_ids[n]} 0 R" for n in sorted(set(pg.imgs)))
        kids.append(add(f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {PW * MM:.2f} {PH * MM:.2f}] "
                        f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> /XObject << {xo} >> >> "
                        f"/Contents {cid} 0 R >>".encode()))
    objs[cat - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode()
    objs[pages_id - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for i, ob in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + ob + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root {cat} 0 R /Info << /Title (Printed box - ViSP JavaScript box tracking demo) "
            f"/Producer (tools/asset_generators/box_gen.py) >> >>\nstartxref\n{xref}\n%%EOF\n").encode()
    with open(path, "wb") as f:
        f.write(out)


# ---- main -----------------------------------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.normpath(os.path.join(here, "..", "..", "data", "box")))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--preview", help="only render --preview-frames (and the references) as PNG into this directory")
    ap.add_argument("--preview-frames", default="0")
    ap.add_argument("--jpeg-q", type=int, default=3, help="ffmpeg -q:v for frames/*.jpg (2 best .. 31)")
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--pdf-only", action="store_true", help="only write printable_box.pdf into --out")
    a = ap.parse_args()

    t0 = time.time()
    G.update(fps=a.fps, lut=bsg.tone_lut(), wood=bsg.build_wood(), smap=build_shadow_map(), tex=build_textures())
    print(f"textures + shadow map in {time.time() - t0:.1f} s", flush=True)

    look = "gblur=sigma=0.6,vignette=angle=PI/5,noise=c0s=4:c0f=t+u:c1s=2:c1f=t+u:c2s=2:c2f=t+u"

    def save_still(img, path):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                        "-i", "-", "-vf", look] + (["-q:v", "2"] if path.endswith(".jpg") else []) + [path],
                       input=img, check=True)

    ctx = mp.get_context("fork")
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        ids = [int(s) for s in a.preview_frames.split(",")]
        with ctx.Pool(min(a.workers, len(ids) + len(REF_VIEWS))) as pool:
            imgs = pool.map(render_frame, ids)
            refs = pool.map(render_ref, range(len(REF_VIEWS)))
        for i, img in zip(ids, imgs):
            save_still(img, os.path.join(a.preview, f"{i:04d}.png"))
        for k, img in enumerate(refs):
            save_still(img, os.path.join(a.preview, f"ref_{k}.png"))
        print(f"preview done in {time.time() - t0:.1f} s")
        return

    out = a.out
    os.makedirs(out, exist_ok=True)
    write_printable_pdf(os.path.join(out, "printable_box.pdf"))
    print(f"printable_box.pdf written ({time.time() - t0:.1f} s)", flush=True)
    if a.pdf_only:
        return
    write_model(out)
    fdir = os.path.join(out, "frames")
    rdir = os.path.join(out, "reference")
    os.makedirs(fdir, exist_ok=True)
    os.makedirs(rdir, exist_ok=True)
    for d in (fdir, rdir):
        for f in os.listdir(d):
            if f.endswith(".jpg"):
                os.remove(os.path.join(d, f))
    with ctx.Pool(min(a.workers, len(REF_VIEWS))) as pool:
        refs = pool.map(render_ref, range(len(REF_VIEWS)))
    for k, img in enumerate(refs):
        save_still(img, os.path.join(rdir, f"ref_{k}.jpg"))

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", f"{a.fps:g}", "-i", "-",
           "-filter_complex", f"[0:v]{look},split=2[a][b]",
           "-map", "[a]", "-q:v", str(a.jpeg_q), "-start_number", "0", os.path.join(fdir, "%04d.jpg"),
           "-map", "[b]", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-metadata", "title=Printed cardboard box test sequence",
           os.path.join(out, "video.mp4")]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t1 = time.time()
    with ctx.Pool(a.workers) as pool:
        for i, img in enumerate(pool.imap(render_frame, range(a.frames), chunksize=2)):
            ff.stdin.write(img)
            if i % 30 == 0:
                print(f"frame {i}/{a.frames}  {time.time() - t1:.1f} s", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    render_s = time.time() - t1

    rnd9 = lambda P: [[round(v, 9) for v in row] for row in P]
    poses = [pose_matrix(*camera_pose(i, a.fps)) for i in range(a.frames)]
    with open(os.path.join(out, "gt_poses.json"), "w") as f:
        json.dump({"format": "cMo per frame, 4x4 row-major, metres; object frame = model/box.cao frame",
                   "cMo": [rnd9(P) for P in poses]}, f)
    out_frames = [i for i in range(a.frames)
                  if PAN_HOLD[0] <= i / a.fps < PAN_HOLD[1]]
    man = {
        "name": "Printed cardboard box (rendered)",
        "frames": a.frames,
        "fps": a.fps,
        "video": "video.mp4",
        "color": {"width": W, "height": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY, "distortion": None,
                  "dir": "frames", "ext": "jpg",
                  "format": "8-bit sRGB JPEG, NNNN.jpg from 0000; pixel (j,i) centre at u=j, v=i"},
        "gt_poses": "gt_poses.json",
        "reference": [{"image": f"reference/ref_{k}.jpg", "cMo": rnd9(pose_matrix(*ref_pose(k))),
                       "view": {"azimuth_deg": v[0], "elevation_deg": v[1], "distance_m": v[2]}}
                      for k, v in enumerate(REF_VIEWS)],
        "reference_note": "views with known pose for keypoint learning (not frames of the sequence)",
        "box_out_of_view": {"seconds": list(PAN_HOLD), "frames": [out_frames[0], out_frames[-1]] if out_frames else []},
        "box_out_of_view_note": "the camera swings away and back; the box is fully outside the image in these frames",
        "model": {"dir": "model", "cao": "box.cao", "init": "box.init", "config_color": "box.xml",
                  "size_m": [LX, LY, LZ]},
        "faces": {"top": "pseudo-glyph rows + star emblem", "front (y=-0.034)": "rectangle mosaic",
                  "back (y=+0.034)": "scattered shapes", "left (x=-0.0825)": "block pattern + pseudo-glyphs",
                  "right (x=+0.0825)": "shapes + block pattern"},
        "generator": "tools/asset_generators/box_gen.py",
        "licence": "GPL-3.0-or-later (part of this repository; procedural content only)",
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
        f.write("\n")
    print(f"rendered {a.frames} frames in {render_s:.1f} s ({a.workers} workers); total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
