#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the two sample clips of the moving-edges demos (line and ellipse trackers).

  line.mp4     a sheet of paper on a wooden desk, with a thick dark marker line and a yellow ruler
               lying on it, filmed by a slowly moving hand-held-like camera
  ellipse.mp4  a white card with a dark round sticker (60 mm) and a coin, filmed by a camera that
               starts almost straight above and tilts down to about 55 degrees, so the sticker's
               outline goes from a near circle to a flat ellipse

Usage:
    python3 -I tools/asset_generators/me_samples_gen.py [--out data/me] [--frames 240] [--fps 30]
                                                       [--workers N] [--only line|ellipse]

Python 3 standard library + the ffmpeg command line tool (no numpy). Everything lies on the desk
plane, so each frame is that plane seen through a homography H = K [r1 r2 t]. The edges that the
demos track (paper, ruler, marker band, sticker) are rendered analytically in image space (the
image of a straight edge is a straight line, the image of a circle is a conic) with an anti-aliased
coverage clamp(0.5 - signed distance in px), sampled at pixel centres (u + 0.5, v + 0.5): pixel u
spans [u, u + 1), which is the convention under which ViSP's moving-edge positions match the drawn
geometry (see wasm/README.md). Textures (wood, paper grain, ruler ticks) are procedural, seeded.
Camera look (blur, vignetting, sensor noise, H.264) is added by ffmpeg; it does not move edges.

Outputs in --out, for NAME in line, ellipse:
    NAME.mp4 (H.264, keyframe every 15 frames for quick seeking), NAME.jpg (first frame),
    NAME.json (size, fps, frame count, camera, initial points for the page, ground truth per frame)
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

W, H = 640, 480
FX = FY = 600.0
CX, CY = 320.0, 240.0

# ---------------------------------------------------------------- small linear algebra (3x3) -----
def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_vec(A, x):
    return [A[0][0] * x[0] + A[0][1] * x[1] + A[0][2] * x[2],
            A[1][0] * x[0] + A[1][1] * x[1] + A[1][2] * x[2],
            A[2][0] * x[0] + A[2][1] * x[1] + A[2][2] * x[2]]


def transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def inv3(A):
    a, b, c = A[0]; d, e, f = A[1]; g, h, i = A[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def homography(target, dist, tilt, azim, roll):
    """Plane Z = 0 (mm, Z up) -> image. Camera at distance `dist` from `target`, `tilt` from vertical,
    seen from azimuth `azim`, rolled by `roll` about its optical axis (radians)."""
    st, ct = math.sin(tilt), math.cos(tilt)
    C = [target[0] + dist * st * math.cos(azim), target[1] + dist * st * math.sin(azim), dist * ct]
    z = norm([target[0] - C[0], target[1] - C[1], -C[2]])
    a = [-math.sin(azim), math.cos(azim), 0.0]               # horizontal, perpendicular to z
    b = cross(z, a)
    cr, sr = math.cos(roll), math.sin(roll)
    x = [cr * a[k] + sr * b[k] for k in range(3)]
    y = cross(z, x)                                           # x right, y down, z forward
    R = [x, y, z]
    t = [-sum(R[i][k] * C[k] for k in range(3)) for i in range(3)]
    K = [[FX, 0, CX], [0, FY, CY], [0, 0, 1]]
    M = [[R[0][0], R[0][1], t[0]], [R[1][0], R[1][1], t[1]], [R[2][0], R[2][1], t[2]]]
    return mat_mul(K, M)


def project(Hm, X, Y):
    p = mat_vec(Hm, [X, Y, 1.0])
    return p[0] / p[2], p[1] / p[2]


# ---------------------------------------------------------------- procedural textures -------------
def value_noise_grid(nx, ny, seed):
    rnd = random.Random(seed)
    return [[rnd.random() for _ in range(nx + 1)] for _ in range(ny + 1)]


def smooth_noise(grid, x, y):
    ny, nx = len(grid) - 1, len(grid[0]) - 1
    x = x % nx; y = y % ny
    i, j = int(x), int(y)
    fx, fy = x - i, y - j
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    i1, j1 = (i + 1) % (nx + 1), (j + 1) % (ny + 1)
    a = grid[j][i] + (grid[j][i1] - grid[j][i]) * fx
    b = grid[j1][i] + (grid[j1][i1] - grid[j1][i]) * fx
    return a + (b - a) * fy


class Texture:
    """RGB texture over the desk plane, 1 texel = `res` mm, origin at (x0, y0) mm; bilinear lookup."""

    def __init__(self, x0, y0, w, h, res):
        self.x0, self.y0, self.w, self.h, self.res = x0, y0, w, h, res
        self.r = [0.0] * (w * h); self.g = [0.0] * (w * h); self.b = [0.0] * (w * h)

    def sample(self, X, Y):
        x = (X - self.x0) / self.res; y = (Y - self.y0) / self.res
        if x < 0: x = 0.0
        if y < 0: y = 0.0
        if x > self.w - 1.001: x = self.w - 1.001
        if y > self.h - 1.001: y = self.h - 1.001
        i, j = int(x), int(y)
        fx, fy = x - i, y - j
        k = j * self.w + i
        w00 = (1 - fx) * (1 - fy); w10 = fx * (1 - fy); w01 = (1 - fx) * fy; w11 = fx * fy
        r, g, b, W_ = self.r, self.g, self.b, self.w
        return (r[k] * w00 + r[k + 1] * w10 + r[k + W_] * w01 + r[k + W_ + 1] * w11,
                g[k] * w00 + g[k + 1] * w10 + g[k + W_] * w01 + g[k + W_ + 1] * w11,
                b[k] * w00 + b[k + 1] * w10 + b[k + W_] * w01 + b[k + W_ + 1] * w11)


def make_wood(x0, y0, w_mm, h_mm, res, seed):
    """Planks along X, 110 mm wide, with growth rings, fine grain and per-plank tone."""
    tex = Texture(x0, y0, int(w_mm / res) + 2, int(h_mm / res) + 2, res)
    big = value_noise_grid(16, 16, seed)
    fine = value_noise_grid(64, 64, seed + 1)
    rnd = random.Random(seed + 2)
    planks = [(rnd.uniform(0.85, 1.12), rnd.uniform(0, 1000), rnd.uniform(-0.03, 0.03)) for _ in range(40)]
    for j in range(tex.h):
        Y = y0 + j * res
        p = int(math.floor((Y + 1000) / 110.0))
        tone, off, hue = planks[p % len(planks)]
        yin = (Y + 1000) % 110.0
        for i in range(tex.w):
            X = x0 + i * res
            n = smooth_noise(big, (X + off) / 90.0, Y / 25.0)
            ring = 0.5 + 0.5 * math.sin((Y * 0.9 + n * 14.0 + 3.0 * math.sin((X + off) / 140.0)) * 0.55)
            ring = ring ** 3
            g = smooth_noise(fine, (X + off) / 3.0, Y / 0.6)
            v = tone * (0.80 + 0.12 * ring - 0.10 * (g - 0.5))
            seam = min(yin, 110.0 - yin)
            if seam < 1.2:
                v *= 0.55 + 0.45 * seam / 1.2
            k = j * tex.w + i
            tex.r[k] = 150 * v * (1 + hue); tex.g[k] = 98 * v; tex.b[k] = 58 * v * (1 - hue)
    return tex


def make_grain(seed, n=128):
    """Tileable paper grain (one channel, around 1.0), 1 texel = 0.5 mm."""
    a = value_noise_grid(32, 32, seed)
    b = value_noise_grid(128, 128, seed + 1)
    return [[1.0 + 0.025 * (smooth_noise(a, i / 4.0, j / 4.0) - 0.5) + 0.03 * (smooth_noise(b, i, j) - 0.5)
             for i in range(n)] for j in range(n)]


# ---------------------------------------------------------------- analytic shapes in image space ---
def poly_lines(Hm, poly):
    """Convex polygon on the plane -> image half-plane lines (a, b, c), a*u + b*v + c < 0 inside,
    (a, b) unit, so a*u + b*v + c is the signed distance in px."""
    P = [project(Hm, X, Y) for X, Y in poly]
    cu = sum(p[0] for p in P) / len(P); cv = sum(p[1] for p in P) / len(P)
    L = []
    for k in range(len(P)):
        (u1, v1), (u2, v2) = P[k], P[(k + 1) % len(P)]
        a, b = v2 - v1, u1 - u2
        n = math.hypot(a, b)
        a, b = a / n, b / n
        c = -(a * u1 + b * v1)
        if a * cu + b * cv + c > 0:
            a, b, c = -a, -b, -c
        L.append((a, b, c))
    us = [p[0] for p in P]; vs = [p[1] for p in P]
    return L, (min(us) - 2, min(vs) - 2, max(us) + 2, max(vs) + 2)


def poly_cov(L, u, v):
    d = -1e9
    for a, b, c in L:
        s = a * u + b * v + c
        if s > d: d = s
    d = 0.5 - d
    return 0.0 if d <= 0 else (1.0 if d >= 1 else d)


def circle_conic(Hm, xc, yc, r):
    """Image conic of the circle (X-xc)^2 + (Y-yc)^2 = r^2: p^T C p < 0 inside."""
    Cw = [[1, 0, -xc], [0, 1, -yc], [-xc, -yc, xc * xc + yc * yc - r * r]]
    Hi = inv3(Hm)
    C = mat_mul(mat_mul(transpose(Hi), Cw), Hi)
    s = 1.0 / math.sqrt(abs(C[0][0] * C[1][1] - C[0][1] ** 2))
    C = [[x * s for x in row] for row in C]
    pts = [project(Hm, xc + r * math.cos(a), yc + r * math.sin(a)) for a in [k * math.pi / 32 for k in range(64)]]
    us = [p[0] for p in pts]; vs = [p[1] for p in pts]
    return C, (min(us) - 2, min(vs) - 2, max(us) + 2, max(vs) + 2)


def conic_sd(C, u, v):
    gu = C[0][0] * u + C[0][1] * v + C[0][2]
    gv = C[0][1] * u + C[1][1] * v + C[1][2]
    q = gu * u + gv * v + C[0][2] * u + C[1][2] * v + C[2][2]
    return q / (2.0 * math.hypot(gu, gv) + 1e-12)


def conic_cov(C, u, v):
    d = 0.5 - conic_sd(C, u, v)
    return 0.0 if d <= 0 else (1.0 if d >= 1 else d)


def ellipse_params(C):
    """Centre, semi-axes and major-axis angle (rad, image u axis towards v axis) of an image conic."""
    A, B, Cc = C[0][0], C[0][1], C[1][1]
    D, E, F = C[0][2], C[1][2], C[2][2]
    det = A * Cc - B * B
    uc = (B * E - Cc * D) / det
    vc = (B * D - A * E) / det
    k = D * uc + E * vc + F                                   # value at the centre (< 0)
    m00, m01, m11 = A / -k, B / -k, Cc / -k
    tr, dt = m00 + m11, m00 * m11 - m01 * m01
    disc = math.sqrt(max(0.0, tr * tr / 4 - dt))
    l1, l2 = tr / 2 - disc, tr / 2 + disc                     # l1 smaller -> major axis
    a, b = 1 / math.sqrt(l1), 1 / math.sqrt(l2)
    e = math.atan2(l1 - m00, m01) if abs(m01) > 1e-15 else (0.0 if m00 <= m11 else math.pi / 2)
    e = (e + math.pi / 2) % math.pi - math.pi / 2
    return uc, vc, a, b, e


def image_line(Hm, X1, Y1, X2, Y2):
    """Unit image line (a, b, c) through the images of two plane points, a*u + b*v + c = 0."""
    u1, v1 = project(Hm, X1, Y1); u2, v2 = project(Hm, X2, Y2)
    a, b = v2 - v1, u1 - u2
    n = math.hypot(a, b)
    a, b = a / n, b / n
    return a, b, -(a * u1 + b * v1)


def clip_line_to_image(a, b, c, margin=0.0):
    """The part of the line a*u + b*v + c = 0 inside [margin, W-margin] x [margin, H-margin]."""
    pts = []
    lo_u, hi_u, lo_v, hi_v = margin, W - margin, margin, H - margin
    if abs(b) > 1e-9:
        for u in (lo_u, hi_u):
            v = -(a * u + c) / b
            if lo_v <= v <= hi_v: pts.append((u, v))
    if abs(a) > 1e-9:
        for v in (lo_v, hi_v):
            u = -(b * v + c) / a
            if lo_u <= u <= hi_u: pts.append((u, v))
    return pts[:2]


# ---------------------------------------------------------------- scenes --------------------------
# Line scene (mm): A4 sheet 297 x 210 (landscape) centred at the origin, slightly rotated on the desk.
PAPER = (297.0, 210.0, math.radians(4.0))
MARKER = (-115.0, -8.0, 115.0, -8.0, 9.0)            # x1, y1, x2, y2, width: band centred on y = -8 mm
RULER = (-140.0, 36.0, 160.0, 36.0 + 30.0)           # x0, y0 (tracked edge, facing the line), x1, y1
# Ellipse scene: white card 150 x 110 mm, sticker radius 30 mm at the origin, coin radius 11.5 mm.
CARD = (150.0, 110.0, math.radians(-6.0))
STICKER = (0.0, 0.0, 30.0)
COIN = (52.0, 34.0, 11.5)


def rect(cx, cy, w, h, ang):
    c, s = math.cos(ang), math.sin(ang)
    return [(cx + c * x - s * y, cy + s * x + c * y) for x, y in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


def paper_to_desk(x, y, ang):
    c, s = math.cos(ang), math.sin(ang)
    return c * x - s * y, s * x + c * y


def jitter(t, seed, amp):
    """Hand shake: a sum of slow sines (smooth, deterministic)."""
    rnd = random.Random(seed)
    return sum(amp / (k + 1) * math.sin(2 * math.pi * rnd.uniform(0.25, 1.6) * (k + 1) * 0.5 * t + rnd.uniform(0, 6.3))
               for k in range(4))


def line_camera(k, n, fps):
    t = k / fps; s = k / max(1, n - 1)
    ease = 0.5 - 0.5 * math.cos(math.pi * s)
    tx = -35.0 + 70.0 * ease + jitter(t, 11, 2.0)
    ty = 6.0 + 10.0 * math.sin(math.pi * s) + jitter(t, 12, 1.5)
    dist = 390.0 - 70.0 * ease + jitter(t, 13, 4.0)
    tilt = math.radians(14.0 + 18.0 * math.sin(math.pi * s * 0.9) + jitter(t, 14, 0.8))
    azim = math.radians(-100.0 + 25.0 * ease)
    roll = math.radians(-6.0 + 20.0 * ease + jitter(t, 15, 0.7))
    return homography((tx, ty), dist, tilt, azim, roll)


def ellipse_camera(k, n, fps):
    t = k / fps; s = k / max(1, n - 1)
    tilt_deg = 6.0 + 49.0 * (0.5 - 0.5 * math.cos(math.pi * min(1.0, s / 0.75))) - 14.0 * max(0.0, (s - 0.75) / 0.25) ** 2
    tilt = math.radians(tilt_deg + jitter(t, 21, 0.6))
    azim = math.radians(-90.0 + 50.0 * s)
    roll = math.radians(4.0 * math.sin(2 * math.pi * s) + jitter(t, 22, 0.8))
    tx = jitter(t, 23, 3.0); ty = 4.0 * math.sin(math.pi * s) + jitter(t, 24, 3.0)
    dist = 300.0 + 20.0 * math.sin(math.pi * s) + jitter(t, 25, 4.0)
    return homography((tx, ty), dist, tilt, azim, roll)


_WOOD = None
_GRAIN = None


def _init_worker(seed):
    global _WOOD, _GRAIN
    _WOOD = make_wood(-420.0, -340.0, 840.0, 680.0, 1.0, seed)
    _GRAIN = make_grain(seed + 10)


def light(X, Y):
    """Soft desk lamp from the upper left plus room light."""
    dx, dy = X + 160.0, Y + 120.0
    return 0.78 + 0.30 * math.exp(-(dx * dx + dy * dy) / (2 * 260.0 ** 2))


def render_frame(args):
    scene, Hm = args
    Hi = inv3(Hm)
    wood, grain = _WOOD, _GRAIN
    if scene == "line":
        pw, ph, pa = PAPER
        sheet, sheet_bb = poly_lines(Hm, rect(0, 0, pw, ph, pa))
        x1, y1, x2, y2, mw = MARKER
        mk = [paper_to_desk(x, y, pa) for x, y in ((x1, y1 - mw / 2), (x2, y2 - mw / 2), (x2, y2 + mw / 2), (x1, y1 + mw / 2))]
        band, band_bb = poly_lines(Hm, mk)
        rx0, ry0, rx1, ry1 = RULER
        rl = [paper_to_desk(x, y, pa) for x, y in ((rx0, ry0), (rx1, ry0), (rx1, ry1), (rx0, ry1))]
        ruler, ruler_bb = poly_lines(Hm, rl)
        sh = [paper_to_desk(x, y, pa) for x, y in ((rx0 + 1.5, ry1 - 1), (rx1 + 1.5, ry1 - 1), (rx1 + 1.5, ry1 + 2.2), (rx0 + 1.5, ry1 + 2.2))]
        shadow, shadow_bb = poly_lines(Hm, sh)
        ca, sa = math.cos(-pa), math.sin(-pa)
    else:
        cw, ch, cang = CARD
        sheet, sheet_bb = poly_lines(Hm, rect(-10, 4, cw, ch, cang))
        stk, stk_bb = circle_conic(Hm, *STICKER)
        coin, coin_bb = circle_conic(Hm, *COIN)
        rim, _ = circle_conic(Hm, COIN[0], COIN[1], COIN[2] - 1.0)
        csh, csh_bb = circle_conic(Hm, COIN[0] + 0.9, COIN[1] + 0.9, COIN[2] + 0.4)
    out = bytearray(W * H * 3)
    o = 0
    h00, h01, h02 = Hi[0]; h10, h11, h12 = Hi[1]; h20, h21, h22 = Hi[2]
    for i in range(H):
        v = i + 0.5
        for j in range(W):
            u = j + 0.5
            w_ = h20 * u + h21 * v + h22
            X = (h00 * u + h01 * v + h02) / w_
            Y = (h10 * u + h11 * v + h12) / w_
            r, g, b = wood.sample(X, Y)
            if sheet_bb[0] <= u <= sheet_bb[2] and sheet_bb[1] <= v <= sheet_bb[3]:
                cv = poly_cov(sheet, u, v)
                if cv > 0:
                    gi = grain[int((X * 2.0) % 128)][int((Y * 2.0) % 128)]
                    pr, pg, pb = 238 * gi, 236 * gi, 228 * gi
                    if scene == "line":
                        if shadow_bb[0] <= u <= shadow_bb[2] and shadow_bb[1] <= v <= shadow_bb[3]:
                            s = poly_cov(shadow, u, v)
                            if s > 0:
                                f = 1 - 0.28 * s
                                pr *= f; pg *= f; pb *= f
                        if ruler_bb[0] <= u <= ruler_bb[2] and ruler_bb[1] <= v <= ruler_bb[3]:
                            s = poly_cov(ruler, u, v)
                            if s > 0:
                                # ruler coordinates: x along it, y from the tracked edge
                                xr = ca * X - sa * Y; yr = sa * X + ca * Y - RULER[1]
                                qr, qg, qb = 226.0, 186.0, 70.0
                                mm = (xr - RULER[0]) % 10.0
                                tick = 7.0 if mm < 0.35 else (5.0 if abs(mm - 5.0) < 0.17 else (3.5 if (mm % 1.0) < 0.17 else 0))
                                if tick and yr > 30.0 - tick:
                                    qr, qg, qb = 50.0, 45.0, 30.0
                                qr *= 1 - 0.05 * yr / 30.0; qg *= 1 - 0.05 * yr / 30.0
                                pr += (qr - pr) * s; pg += (qg - pg) * s; pb += (qb - pb) * s
                        if band_bb[0] <= u <= band_bb[2] and band_bb[1] <= v <= band_bb[3]:
                            s = poly_cov(band, u, v)
                            if s > 0:
                                q = 0.92 + 0.16 * (gi - 1.0) * 4
                                pr += (34 * q - pr) * s; pg += (36 * q - pg) * s; pb += (46 * q - pb) * s
                    else:
                        if csh_bb[0] <= u <= csh_bb[2] and csh_bb[1] <= v <= csh_bb[3]:
                            s = 0.5 - conic_sd(csh, u, v) / 3.0
                            if s > 0:
                                f = 1 - 0.25 * min(1.0, s)
                                pr *= f; pg *= f; pb *= f
                        if coin_bb[0] <= u <= coin_bb[2] and coin_bb[1] <= v <= coin_bb[3]:
                            s = conic_cov(coin, u, v)
                            if s > 0:
                                inner = conic_cov(rim, u, v)
                                dx, dy = X - COIN[0], Y - COIN[1]
                                sh_ = 0.85 + 0.25 * (dx - dy) / (COIN[2] * 1.5) + 0.05 * math.sin(math.hypot(dx, dy) * 2.1)
                                f = sh_ * (0.78 + 0.22 * inner)
                                pr += (200 * f - pr) * s; pg += (172 * f - pg) * s; pb += (110 * f - pb) * s
                        if stk_bb[0] <= u <= stk_bb[2] and stk_bb[1] <= v <= stk_bb[3]:
                            s = conic_cov(stk, u, v)
                            if s > 0:
                                q = 1.0 + (gi - 1.0) * 3
                                pr += (28 * q - pr) * s; pg += (44 * q - pg) * s; pb += (92 * q - pb) * s
                    r += (pr - r) * cv; g += (pg - g) * cv; b += (pb - b) * cv
            L = light(X, Y)
            r *= L; g *= L; b *= L
            out[o] = 255 if r > 255 else int(r)
            out[o + 1] = 255 if g > 255 else int(g)
            out[o + 2] = 255 if b > 255 else int(b)
            o += 3
    return bytes(out)


# ---------------------------------------------------------------- ground truth, initial points ----
def line_truth(Hm):
    """ViSP-convention line of each tracked edge: i*cos(theta) + j*sin(theta) = rho, i = v, j = u,
    plus the visible end points (where the edge leaves the paper/ruler or the image)."""
    pa = PAPER[2]
    x1, y1, x2, y2, mw = MARKER
    res = {}
    edges = {"marker": (x1, y1 - mw / 2, x2, y2 - mw / 2), "ruler": (RULER[0], RULER[1], RULER[2], RULER[1])}
    for name, (ax, ay, bx, by) in edges.items():
        A = paper_to_desk(ax, ay, pa); B = paper_to_desk(bx, by, pa)
        a, b, c = image_line(Hm, A[0], A[1], B[0], B[1])
        # a*u + b*v + c = 0  ->  v*cos + u*sin = rho
        theta = math.atan2(a, b); rho = -c
        res[name] = {"a": a, "b": b, "c": c, "rho": rho, "theta": theta,
                     "ends": [project(Hm, *A), project(Hm, *B)]}
    return res


def segment_in_image(p, q, margin):
    """Clip segment p-q to the image shrunk by `margin` (Liang-Barsky)."""
    (u0, v0), (u1, v1) = p, q
    du, dv = u1 - u0, v1 - v0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-du, u0 - margin), (du, W - margin - u0), (-dv, v0 - margin), (dv, H - margin - v0)):
        if pp == 0:
            if qq < 0: return None
            continue
        r = qq / pp
        if pp < 0: t0 = max(t0, r)
        else: t1 = min(t1, r)
    if t0 > t1: return None
    return (u0 + t0 * du, v0 + t0 * dv), (u0 + t1 * du, v0 + t1 * dv)


def build_json(scene, homs, fps, name):
    n = len(homs)
    meta = {
        "about": "Moving-edges sample clip rendered by tools/asset_generators/me_samples_gen.py (own procedural "
                 "content, GPL-3.0-or-later). Pixel coordinates (u, v) = (column, row); pixel u spans [u, u + 1) "
                 "(edges were rendered at pixel centres u + 0.5), the convention of wasm/visp_mbt.js MeLine / MeEllipse.",
        "video": name + ".mp4", "first_frame": name + ".jpg", "width": W, "height": H, "fps": fps, "frames": n,
        "camera": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
    }
    if scene == "line":
        g0 = line_truth(homs[0])
        targets = []
        for key, label in (("marker", "upper edge of the marker line"), ("ruler", "edge of the ruler")):
            seg = segment_in_image(*g0[key]["ends"], margin=30)
            (u1, v1), (u2, v2) = seg
            # two points 15 % in from each visible end
            p1 = (u1 + 0.15 * (u2 - u1), v1 + 0.15 * (v2 - v1)); p2 = (u1 + 0.85 * (u2 - u1), v1 + 0.85 * (v2 - v1))
            targets.append({"id": key, "label": label, "points": [round(p1[0], 2), round(p1[1], 2), round(p2[0], 2), round(p2[1], 2)]})
        meta["targets"] = targets
        meta["me"] = {"range": 12, "threshold": 20, "sampleStep": 6, "maskSize": 5}
        meta["truth"] = {"note": "per frame, for each target: [rho, theta] in ViSP's convention i*cos(theta) + j*sin(theta) = rho "
                                 "(i = v row, j = u column; theta in rad)"}
        for key in ("marker", "ruler"):
            meta["truth"][key] = []
        for Hm in homs:
            g = line_truth(Hm)
            for key in ("marker", "ruler"):
                meta["truth"][key].append([round(g[key]["rho"], 3), round(g[key]["theta"], 5)])
    else:
        C0, _ = circle_conic(homs[0], *STICKER)
        xc, yc, r = STICKER
        pts = []
        for k in range(5):
            a = 0.4 + k * 2 * math.pi / 5
            u, v = project(homs[0], xc + r * math.cos(a), yc + r * math.sin(a))
            pts += [round(u, 2), round(v, 2)]
        meta["targets"] = [{"id": "sticker", "label": "outline of the round sticker", "points": pts}]
        meta["me"] = {"range": 12, "threshold": 20, "sampleStep": 5, "maskSize": 5}
        meta["truth"] = {"note": "per frame: [uc, vc, a, b, e] of the sticker outline (centre px, semi-axes px, "
                                 "major-axis angle rad from the u axis towards v)", "sticker": []}
        for Hm in homs:
            C, _ = circle_conic(Hm, *STICKER)
            meta["truth"]["sticker"].append([round(x, 4) for x in ellipse_params(C)])
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/me")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--only", choices=["line", "ellipse"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    look = "gblur=sigma=0.7,vignette=angle=PI/5,noise=c0s=5:c0f=t+u:c1s=2:c1f=t+u:c2s=2:c2f=t+u"
    with mp.Pool(a.workers, initializer=_init_worker, initargs=(a.seed,)) as pool:
        for scene in ("line", "ellipse"):
            if a.only and a.only != scene:
                continue
            cam = line_camera if scene == "line" else ellipse_camera
            homs = [cam(k, a.frames, a.fps) for k in range(a.frames)]
            mp4 = os.path.join(a.out, scene + ".mp4")
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                   "-r", str(a.fps), "-i", "-", "-vf", look, "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf),
                   "-g", "15", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4]
            ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            t0 = time.time()
            for k, buf in enumerate(pool.imap(render_frame, [(scene, Hm) for Hm in homs], chunksize=1)):
                ff.stdin.write(buf)
                if k % 20 == 0:
                    print(f"{scene}: frame {k}/{a.frames}  {time.time() - t0:.0f} s", flush=True)
            ff.stdin.close()
            if ff.wait():
                sys.exit("ffmpeg failed")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-frames:v", "1", "-q:v", "2",
                            os.path.join(a.out, scene + ".jpg")], check=True)
            with open(os.path.join(a.out, scene + ".json"), "w") as f:
                json.dump(build_json(scene, homs, a.fps, scene), f, separators=(",", ":"))
            print(f"{scene}: done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
