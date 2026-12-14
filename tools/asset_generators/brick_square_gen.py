#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the "toy-brick square" test sequence used by the brick square tracking demo.

Four 2x4 toy bricks (each a different solid colour) lie flat on a wooden table and form a closed
square ring (pinwheel layout, 48 x 48 mm outside, 16 x 16 mm hole). A hand-held-like camera orbits
the ring. Everything is our own procedural content: geometry, plastic shading, wood texture, light.

Usage:
    python3 -I tools/asset_generators/brick_square_gen.py [--out data/bricks] [--frames 300] [--fps 30]
                                                         [--workers N] [--preview DIR --preview-frames 0,150]

Python 3 standard library + the ffmpeg command line tool. No numpy: a small software rasteriser
(z-buffer, 3x3 supersampled brick layer, flat/smooth Lambert + Blinn-Phong plastic, cast soft
shadow on the table, studs as 24-sided cylinders). Camera look (blur, vignetting, sensor noise) is
added by ffmpeg filters, which do not move edges, so the ground-truth poses stay exact.

Outputs in --out:
    model/brick-square.cao, model/brick_parts/brick-2x4.cao, model/brick-square.xml, model/brick-square.init
    frames/NNNN.jpg, video.mp4 (H.264), gt_poses.json, manifest.json

Conventions (same as ViSP):
  * Object frame = CAO model frame: origin at the centre of the ring on the table, z up, bricks in z >= 0.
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

W, H = 640, 480
FX = FY = 600.0
CX, CY = 320.0, 240.0

# ---- geometry (metres) --------------------------------------------------------------------------
BX, BY, BZ = 0.032, 0.016, 0.0096          # 2x4 brick body without studs
STUD_R, STUD_H, STUD_PITCH = 0.0024, 0.0017, 0.008
STUD_SEGS = 24
HALF = 0.024                                 # half side of the square ring

# Brick placements in the ring: brick frame origin = body corner (0,0,0), body in [0,BX]x[0,BY]x[0,BZ].
# Rotation about the object z axis, then translation. Albedo in linear RGB.
BRICKS = [
    # name, colour, albedo (linear), rot z (deg), translation
    ("A", "red",    (0.62, 0.025, 0.02), 0,   (-HALF, -HALF, 0.0)),
    ("B", "yellow", (0.85, 0.52, 0.015), 90,  (HALF, -HALF, 0.0)),
    ("C", "blue",   (0.012, 0.07, 0.42), 180, (HALF, HALF, 0.0)),
    ("D", "green",  (0.04, 0.33, 0.06), -90,  (-HALF, HALF, 0.0)),
]

# Brick box: 8 vertices and 6 faces (4-point polygons, counter-clockwise seen from outside, so that
# (v1-v0) x (v2-v1) is the outward normal, as in ViSP's teabox.cao).
BOX_PTS = [(0, 0, 0), (BX, 0, 0), (BX, BY, 0), (0, BY, 0),
           (0, 0, BZ), (BX, 0, BZ), (BX, BY, BZ), (0, BY, BZ)]
BOX_FACES = [((0, 3, 2, 1), "bottom"), ((4, 5, 6, 7), "top"), ((0, 1, 5, 4), "front"),
             ((3, 7, 6, 2), "back"), ((0, 4, 7, 3), "left"), ((1, 2, 6, 5), "right")]

# ---- light / material -----------------------------------------------------------------------------
def _norm(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


LIGHT = _norm((-0.30, -0.40, 0.87))         # direction towards the key light (object frame)
AMB, KD = 0.45, 0.75                         # sky ambient, key light (soft indoor light)
KS1, P1, KS2, P2 = 0.22, 90.0, 0.03, 12.0     # plastic specular lobes
LIGHT_POS = tuple(0.65 * c for c in LIGHT)   # highlights use a lamp at 65 cm (shadows: parallel light)
EXPOSURE = 0.95

TEX_N, TEX_RES = 1024, 0.0005                # wood tile: 1024 texels of 0.5 mm, mirrored
SM_HALF, SM_RES = 0.05, 0.0005               # baked shadow/AO map over [-5 cm, 5 cm]^2
SM_N = int(round(2 * SM_HALF / SM_RES))
SS = 3                                        # brick layer supersampling (SS x SS per pixel)


# ---- small linear algebra -----------------------------------------------------------------------
def rotz(deg):
    a = math.radians(deg)
    c, s = round(math.cos(a), 12), round(math.sin(a), 12)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def mv(M, p):
    return (M[0][0] * p[0] + M[0][1] * p[1] + M[0][2] * p[2],
            M[1][0] * p[0] + M[1][1] * p[1] + M[1][2] * p[2],
            M[2][0] * p[0] + M[2][1] * p[1] + M[2][2] * p[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def brick_to_obj(k, p):
    _, _, _, ang, t = BRICKS[k]
    q = mv(rotz(ang), p)
    return (q[0] + t[0], q[1] + t[1], q[2] + t[2])


# ---- scene -------------------------------------------------------------------------------------------
def build_scene():
    """Triangles in the object frame + boxes / studs for shadow rays."""
    tris = []   # (p0, p1, p2, n, kind, axis, albedo, brick, tag)
    boxes, studs = [], []
    for k, (_, _, alb, _, _) in enumerate(BRICKS):
        P = [brick_to_obj(k, p) for p in BOX_PTS]
        xs, ys = [p[0] for p in P], [p[1] for p in P]
        boxes.append((min(xs), max(xs), min(ys), max(ys), 0.0, BZ))
        centre = (sum(xs) / 8, sum(ys) / 8, BZ / 2)
        for idx, tag in BOX_FACES:
            q = [P[i] for i in idx]
            n = _norm(cross(sub(q[1], q[0]), sub(q[2], q[1])))
            fc = tuple(sum(p[i] for p in q) / 4 for i in range(3))
            assert dot(n, sub(fc, centre)) > 0, "face normal must point outwards"
            if tag == "bottom":
                continue  # lies on the table, never visible
            inner = abs(fc[0]) < HALF - 1e-6 and abs(fc[1]) < HALF - 1e-6 and tag != "top"
            tg = "inner" if inner else ("top" if tag == "top" else "side")
            tris.append((q[0], q[1], q[2], n, 0, None, alb, k, tg))
            tris.append((q[0], q[2], q[3], n, 0, None, alb, k, tg))
        for i in range(4):
            for j in range(2):
                a = brick_to_obj(k, (STUD_PITCH / 2 + STUD_PITCH * i, STUD_PITCH / 2 + STUD_PITCH * j, 0))
                ax, ay = a[0], a[1]
                studs.append((ax, ay))
                z0, z1 = BZ, BZ + STUD_H
                ring = [(ax + STUD_R * math.cos(2 * math.pi * s / STUD_SEGS),
                         ay + STUD_R * math.sin(2 * math.pi * s / STUD_SEGS)) for s in range(STUD_SEGS)]
                for s in range(STUD_SEGS):
                    (x0, y0), (x1, y1) = ring[s], ring[(s + 1) % STUD_SEGS]
                    b0, b1, t1, t0 = (x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)
                    n = _norm(cross(sub(b1, b0), sub(t1, b1)))
                    tris.append((b0, b1, t1, n, 1, (ax, ay), alb, k, "stud"))
                    tris.append((b0, t1, t0, n, 1, (ax, ay), alb, k, "stud"))
                    tris.append(((ax, ay, z1), t0, t1, (0.0, 0.0, 1.0), 0, None, alb, k, "studtop"))
    return tris, boxes, studs


def occluded(px, py, pz, lx, ly, lz, boxes, studs):
    """True if the ray p + s*l (s > 0) hits a brick body or a stud."""
    ilx, ily, ilz = 1.0 / lx, 1.0 / ly, 1.0 / lz
    for (x0, x1, y0, y1, z0, z1) in boxes:
        ta, tb = (x0 - px) * ilx, (x1 - px) * ilx
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(0.0, ta), tb
        ta, tb = (y0 - py) * ily, (y1 - py) * ily
        if ta > tb:
            ta, tb = tb, ta
        if ta > t0:
            t0 = ta
        if tb < t1:
            t1 = tb
        if t0 > t1:
            continue
        ta, tb = (z0 - pz) * ilz, (z1 - pz) * ilz
        if ta > t0:
            t0 = ta
        if tb < t1:
            t1 = tb
        if t0 <= t1 and t1 > 1e-9:
            return True
    z0, z1 = BZ, BZ + STUD_H
    if pz >= z1:
        return False
    s0 = max(0.0, (z0 - pz) * ilz)
    s1 = (z1 - pz) * ilz
    reach = s1 * math.hypot(lx, ly) + STUD_R
    l2 = lx * lx + ly * ly
    r2 = STUD_R * STUD_R
    for (ax, ay) in studs:
        qx, qy = px - ax, py - ay
        if abs(qx) > reach or abs(qy) > reach:
            continue
        s = -(qx * lx + qy * ly) / l2
        s = s0 if s < s0 else (s1 if s > s1 else s)
        dx, dy = qx + s * lx, qy + s * ly
        if dx * dx + dy * dy <= r2:
            return True
    return False


# ---- procedural wood --------------------------------------------------------------------------------
def build_wood(seed=7):
    """Mirror-tiled oak-like tabletop, linear RGB, plus a 4x coarser copy (cheap mip level)."""
    rnd = random.Random(seed)
    n = TEX_N
    G = 32  # warp lattice
    lat = [[rnd.uniform(-1, 1) for _ in range(G + 1)] for _ in range(G + 1)]
    lat2 = [[rnd.uniform(-1, 1) for _ in range(G + 1)] for _ in range(G + 1)]

    def smooth(a):
        return a * a * (3 - 2 * a)

    def vnoise(L, x, y):
        ix, iy = int(x), int(y)
        fx, fy = smooth(x - ix), smooth(y - iy)
        ix %= G
        iy %= G
        a = L[ix][iy] + (L[ix + 1][iy] - L[ix][iy]) * fx
        b = L[ix][iy + 1] + (L[ix + 1][iy + 1] - L[ix][iy + 1]) * fx
        return a + (b - a) * fy

    C = 128  # warp sampled every 8 texels then bilinear
    warp = [[0.0] * (C + 1) for _ in range(C + 1)]
    tone = [[1.0] * (C + 1) for _ in range(C + 1)]
    for gi in range(C + 1):
        for gj in range(C + 1):
            x, y = gi * 8 * TEX_RES, gj * 8 * TEX_RES
            warp[gi][gj] = (0.0070 * vnoise(lat, x / 0.11, y / 0.030)
                            + 0.0020 * vnoise(lat2, x / 0.035, y / 0.010))
            tone[gi][gj] = 1.0 + 0.07 * vnoise(lat2, x / 0.06 + 7.3, y / 0.02 + 3.1)
    plank_w = 256
    planks = []
    for p in range(n // plank_w):
        tint = rnd.uniform(0.90, 1.08)
        planks.append((rnd.uniform(0.006, 0.010), rnd.uniform(0, 1), tint,
                       (0.58 * tint, 0.36 * tint * rnd.uniform(0.97, 1.03), 0.19 * tint)))
    streak = [rnd.uniform(-1, 1) for _ in range(4 * n)]
    streak = [(streak[i - 1] + 2 * streak[i] + streak[(i + 1) % len(streak)]) / 4 for i in range(len(streak))]
    R = [0.0] * (n * n)
    Gc = [0.0] * (n * n)
    B = [0.0] * (n * n)
    for j in range(n):
        p = j // plank_w
        spacing, off, tint, base = planks[p]
        seam = 0.72 if j % plank_w in (0, plank_w - 1) else 1.0
        y = j * TEX_RES
        gj, fj = j >> 3, (j & 7) / 8.0
        for i in range(n):
            gi, fi = i >> 3, (i & 7) / 8.0
            w0 = warp[gi][gj] + (warp[gi + 1][gj] - warp[gi][gj]) * fi
            w1 = warp[gi][gj + 1] + (warp[gi + 1][gj + 1] - warp[gi][gj + 1]) * fi
            wv = w0 + (w1 - w0) * fj
            tn = tone[gi][gj]
            r = (y + wv) / spacing + off
            r -= math.floor(r)
            g = r ** 6
            st = streak[int((y + 0.6 * wv) / TEX_RES * 2.0) % len(streak)]
            f = seam * tn * (1.0 - 0.22 * g - 0.04 * st) * (1.0 + rnd.uniform(-0.025, 0.025))
            k = j * n + i
            R[k], Gc[k], B[k] = base[0] * f, base[1] * f, base[2] * f
    m = n // 4
    R2, G2, B2 = [0.0] * (m * m), [0.0] * (m * m), [0.0] * (m * m)
    for j in range(m):
        for i in range(m):
            sr = sg = sb = 0.0
            for dj in range(4):
                row = (4 * j + dj) * n + 4 * i
                for di in range(4):
                    sr += R[row + di]
                    sg += Gc[row + di]
                    sb += B[row + di]
            R2[j * m + i], G2[j * m + i], B2[j * m + i] = sr / 16, sg / 16, sb / 16
    return (R, Gc, B), (R2, G2, B2)


def build_shadow_map(boxes, studs):
    """Table lighting factor AMB*ao + KD*cos*visibility over [-SM_HALF, SM_HALF]^2 (soft key light)."""
    # area light: disc of directions around LIGHT
    up = (0.0, 0.0, 1.0)
    e1 = _norm(cross(LIGHT, up))
    e2 = cross(LIGHT, e1)
    samples = []
    NS = 32
    for s in range(NS):
        r = 0.22 * math.sqrt((s + 0.5) / NS)  # large lamp: soft penumbra
        a = s * 2.399963
        samples.append(_norm(tuple(LIGHT[i] + r * (math.cos(a) * e1[i] + math.sin(a) * e2[i]) for i in range(3))))
    lit = KD * LIGHT[2]
    out = [AMB + lit] * (SM_N * SM_N)
    reach = (BZ + STUD_H) * 1.6
    for j in range(SM_N):
        y = -SM_HALF + (j + 0.5) * SM_RES
        for i in range(SM_N):
            x = -SM_HALF + (i + 0.5) * SM_RES
            ax, ay = abs(x), abs(y)
            if ax < 0.008 and ay < 0.008:
                dist = min(0.008 - ax, 0.008 - ay)
            elif ax <= HALF and ay <= HALF:
                continue  # under a brick
            else:
                dist = math.hypot(max(ax - HALF, 0.0), max(ay - HALF, 0.0))
            ao = 1.0 - 0.55 * math.exp(-dist / 0.0025)
            if ax < 0.008 and ay < 0.008:
                ao *= 0.80  # the hole sees less sky
            vis = 1.0
            if x > -HALF - 0.002 and y > -HALF - 0.002 and x < HALF + reach and y < HALF + reach:
                hit = 0
                for (lx, ly, lz) in samples:
                    if occluded(x, y, 0.0, lx, ly, lz, boxes, studs):
                        hit += 1
                vis = 1.0 - hit / NS
            out[j * SM_N + i] = AMB * ao + lit * vis
    return out


# ---- camera trajectory ------------------------------------------------------------------------------
def camera_pose(i, fps):
    """cMo (3x3 R, t) of frame i: smooth orbit + hand-held wobble, all deterministic."""
    tau = i / fps
    T = 10.0
    sweep = 0.5 - 0.5 * math.cos(math.pi * min(tau / T, 1.0))
    az = math.radians(-35.0 + 170.0 * sweep + 6.0 * math.sin(2 * math.pi * tau / 4.3))
    el = math.radians(52.0 + 11.0 * math.sin(2 * math.pi * tau / 7.1 + 0.4))
    r = 0.275 + 0.025 * math.sin(2 * math.pi * tau / 6.3 + 1.0)
    jit = lambda a, f, ph: a * math.sin(2 * math.pi * f * tau + ph)
    C = (r * math.cos(el) * math.cos(az) + jit(0.0012, 1.3, 0.2) + jit(0.0006, 3.1, 1.1),
         r * math.cos(el) * math.sin(az) + jit(0.0012, 1.7, 2.0) + jit(0.0006, 2.7, 0.3),
         r * math.sin(el) + jit(0.0010, 1.1, 0.9))
    tgt = (0.006 * math.sin(2 * math.pi * tau / 4.1) + jit(0.0009, 2.3, 0.5),
           0.006 * math.cos(2 * math.pi * tau / 5.3) + jit(0.0009, 1.9, 1.7),
           0.004)
    z = _norm(sub(tgt, C))
    x = _norm(cross(z, (0.0, 0.0, 1.0)))
    y = cross(z, x)
    roll = math.radians(5.0 * math.sin(2 * math.pi * tau / 3.7) + jit(0.4, 2.9, 0.1))
    cr, sr = math.cos(roll), math.sin(roll)
    x, y = (tuple(cr * x[k] + sr * y[k] for k in range(3)), tuple(-sr * x[k] + cr * y[k] for k in range(3)))
    R = (x, y, z)  # rows = camera axes in the object frame -> cRo
    t = tuple(-dot(R[k], C) for k in range(3))
    return R, t


def pose_matrix(R, t):
    return [[R[0][0], R[0][1], R[0][2], t[0]], [R[1][0], R[1][1], R[1][2], t[1]],
            [R[2][0], R[2][1], R[2][2], t[2]], [0.0, 0.0, 0.0, 1.0]]


# ---- rendering -----------------------------------------------------------------------------------------
G = {}  # shared (fork) scene data


def tone_lut():
    lut = bytearray(2049)
    for k in range(2049):
        x = k / 1024.0 * EXPOSURE
        if x > 0.8:
            x = 0.8 + 0.2 * (1.0 - math.exp(-(x - 0.8) / 0.2))
        x = min(max(x, 0.0), 1.0)
        s = 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        lut[k] = int(round(s * 255))
    return bytes(lut)


def shade(tri, P, Co):
    p0, _, _, n, kind, axis, alb, _, tag = tri
    if kind == 1:
        N = _norm((P[0] - axis[0], P[1] - axis[1], 0.0))
    else:
        N = n
    V = _norm(sub(Co, P))
    L = LIGHT
    ndl = dot(N, L)
    vis = 0.0
    if ndl > 0:
        e = 2e-5
        if not occluded(P[0] + N[0] * e, P[1] + N[1] * e, P[2] + N[2] * e, L[0], L[1], L[2], G["boxes"], G["studs"]):
            vis = 1.0
    ao = 1.0
    if tag in ("side", "inner"):
        ao = 1.0 - 0.45 * math.exp(-P[2] / 0.0018)
        if tag == "inner":
            ao *= 0.72
    elif tag == "top":
        # slight darkening around the stud bases
        ao = 0.93
    ndv = max(dot(N, V), 0.0)
    fres = 0.04 + 0.30 * (1.0 - ndv) ** 5
    Lp = _norm(sub(LIGHT_POS, P))
    Hh = _norm((Lp[0] + V[0], Lp[1] + V[1], Lp[2] + V[2]))
    ndh = max(dot(N, Hh), 0.0)
    spec = vis * (KS1 * ndh ** P1 + KS2 * ndh ** P2)
    sky = 0.55 * fres * (0.6 + 0.4 * max(N[2], 0.0))
    d = AMB * ao + KD * max(ndl, 0.0) * vis
    return (alb[0] * d + spec + sky, alb[1] * d + spec + sky, alb[2] * d + spec + sky)


def render_frame(i):
    R, t = camera_pose(i, G["fps"])
    Rt = ((R[0][0], R[1][0], R[2][0]), (R[0][1], R[1][1], R[2][1]), (R[0][2], R[1][2], R[2][2]))
    Co = tuple(-dot(Rt[k], t) for k in range(3))
    (TR, TG, TB), (TR2, TG2, TB2) = G["wood"]
    SMAP = G["smap"]
    lit0 = AMB + KD * LIGHT[2]
    N, N2 = TEX_N, TEX_N // 4
    inv_res, inv_res2 = 1.0 / TEX_RES, 1.0 / (4 * TEX_RES)
    sm_inv = 1.0 / SM_RES
    out_r = [0.0] * (W * H)
    out_g = [0.0] * (W * H)
    out_b = [0.0] * (W * H)
    cx, cy, cz = Co
    # ray direction in object frame for pixel (u, v): Rt * ((u-CX)/FX, (v-CY)/FY, 1)
    ax, ay, az = Rt[0][0] / FX, Rt[1][0] / FX, Rt[2][0] / FX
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
            if -SM_HALF < X < SM_HALF and -SM_HALF < Y < SM_HALF:
                m = SMAP[int((Y + SM_HALF) * sm_inv) * SM_N + int((X + SM_HALF) * sm_inv)]
            else:
                m = lit0
            o = row + u
            out_r[o], out_g[o], out_b[o] = r * m, g * m, b * m

    # ---- brick layer (supersampled z-buffer) ----
    vis = []
    for tid, tri in enumerate(G["tris"]):
        p0, p1, p2, n = tri[0], tri[1], tri[2], tri[3]
        if dot(sub(Co, p0), n) <= 1e-12:
            continue
        pc = [tuple(dot(R[k], p) + t[k] for k in range(3)) for p in (p0, p1, p2)]
        uv = [(FX * q[0] / q[2] + CX, FY * q[1] / q[2] + CY) for q in pc]
        nc = mv(R, n)
        vis.append((tid, uv, nc, dot(nc, pc[0])))
    us = [p[0] for _, uv, _, _ in vis for p in uv]
    vs = [p[1] for _, uv, _, _ in vis for p in uv]
    bx0, bx1 = max(int(math.floor(min(us))) - 1, 0), min(int(math.ceil(max(us))) + 1, W - 1)
    by0, by1 = max(int(math.floor(min(vs))) - 1, 0), min(int(math.ceil(max(vs))) + 1, H - 1)
    hw, hh = (bx1 - bx0 + 1) * SS, (by1 - by0 + 1) * SS
    zb = [1e9] * (hw * hh)
    ib = [-1] * (hw * hh)
    off_u = bx0 - 0.5 + 0.5 / SS - CX
    off_v = by0 - 0.5 + 0.5 / SS - CY
    for tid, uv, nc, dc in vis:
        P = [((u - bx0 + 0.5) * SS - 0.5, (v - by0 + 0.5) * SS - 0.5) for u, v in uv]
        (x0, y0), (x1, y1), (x2, y2) = P
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-12:
            continue
        sg = 1.0 if area > 0 else -1.0
        J0 = max(int(math.ceil(min(x0, x1, x2))), 0)
        J1 = min(int(math.floor(max(x0, x1, x2))), hw - 1)
        I0 = max(int(math.ceil(min(y0, y1, y2))), 0)
        I1 = min(int(math.floor(max(y0, y1, y2))), hh - 1)
        if J0 > J1 or I0 > I1:
            continue
        # edge functions e_k(J,I) = a*J + b*I + c, inside if all >= 0
        E = []
        for (xa, ya), (xb, yb) in (((x0, y0), (x1, y1)), ((x1, y1), (x2, y2)), ((x2, y2), (x0, y0))):
            a, b = -(yb - ya) * sg, (xb - xa) * sg
            E.append((a, b, -(a * xa + b * ya)))
        (a0, b0, c0), (a1, b1, c1), (a2, b2, c2) = E
        da, db = nc[0] / (FX * SS), nc[1] / (FY * SS)
        dcst = nc[0] * off_u / FX + nc[1] * off_v / FY + nc[2]
        for I in range(I0, I1 + 1):
            e0 = a0 * J0 + b0 * I + c0
            e1 = a1 * J0 + b1 * I + c1
            e2 = a2 * J0 + b2 * I + c2
            den = da * J0 + db * I + dcst
            k = I * hw + J0
            for J in range(J0, J1 + 1):
                if e0 >= 0 and e1 >= 0 and e2 >= 0 and den < 0:
                    z = dc / den
                    if z < zb[k]:
                        zb[k] = z
                        ib[k] = tid
                e0 += a0
                e1 += a1
                e2 += a2
                den += da
                k += 1
    tris = G["tris"]
    inv = 1.0 / (SS * SS)
    for py in range(by0, by1 + 1):
        I = (py - by0) * SS
        yv = (py - CY) / FY
        for px in range(bx0, bx1 + 1):
            J = (px - bx0) * SS
            cnt = {}
            for di in range(SS):
                base = (I + di) * hw + J
                for dj in range(SS):
                    tid = ib[base + dj]
                    if tid >= 0:
                        cnt[tid] = cnt.get(tid, 0) + 1
            if not cnt:
                continue
            o = py * W + px
            nb = SS * SS - sum(cnt.values())
            r, g, b = out_r[o] * nb, out_g[o] * nb, out_b[o] * nb
            d = ((px - CX) / FX, yv, 1.0)
            for tid, c in cnt.items():
                tri = tris[tid]
                nc = mv(R, tri[3])
                pc0 = mv(R, tri[0])
                dc = dot(nc, (pc0[0] + t[0], pc0[1] + t[1], pc0[2] + t[2]))
                den = dot(nc, d)
                if den >= -1e-12:
                    continue
                zz = dc / den
                Pc = (d[0] * zz - t[0], d[1] * zz - t[1], zz - t[2])
                Po = mv(Rt, Pc)
                # edge pixels: the centre ray may miss the facet; clamp to the facet's box
                Po = tuple(min(max(Po[k], min(tri[0][k], tri[1][k], tri[2][k])), max(tri[0][k], tri[1][k], tri[2][k]))
                           for k in range(3))
                sr, sgc, sb = shade(tri, Po, Co)
                r += sr * c
                g += sgc * c
                b += sb * c
            out_r[o], out_g[o], out_b[o] = r * inv, g * inv, b * inv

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


# ---- model files -----------------------------------------------------------------------------------------
HEADER = "# SPDX-License-Identifier: GPL-3.0-or-later\n# Generated by tools/asset_generators/brick_square_gen.py\n"


def write_model(out):
    md = os.path.join(out, "model")
    os.makedirs(os.path.join(md, "brick_parts"), exist_ok=True)
    lines = [HEADER.rstrip("\n"),
             "# One 2x4 toy brick body (studs not modelled): 0.032 x 0.016 x 0.0096 m.",
             "# Brick frame: origin at a bottom corner, x along the long side, z up.",
             "V1", "# 3D Points", "8                  # Number of points"]
    for k, p in enumerate(BOX_PTS):
        lines.append(f"{p[0]:<7g}{p[1]:<7g}{p[2]:<7g}     # Point {k}")
    lines += ["# 3D Lines", "0                  # Number of lines",
              "# Faces from 3D lines", "0                  # Number of faces",
              "# Faces from 3D points (counter-clockwise seen from outside: outward normal)",
              "6                  # Number of faces"]
    for idx, tag in BOX_FACES:
        lines.append(f"4 {idx[0]} {idx[1]} {idx[2]} {idx[3]}          # {tag}")
    lines += ["# 3D cylinders", "0                  # Number of cylinders",
              "# 3D circles", "0                  # Number of circles", ""]
    with open(os.path.join(md, "brick_parts", "brick-2x4.cao"), "w") as f:
        f.write("\n".join(lines))

    sq = [HEADER.rstrip("\n"),
          "# Square ring of four 2x4 toy bricks lying on a table (pinwheel layout).",
          "# Object frame: origin at the centre of the ring on the table plane, z up;",
          "# outside 0.048 x 0.048 m, inside hole 0.016 x 0.016 m, height 0.0096 m (studs not modelled).",
          "# Each brick: X_object = Rz(angle) * X_brick + t."]
    sq.append("V1")
    for name, colour, _, ang, tr in BRICKS:
        targ = "; ".join(f"{v:g}" for v in tr)
        if ang:
            sq.append(f'load("brick_parts/brick-2x4.cao", t=[{targ}], tu=[0; 0; {ang:g} deg])  # brick {name}, {colour}')
        else:
            sq.append(f'load("brick_parts/brick-2x4.cao", t=[{targ}])  # brick {name}, {colour}')
    sq += ["# 3D Points", "0", "# 3D Lines", "0", "# Faces from 3D lines", "0",
           "# Faces from 3D points", "0", "# 3D cylinders", "0", "# 3D circles", "0", ""]
    with open(os.path.join(md, "brick-square.cao"), "w") as f:
        f.write("\n".join(sq))

    xml = f"""<?xml version="1.0"?>
<!-- SPDX-License-Identifier: GPL-3.0-or-later. Tracker settings for the toy-brick square sequence. -->
<conf>
  <ecm>
    <mask>
      <size>5</size>
      <nb_mask>180</nb_mask>
    </mask>
    <range>
      <tracking>8</tracking>
    </range>
    <contrast>
      <edge_threshold_type>1</edge_threshold_type>
      <edge_threshold>20</edge_threshold>
      <mu1>0.5</mu1>
      <mu2>0.5</mu2>
    </contrast>
    <sample>
      <step>6</step>
    </sample>
  </ecm>
  <klt>
    <mask_border>3</mask_border>
    <max_features>300</max_features>
    <window_size>5</window_size>
    <quality>0.01</quality>
    <min_distance>4</min_distance>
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
    with open(os.path.join(md, "brick-square.xml"), "w") as f:
        f.write(xml)

    # click-init: top outer corners, named by brick colour (the ring itself has 4-fold symmetry)
    pts = [((-HALF, -HALF, BZ), "outer top corner of the red brick"),
           ((HALF, -HALF, BZ), "outer top corner of the yellow brick"),
           ((HALF, HALF, BZ), "outer top corner of the blue brick"),
           ((-HALF, HALF, BZ), "outer top corner of the green brick"),
           ((-0.008, -0.008, BZ), "top corner of the hole where red meets green")]
    init = [HEADER.rstrip("\n"),
            "# 3D points (object frame, metres) to click in this order for a manual initialisation.",
            f"{len(pts)}"]
    for p, what in pts:
        init.append(f"{p[0]:g} {p[1]:g} {p[2]:g}   # {what}")
    with open(os.path.join(md, "brick-square.init"), "w") as f:
        f.write("\n".join(init) + "\n")


# ---- main ---------------------------------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.normpath(os.path.join(here, "..", "..", "data", "bricks")))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--preview", help="only render --preview-frames as PNG into this directory")
    ap.add_argument("--preview-frames", default="0")
    ap.add_argument("--jpeg-q", type=int, default=3, help="ffmpeg -q:v for frames/*.jpg (2 best .. 31)")
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()

    t0 = time.time()
    tris, boxes, studs = build_scene()
    G.update(tris=tris, boxes=boxes, studs=studs, fps=a.fps, lut=tone_lut())
    G["wood"] = build_wood()
    G["smap"] = build_shadow_map(boxes, studs)
    print(f"scene: {len(tris)} triangles; textures + shadow map in {time.time() - t0:.1f} s", flush=True)

    look = "gblur=sigma=0.6,vignette=angle=PI/5,noise=c0s=4:c0f=t+u:c1s=2:c1f=t+u:c2s=2:c2f=t+u"
    ctx = mp.get_context("fork")
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        ids = [int(s) for s in a.preview_frames.split(",")]
        with ctx.Pool(min(a.workers, len(ids))) as pool:
            imgs = pool.map(render_frame, ids)
        for i, img in zip(ids, imgs):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-i", "-", "-vf", look, os.path.join(a.preview, f"{i:04d}.png")], input=img, check=True)
        print(f"preview done in {time.time() - t0:.1f} s")
        return

    out = a.out
    write_model(out)
    fdir = os.path.join(out, "frames")
    os.makedirs(fdir, exist_ok=True)
    for f in os.listdir(fdir):
        if f.endswith(".jpg"):
            os.remove(os.path.join(fdir, f))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", f"{a.fps:g}", "-i", "-",
           "-filter_complex", f"[0:v]{look},split=2[a][b]",
           "-map", "[a]", "-q:v", str(a.jpeg_q), "-start_number", "0", os.path.join(fdir, "%04d.jpg"),
           "-map", "[b]", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-metadata", "title=Toy-brick square test sequence",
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

    poses = [pose_matrix(*camera_pose(i, a.fps)) for i in range(a.frames)]
    with open(os.path.join(out, "gt_poses.json"), "w") as f:
        json.dump({"format": "cMo per frame, 4x4 row-major, metres; object frame = model/brick-square.cao frame",
                   "cMo": [[[round(v, 9) for v in row] for row in P] for P in poses]}, f)
    man = {
        "name": "Toy-brick square (rendered)",
        "frames": a.frames,
        "fps": a.fps,
        "video": "video.mp4",
        "color": {"width": W, "height": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY, "distortion": None,
                  "dir": "frames", "ext": "jpg",
                  "format": "8-bit sRGB JPEG, NNNN.jpg from 0000; pixel (j,i) centre at u=j, v=i"},
        "init_cMo": [[round(v, 9) for v in row] for row in poses[0]],
        "init_cMo_note": "ground-truth pose of frame 0",
        "gt_poses": "gt_poses.json",
        "model": {"dir": "model", "cao": "brick-square.cao", "parts_dir": "brick_parts",
                  "parts": ["brick-2x4.cao"], "init": "brick-square.init", "config_color": "brick-square.xml"},
        "bricks": [{"name": n, "colour": c, "rot_z_deg": ang, "t": list(tr)} for n, c, _, ang, tr in BRICKS],
        "generator": "tools/asset_generators/brick_square_gen.py",
        "licence": "GPL-3.0-or-later (part of this repository; procedural content only)",
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
        f.write("\n")
    print(f"rendered {a.frames} frames in {render_s:.1f} s ({a.workers} workers); total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
