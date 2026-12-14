#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the "toy car" RGB-D test sequence used by the toy car tracking demo.

A generic, procedurally modelled toy car (boxy red body, cream cabin with dark windows, four octagonal
wheels, no brand, no text) stands on a light wooden table. A hand-held-like camera moves around it.
For every frame the script renders a colour image and an aligned depth image (same camera), plus the
exact camera pose. Everything is our own procedural content: geometry, paint, wood grain, light.

Usage:
    python3 -I tools/asset_generators/car_rgbd_gen.py [--out data/car] [--frames 220] [--fps 30]
                                                      [--workers N] [--preview DIR --preview-frames 0,110]

Python 3 standard library + the ffmpeg command line tool (no numpy): a small software rasteriser
(z-buffer, 3x3 supersampled car layer, flat Lambert + Blinn-Phong, baked soft shadow on the table).
The camera look (blur, vignetting, sensor noise) is added by ffmpeg filters, which do not move edges,
so the ground-truth poses stay exact. The depth image gets a sensor-like degradation in Python:
depth-dependent, spatially correlated noise, 1 mm quantisation, holes along depth edges and in the
"shadow" beside foreground objects, dropouts on dark glass and at grazing angles, and no data beyond
1.2 m. Depth is stored at half resolution (320x240): noisy depth compresses poorly.

Outputs in --out:
    model/car.cao, model/car_parts/wheel.cao, model/car.xml (colour), model/car_depth.xml (depth)
    color/NNNN.jpg, depth/NNNN.bin.zlib, video.mp4 (colour, H.264), gt_poses.json, manifest.json

Conventions (same as ViSP):
  * Object frame = CAO model frame: origin on the table under the centre of the car, x towards the
    front of the car, y to its left, z up.
  * Pinhole camera without distortion, u = cx + fx * X/Z, v = cy + fy * Y/Z, pixel (j, i) has its
    centre at u = j, v = i. Camera frame: x right, y down, z forward. The depth image comes from the
    same camera (depth_M_color = identity) at half resolution, 320x240, to keep the data small:
    depth pixel (j, i) is the Z of colour pixel (2j, 2i), so its intrinsics are the colour ones / 2.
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

W, H = 640, 480
FX = FY = 600.0
CX, CY = 320.0, 240.0
DEPTH_SCALE = 0.001           # metres per depth unit (1 mm, a common RGB-D sensor default)
DEPTH_MAX = 1.2               # no depth data beyond this range (m)
DW, DH = W // 2, H // 2       # depth image: half resolution, same optical centre (intrinsics / 2)
DFX, DFY, DCX, DCY = FX / 2, FY / 2, CX / 2, CY / 2

# ---- geometry (metres) --------------------------------------------------------------------------
BL, BW = 0.060, 0.028          # half length, half width of the body
BZ0, BZ1 = 0.010, 0.034        # body bottom / top (belt line)
CAB_F = 0.026                  # cabin base front x (the hatch starts at the rear edge of the body, x = -BL)
CAB_T = (-0.044, 0.006)        # roof x range
CZ1 = 0.056                    # roof height
WR = 0.014                     # wheel radius (round wheels; centre at z = WR)
WSEG = 32                      # wheel facets in the renderer
WWID = 0.010                   # wheel width
WX = 0.036                     # wheel centre |x|
WOUT = 0.004                   # the wheels stand out 4 mm from the body sides (the rest is inside the body)
WY = BW + WOUT - WWID / 2      # wheel centre |y|
TABLE = (0.40, 0.30)           # table half size (x, y)
FLOOR_Z = -0.74

# ---- light / material -----------------------------------------------------------------------------
def _norm(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


LIGHT = _norm((0.35, 0.45, 0.82))           # direction towards the key light (object frame)
AMB, KD = 0.42, 0.72
EXPOSURE = 1.0
TEX_N, TEX_RES = 1024, 0.0006               # wood tile: 1024 texels of 0.6 mm, mirrored
SM_X, SM_Y, SM_RES = 0.13, 0.10, 0.001      # baked shadow map over [-SM_X, SM_X] x [-SM_Y, SM_Y]
SM_NX, SM_NY = int(round(2 * SM_X / SM_RES)), int(round(2 * SM_Y / SM_RES))
SS = 3                                      # car layer supersampling (SS x SS per pixel)

# materials: albedo function id, specular (ks, exponent)
SPEC = {"paint": (0.30, 70.0), "cream": (0.18, 40.0), "glass": (0.55, 140.0), "rubber": (0.03, 8.0),
        "inner": (0.0, 1.0)}


# ---- small linear algebra -----------------------------------------------------------------------
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def mv(M, p):
    return (M[0][0] * p[0] + M[0][1] * p[1] + M[0][2] * p[2],
            M[1][0] * p[0] + M[1][1] * p[1] + M[1][2] * p[2],
            M[2][0] * p[0] + M[2][1] * p[1] + M[2][2] * p[2])


def hash3(i, j, k):
    """Deterministic pseudo-random value in [0, 1) for an integer lattice point."""
    h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791)
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65536.0


# ---- the car as polygons ------------------------------------------------------------------------------
def wheel_render_part():
    """Round wheel for the renderer, in its own frame: origin at the hub centre, axle along y, outer
    cap at y = +WWID/2. WSEG-sided prism; the tread is shaded with smooth (radial) normals."""
    ang = [2 * math.pi * k / WSEG for k in range(WSEG)]
    rim = [(WR * math.cos(a), WR * math.sin(a)) for a in ang]
    y0, y1 = -WWID / 2, WWID / 2
    pts = [(x, y1, z) for x, z in rim] + [(x, y0, z) for x, z in rim]
    faces = [(tuple(range(WSEG)), "cap"), (tuple(range(WSEG, 2 * WSEG)), "inner")]
    for k in range(WSEG):
        k1 = (k + 1) % WSEG
        faces.append(((k, k1, WSEG + k1, WSEG + k), "tread"))
    return pts, faces


def body_part():
    """Body + hatchback cabin in the object frame (closed outline, every face convex and never
    hidden by another face of the body from above the table)."""
    x0, x1 = -BL, BL
    r0, r1 = CAB_T
    pts = [
        (x0, -BW, BZ0), (x1, -BW, BZ0), (x1, BW, BZ0), (x0, BW, BZ0),        # 0-3 body bottom
        (x0, -BW, BZ1), (x1, -BW, BZ1), (x1, BW, BZ1), (x0, BW, BZ1),        # 4-7 body top corners
        (CAB_F, -BW, BZ1), (CAB_F, BW, BZ1),                                 # 8-9 cabin base front
        (r0, -BW, CZ1), (r1, -BW, CZ1), (r1, BW, CZ1), (r0, BW, CZ1),        # 10-13 roof
    ]
    faces = [
        ((8, 5, 6, 9), "hood"),
        ((1, 2, 6, 5), "front"),
        ((0, 4, 7, 3), "back"),
        ((3, 7, 6, 2), "side"),          # left (+y), body below the belt line
        ((0, 1, 5, 4), "side"),          # right (-y)
        ((10, 11, 12, 13), "roof"),
        ((8, 9, 12, 11), "windshield"),
        ((4, 10, 13, 7), "hatch"),
        ((7, 9, 12, 13), "cabside"),     # left; the order is fixed below (outward normal)
        ((4, 8, 11, 10), "cabside"),     # right
    ]
    inside = (0.0, 0.0, (BZ0 + BZ1) / 2)
    cab_inside = ((CAB_T[0] + CAB_T[1] - BL + CAB_F) / 4, 0.0, (BZ1 + CZ1) / 2)
    out = []
    for idx, tag in faces:
        c = cab_inside if tag in ("roof", "windshield", "hatch", "cabside") else inside
        if not orient([pts[i] for i in idx], c):
            idx = (idx[0],) + tuple(reversed(idx[1:]))
        assert orient([pts[i] for i in idx], c)
        out.append((idx, tag))
    return pts, out, [((0, 3, 2, 1), "bottom")]


def wheel_placements():
    """(name, rotation about z in degrees, translation) of the four wheels, as in car.cao."""
    return [("front left", 0, (WX, WY, WR)), ("rear left", 0, (-WX, WY, WR)),
            ("front right", 180, (WX, -WY, WR)), ("rear right", 180, (-WX, -WY, WR))]


def rotz_pt(deg, p):
    a = math.radians(deg)
    c, s = round(math.cos(a), 12), round(math.sin(a), 12)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])


def orient(poly, inside):
    """True if the polygon is counter-clockwise seen from outside: (v1-v0) x (v2-v1) points away from inside."""
    n = cross(sub(poly[1], poly[0]), sub(poly[2], poly[1]))
    c = scale(tuple(sum(p[i] for p in poly) for i in range(3)), 1.0 / len(poly))
    return dot(n, sub(c, inside)) > 0


def build_scene():
    """Render polygons in the object frame: dicts with pts, n, tag, plus helpers for textures."""
    polys = []
    bp, bf, bx = body_part()
    for idx, tag in bf + bx:
        polys.append(([bp[i] for i in idx], tag, None))
    wp, wf = wheel_render_part()
    for idx, tag in wf:
        if not orient([wp[i] for i in idx], (0.0, 0.0, 0.0)):
            idx = (idx[0],) + tuple(reversed(idx[1:]))
        assert orient([wp[i] for i in idx], (0.0, 0.0, 0.0))
        for name, ang, t in wheel_placements():
            axis = rotz_pt(ang, (0.0, 1.0, 0.0))
            polys.append(([add(rotz_pt(ang, wp[i]), t) for i in idx], tag, (t, axis)))
    out = []
    for poly, tag, wheel in polys:
        n = _norm(cross(sub(poly[1], poly[0]), sub(poly[2], poly[1])))
        # in-plane edge data for "distance to the face border" (window insets)
        c = scale(tuple(sum(p[i] for p in poly) for i in range(3)), 1.0 / len(poly))
        edges = []
        for k in range(len(poly)):
            a, b = poly[k], poly[(k + 1) % len(poly)]
            d = _norm(sub(b, a))
            inward = _norm(cross(n, d))
            if dot(inward, sub(c, a)) < 0:
                inward = scale(inward, -1.0)
            edges.append((a, inward))
        mat = {"hood": "paint", "front": "paint", "back": "paint", "side": "paint",
               "bottom": "inner", "roof": "cream", "windshield": "cream", "hatch": "cream",
               "cabside": "cream", "cap": "rubber", "tread": "rubber", "inner": "inner"}[tag]
        out.append({"pts": poly, "n": n, "tag": tag, "mat": mat, "edges": edges, "wheel": wheel})
    return out


# ---- procedural textures ------------------------------------------------------------------------------
RED = (0.56, 0.032, 0.026)
WHITE = (0.74, 0.74, 0.70)
BLUE = (0.015, 0.05, 0.32)
CREAM = (0.76, 0.69, 0.52)
GLASS = (0.022, 0.028, 0.040)
RUBBER = (0.030, 0.030, 0.032)
HUB = (0.50, 0.50, 0.52)


def border_dist(face, P):
    return [dot(sub(P, a), inw) for a, inw in face["edges"]]


def albedo(face, P):
    """Linear RGB albedo and material of face at object point P."""
    tag = face["tag"]
    x, y, z = P
    flake = 1.0 + 0.05 * (hash3(int(x * 2500 + 9e4), int(y * 2500 + 9e4), int(z * 2500 + 9e4)) - 0.5)
    if tag == "hood":
        ay = abs(y)
        if ay < 0.0065:
            return scale(WHITE, flake), "paint"
        if ay < 0.0085:
            return scale(BLUE, flake), "paint"
        return scale(RED, flake), "paint"
    if tag == "front":
        ay = abs(y)
        # details stay >= 6 mm from the face borders, so moving edges are not pulled onto them
        if 0.013 < ay < 0.020 and 0.019 < z < 0.026:                # headlights
            return (0.92, 0.86, 0.55), "glass"
        if ay < 0.009 and 0.017 < z < 0.027:                        # grille with slats
            return ((0.05, 0.05, 0.055) if int((z - 0.017) / 0.002) % 2 == 0 else (0.20, 0.20, 0.21)), "paint"
        return scale(RED, flake), "paint"
    if tag == "back":
        ay = abs(y)
        if 0.012 < ay < 0.020 and 0.019 < z < 0.026:                # tail lights
            return (0.62, 0.09, 0.02), "glass"
        return scale(RED, flake), "paint"
    if tag == "side":
        dx, dz = x - 0.004, z - 0.0215                               # round decal on the door
        r = math.hypot(dx, dz)
        if r < 0.0078:
            if r < 0.0022:
                return BLUE, "paint"
            if r > 0.0060:
                return BLUE, "paint"
            # four-point star in the white disc
            a = math.atan2(dz, dx)
            star = 0.0022 + 0.0030 * abs(math.cos(2 * a)) ** 4
            return ((0.80, 0.62, 0.05) if r < star else WHITE), "paint"
        return scale(RED, flake), "paint"
    if tag == "roof":
        ay = abs(y)
        if 0.0065 < ay < 0.0085:
            return scale(BLUE, flake), "cream"
        return scale(CREAM, flake), "cream"
    if tag in ("windshield", "hatch"):
        d = border_dist(face, P)
        if min(d) > 0.0055:
            g = 0.018 * (1.0 + math.sin(80.0 * (y + 0.6 * z)))          # soft reflection bands
            return (GLASS[0] + g, GLASS[1] + g, GLASS[2] + 1.2 * g), "glass"
        return scale(CREAM, flake), "cream"
    if tag == "cabside":
        d = border_dist(face, P)
        # side windows: 5.5 mm frame, 7 mm above the belt line, split by a 5 mm pillar
        if min(d) > 0.0055 and z > BZ1 + 0.007 and not (-0.019 < x < -0.014):
            g = 0.02 * (1.0 + math.sin(120.0 * (x - 0.5 * z)))
            return (GLASS[0] + g, GLASS[1] + g, GLASS[2] + 1.2 * g), "glass"
        return scale(CREAM, flake), "cream"
    if tag == "cap":
        hub, axis = face["wheel"]
        q = sub(P, hub)
        qa = dot(q, axis)
        rv = sub(q, scale(axis, qa))
        r = math.sqrt(dot(rv, rv))
        if r < 0.0078:
            if r < 0.0012:
                return (0.12, 0.12, 0.13), "paint"
            # five dark lug nuts on the hub
            ux, uz = rv[0], rv[2]
            for k in range(5):
                a = 2 * math.pi * k / 5 + 0.3
                if math.hypot(ux - 0.0045 * math.cos(a), uz - 0.0045 * math.sin(a)) < 0.0011:
                    return (0.10, 0.10, 0.11), "paint"
            return HUB, "paint"
        if r < 0.0086:
            return (0.30, 0.30, 0.31), "paint"
        return RUBBER, "rubber"
    if tag == "tread":
        hub, axis = face["wheel"]
        qa = dot(sub(P, hub), axis)
        if abs(abs(qa) - 0.0022) < 0.0005:                          # two grooves
            return (0.012, 0.012, 0.013), "rubber"
        return RUBBER, "rubber"
    return (0.02, 0.02, 0.02), "inner"


def shade(face, P, Co):
    alb, mat = albedo(face, P)
    n = face["n"]
    if face["tag"] == "tread":                      # smooth (radial) normal on the round tread
        hub, axis = face["wheel"]
        q = sub(P, hub)
        n = _norm(sub(q, scale(axis, dot(q, axis))))
    if mat == "inner":
        return scale(alb, AMB * 0.5)
    ks, ex = SPEC[mat]
    ndl = dot(n, LIGHT)
    lit = AMB * (0.75 + 0.25 * n[2]) + KD * max(ndl, 0.0)
    v = _norm(sub(Co, P))
    h = _norm(add(v, LIGHT))
    spec = ks * max(dot(n, h), 0.0) ** ex if ndl > 0 else 0.0
    # a broad sky reflection on glossy faces, stronger towards grazing angles (fresnel-like)
    fres = 0.04 + 0.5 * (1.0 - max(dot(n, v), 0.0)) ** 5
    sky = (0.06 if mat == "glass" else 0.03) * fres * (0.5 + 0.5 * n[2]) * 8
    return (alb[0] * lit + spec + sky, alb[1] * lit + spec + sky, alb[2] * lit + spec + 1.1 * sky)


# ---- shadows ------------------------------------------------------------------------------------------
def occluders():
    boxes = [(-BL, BL, -BW, BW, BZ0, BZ1), (-0.052, 0.016, -BW, BW, BZ1, CZ1 - 0.002)]
    for _, ang, t in wheel_placements():
        boxes.append((t[0] - WR, t[0] + WR, t[1] - WWID / 2, t[1] + WWID / 2, 0.0, 2 * WR))
    return boxes


def ray_hits_box(px, py, pz, lx, ly, lz, boxes):
    for (x0, x1, y0, y1, z0, z1) in boxes:
        t0, t1 = 0.0, 1e9
        ok = True
        for p, l, a, b in ((px, lx, x0, x1), (py, ly, y0, y1), (pz, lz, z0, z1)):
            if abs(l) < 1e-12:
                if p < a or p > b:
                    ok = False
                    break
                continue
            ta, tb = (a - p) / l, (b - p) / l
            if ta > tb:
                ta, tb = tb, ta
            t0, t1 = max(t0, ta), min(t1, tb)
            if t0 > t1:
                ok = False
                break
        if ok and t1 > 1e-9:
            return True
    return False


def build_shadow_map():
    """Table lighting factor (ambient occlusion + soft key light visibility) around the car."""
    boxes = occluders()
    up = (0.0, 0.0, 1.0)
    e1 = _norm(cross(LIGHT, up))
    e2 = cross(LIGHT, e1)
    NS = 24
    samples = []
    for s in range(NS):
        r = 0.20 * math.sqrt((s + 0.5) / NS)
        a = s * 2.399963
        samples.append(_norm(tuple(LIGHT[i] + r * (math.cos(a) * e1[i] + math.sin(a) * e2[i]) for i in range(3))))
    lit = KD * LIGHT[2]
    out = [AMB + lit] * (SM_NX * SM_NY)
    for j in range(SM_NY):
        y = -SM_Y + (j + 0.5) * SM_RES
        for i in range(SM_NX):
            x = -SM_X + (i + 0.5) * SM_RES
            ax, ay = abs(x), abs(y)
            # distance outside the footprint (body + wheels)
            dx = max(ax - BL, 0.0)
            dy = max(ay - (WY + WWID / 2) if abs(ax - WX) < WR else ay - BW, 0.0)
            dist = math.hypot(dx, dy)
            ao = 1.0 - 0.55 * math.exp(-dist / 0.006)
            if ax < BL and ay < BW:
                ao = 0.30
            hit = 0
            for (lx, ly, lz) in samples:
                if ray_hits_box(x, y, 0.0, lx, ly, lz, boxes):
                    hit += 1
            out[j * SM_NX + i] = AMB * ao + lit * (1.0 - hit / NS)
    return out


# ---- procedural wood (light maple planks along x) -----------------------------------------------------
def build_wood(seed=11):
    rnd = random.Random(seed)
    n = TEX_N
    G = 32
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

    C = 128
    warp = [[0.0] * (C + 1) for _ in range(C + 1)]
    tone = [[1.0] * (C + 1) for _ in range(C + 1)]
    for gi in range(C + 1):
        for gj in range(C + 1):
            x, y = gi * 8 * TEX_RES, gj * 8 * TEX_RES
            warp[gi][gj] = 0.0085 * vnoise(lat, x / 0.13, y / 0.035) + 0.0022 * vnoise(lat2, x / 0.04, y / 0.012)
            tone[gi][gj] = 1.0 + 0.06 * vnoise(lat2, x / 0.07 + 5.1, y / 0.025 + 1.7)
    plank_w = 160                                   # 9.6 cm planks
    planks = []
    for p in range(n // plank_w + 1):
        tint = rnd.uniform(0.92, 1.07)
        planks.append((rnd.uniform(0.005, 0.009), rnd.uniform(0, 1), tint,
                       (0.62 * tint, 0.44 * tint * rnd.uniform(0.97, 1.03), 0.25 * tint)))
    streak = [rnd.uniform(-1, 1) for _ in range(4 * n)]
    streak = [(streak[i - 1] + 2 * streak[i] + streak[(i + 1) % len(streak)]) / 4 for i in range(len(streak))]
    R = [0.0] * (n * n)
    Gc = [0.0] * (n * n)
    B = [0.0] * (n * n)
    for j in range(n):
        p = j // plank_w
        spacing, off, tint, base = planks[p]
        seam = 0.70 if j % plank_w in (0, plank_w - 1) else 1.0
        y = j * TEX_RES
        gj, fj = j >> 3, (j & 7) / 8.0
        for i in range(n):
            gi, fi = i >> 3, (i & 7) / 8.0
            w0 = warp[gi][gj] + (warp[gi + 1][gj] - warp[gi][gj]) * fi
            w1 = warp[gi][gj + 1] + (warp[gi + 1][gj + 1] - warp[gi][gj + 1]) * fi
            wv = w0 + (w1 - w0) * fj
            r = (y + wv) / spacing + off
            r -= math.floor(r)
            g = r ** 5
            st = streak[int((y + 0.6 * wv) / TEX_RES * 2.0) % len(streak)]
            f = seam * tone[gi][gj] * (1.0 - 0.20 * g - 0.05 * st) * (1.0 + rnd.uniform(-0.03, 0.03))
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


# ---- camera trajectory ----------------------------------------------------------------------------------
def camera_pose(i, fps, frames):
    """cMo (3x3 R, t) of frame i: a hand-held sweep around the car (front-right to rear-left), with
    slow height / distance changes and small high-frequency wobble. Deterministic."""
    tau = i / fps
    T = frames / fps
    sweep = 0.5 - 0.5 * math.cos(math.pi * min(tau / T, 1.0))
    az = math.radians(-50.0 + 200.0 * sweep + 5.0 * math.sin(2 * math.pi * tau / 3.9))
    el = math.radians(44.0 + 10.0 * math.sin(2 * math.pi * tau / 6.1 + 0.3))
    r = 0.27 + 0.03 * math.sin(2 * math.pi * tau / 5.3 + 1.2)
    jit = lambda a, f, ph: a * math.sin(2 * math.pi * f * tau + ph)
    tgt0 = (0.0, 0.0, 0.026)
    C = (tgt0[0] + r * math.cos(el) * math.cos(az) + jit(0.0015, 1.3, 0.2) + jit(0.0007, 3.1, 1.1),
         tgt0[1] + r * math.cos(el) * math.sin(az) + jit(0.0015, 1.7, 2.0) + jit(0.0007, 2.7, 0.3),
         tgt0[2] + r * math.sin(el) + jit(0.0012, 1.1, 0.9))
    tgt = (0.008 * math.sin(2 * math.pi * tau / 4.1) + jit(0.0010, 2.3, 0.5),
           0.008 * math.cos(2 * math.pi * tau / 5.3) + jit(0.0010, 1.9, 1.7),
           tgt0[2])
    z = _norm(sub(tgt, C))
    x = _norm(cross(z, (0.0, 0.0, 1.0)))
    y = cross(z, x)
    roll = math.radians(6.0 * math.sin(2 * math.pi * tau / 3.7) + jit(0.5, 2.9, 0.1))
    cr, sr = math.cos(roll), math.sin(roll)
    x, y = (tuple(cr * x[k] + sr * y[k] for k in range(3)), tuple(-sr * x[k] + cr * y[k] for k in range(3)))
    R = (x, y, z)  # rows = camera axes in the object frame -> cRo
    t = tuple(-dot(R[k], C) for k in range(3))
    return R, t


def pose_matrix(R, t):
    return [[R[0][0], R[0][1], R[0][2], t[0]], [R[1][0], R[1][1], R[1][2], t[1]],
            [R[2][0], R[2][1], R[2][2], t[2]], [0.0, 0.0, 0.0, 1.0]]


# ---- rendering -------------------------------------------------------------------------------------------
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


def render_frame(i):
    """Colour (rgb24 bytes) and true depth Z (list of floats, 0 = no surface) + per-pixel flags."""
    R, t = camera_pose(i, G["fps"], G["frames"])
    Rt = ((R[0][0], R[1][0], R[2][0]), (R[0][1], R[1][1], R[2][1]), (R[0][2], R[1][2], R[2][2]))
    Co = tuple(-dot(Rt[k], t) for k in range(3))
    (TR, TG, TB), (TR2, TG2, TB2) = G["wood"]
    SMAP = G["smap"]
    lit0 = AMB + KD * LIGHT[2]
    N, N2 = TEX_N, TEX_N // 4
    inv_res, inv_res2 = 1.0 / TEX_RES, 1.0 / (4 * TEX_RES)
    sm_inv = 1.0 / SM_RES
    TXH, TYH = TABLE
    out_r = [0.0] * (W * H)
    out_g = [0.0] * (W * H)
    out_b = [0.0] * (W * H)
    zt = [0.0] * (W * H)                 # true depth (camera Z)
    flag = bytearray(W * H)              # 1 glass, 2 grazing, 4 car
    cx, cy, cz = Co
    ax, ay, az = Rt[0][0] / FX, Rt[1][0] / FX, Rt[2][0] / FX
    # ---- table (z = 0) and floor ----
    for v in range(H):
        yv = (v - CY) / FY
        bx = Rt[0][0] * (-CX / FX) + Rt[0][1] * yv + Rt[0][2]
        by = Rt[1][0] * (-CX / FX) + Rt[1][1] * yv + Rt[1][2]
        bz = Rt[2][0] * (-CX / FX) + Rt[2][1] * yv + Rt[2][2]
        row = v * W
        d2y = yv * yv + 1.0
        for u in range(W):
            dz = bz + az * u
            o = row + u
            if dz >= -1e-6:
                out_r[o], out_g[o], out_b[o] = 0.10, 0.10, 0.11
                continue
            s = -cz / dz
            X = cx + s * (bx + ax * u)
            Y = cy + s * (by + ay * u)
            if -TXH < X < TXH and -TYH < Y < TYH:
                xu = (u - CX) / FX
                fp = cz * (xu * xu + d2y) / (FX * dz * dz)
                if fp > 0.0013:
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
                if -SM_X < X < SM_X and -SM_Y < Y < SM_Y:
                    m = SMAP[int((Y + SM_Y) * sm_inv) * SM_NX + int((X + SM_X) * sm_inv)]
                else:
                    m = lit0
                # gentle falloff of the lamp towards the table edges
                m *= 1.0 - 0.35 * min(1.0, (X * X + Y * Y) / 0.16)
                out_r[o], out_g[o], out_b[o] = r * m, g * m, b * m
                zt[o] = s
                if -dz / math.sqrt(dz * dz + (bx + ax * u) ** 2 + (by + ay * u) ** 2) < 0.12:
                    flag[o] |= 2
            else:
                s = (FLOOR_Z - cz) / dz
                X = cx + s * (bx + ax * u)
                Y = cy + s * (by + ay * u)
                q = 0.07 + 0.02 * hash3(int(X * 200), int(Y * 200), 7)
                out_r[o], out_g[o], out_b[o] = q, q * 0.95, q * 0.9
                zt[o] = s

    # ---- car layer (supersampled z-buffer) ----
    faces = G["faces"]
    vis = []
    for fid, f in enumerate(faces):
        n = f["n"]
        if dot(sub(Co, f["pts"][0]), n) <= 1e-12:
            continue
        pc = [tuple(dot(R[k], p) + t[k] for k in range(3)) for p in f["pts"]]
        if min(q[2] for q in pc) < 0.02:
            continue
        uv = [(FX * q[0] / q[2] + CX, FY * q[1] / q[2] + CY) for q in pc]
        nc = mv(R, n)
        vis.append((fid, uv, nc, dot(nc, pc[0])))
    us = [p[0] for _, uv, _, _ in vis for p in uv]
    vs = [p[1] for _, uv, _, _ in vis for p in uv]
    bx0, bx1 = max(int(math.floor(min(us))) - 1, 0), min(int(math.ceil(max(us))) + 1, W - 1)
    by0, by1 = max(int(math.floor(min(vs))) - 1, 0), min(int(math.ceil(max(vs))) + 1, H - 1)
    hw, hh = (bx1 - bx0 + 1) * SS, (by1 - by0 + 1) * SS
    zb = [1e9] * (hw * hh)
    ib = [-1] * (hw * hh)
    # sample (J, I) of the high-res buffer <-> pixel coordinates u = bx0 + (J - (SS-1)/2) / SS
    off_u = bx0 - (SS - 1) / (2.0 * SS) - CX
    off_v = by0 - (SS - 1) / (2.0 * SS) - CY
    for fid, uv, nc, dc in vis:
        P = [((u - bx0) * SS + (SS - 1) / 2.0, (v - by0) * SS + (SS - 1) / 2.0) for u, v in uv]
        area = 0.0
        for k in range(len(P)):
            (xa, ya), (xb, yb) = P[k], P[(k + 1) % len(P)]
            area += xa * yb - xb * ya
        if abs(area) < 1e-9:
            continue
        sg = 1.0 if area > 0 else -1.0
        J0 = max(int(math.ceil(min(p[0] for p in P))), 0)
        J1 = min(int(math.floor(max(p[0] for p in P))), hw - 1)
        I0 = max(int(math.ceil(min(p[1] for p in P))), 0)
        I1 = min(int(math.floor(max(p[1] for p in P))), hh - 1)
        if J0 > J1 or I0 > I1:
            continue
        E = []
        for k in range(len(P)):
            (xa, ya), (xb, yb) = P[k], P[(k + 1) % len(P)]
            a, b = -(yb - ya) * sg, (xb - xa) * sg
            E.append((a, b, -(a * xa + b * ya)))
        da, db = nc[0] / (FX * SS), nc[1] / (FY * SS)
        dcst = nc[0] * off_u / FX + nc[1] * off_v / FY + nc[2]
        for I in range(I0, I1 + 1):
            # span of J where all edge functions are >= 0 (convex polygon)
            lo, hi = J0, J1
            empty = False
            for a, b, c in E:
                e = b * I + c
                if a > 1e-12:
                    lo = max(lo, int(math.ceil(-e / a - 1e-9)))
                elif a < -1e-12:
                    hi = min(hi, int(math.floor(-e / a + 1e-9)))
                elif e < 0:
                    empty = True
                    break
            if empty or lo > hi:
                continue
            den = da * lo + db * I + dcst
            k = I * hw + lo
            for J in range(lo, hi + 1):
                if den < 0:
                    z = dc / den
                    if z < zb[k]:
                        zb[k] = z
                        ib[k] = fid
                den += da
                k += 1
    inv = 1.0 / (SS * SS)
    mid = SS // 2
    for py in range(by0, by1 + 1):
        I = (py - by0) * SS
        yv = (py - CY) / FY
        for px in range(bx0, bx1 + 1):
            J = (px - bx0) * SS
            cnt = {}
            for di in range(SS):
                base = (I + di) * hw + J
                for dj in range(SS):
                    fid = ib[base + dj]
                    if fid >= 0:
                        cnt[fid] = cnt.get(fid, 0) + 1
            if not cnt:
                continue
            o = py * W + px
            kc = (I + mid) * hw + J + mid
            if ib[kc] >= 0:
                zt[o] = zb[kc]
                fc = faces[ib[kc]]
                flag[o] |= 4
                d = ((px - CX) / FX, yv, 1.0)
                nc = mv(R, fc["n"])
                if abs(dot(nc, d)) / math.sqrt(dot(d, d)) < 0.12:
                    flag[o] |= 2
            nb = SS * SS - sum(cnt.values())
            r, g, b = out_r[o] * nb, out_g[o] * nb, out_b[o] * nb
            d = ((px - CX) / FX, yv, 1.0)
            for fid, c in cnt.items():
                f = faces[fid]
                nc = mv(R, f["n"])
                pc0 = mv(R, f["pts"][0])
                dc = dot(nc, (pc0[0] + t[0], pc0[1] + t[1], pc0[2] + t[2]))
                den = dot(nc, d)
                if den >= -1e-12:
                    continue
                zz = dc / den
                Pc = (d[0] * zz - t[0], d[1] * zz - t[1], zz - t[2])
                Po = mv(Rt, Pc)
                if fid == ib[kc] and albedo(f, Po)[1] == "glass" and f["mat"] != "paint":
                    flag[o] |= 1
                sr, sgc, sb = shade(f, Po, Co)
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
    depth = degrade_depth(zt, flag, i)
    return bytes(buf), depth


def degrade_depth(zt, flag, i):
    """Sensor-like depth at half resolution (DW x DH): depth pixel (j, i) is the true Z at colour pixel
    (2j, 2i); then correlated + white noise growing with Z^2, 1 mm quantisation and holes."""
    rnd = random.Random(1000 + i)
    zs = [zt[(2 * v) * W + 2 * u] for v in range(DH) for u in range(DW)]
    fs = [flag[(2 * v) * W + 2 * u] for v in range(DH) for u in range(DW)]
    # correlated noise field on a coarse grid (every 4 depth px), bilinearly interpolated
    GX, GY = DW // 4 + 2, DH // 4 + 2
    field = [rnd.gauss(0.0, 1.0) for _ in range(GX * GY)]
    out = [0] * (DW * DH)
    sig_c, sig_w = 0.00055, 0.00030          # at 0.30 m (m)
    inv_s = 1.0 / DEPTH_SCALE
    gauss = rnd.gauss
    rr = rnd.random
    for v in range(DH):
        gy, fy = v >> 2, (v & 3) / 4.0
        row = v * DW
        r0, r1 = gy * GX, (gy + 1) * GX
        for u in range(DW):
            o = row + u
            z = zs[o]
            if z <= 0.0 or z > DEPTH_MAX:
                continue
            fl = fs[o]
            if fl & 2 and rr() < 0.7:          # grazing angle
                continue
            if fl & 1 and rr() < 0.35:         # dark glass
                continue
            if rr() < 0.004:                   # random speckle
                continue
            gx, fx = u >> 2, (u & 3) / 4.0
            a = field[r0 + gx] + (field[r0 + gx + 1] - field[r0 + gx]) * fx
            b = field[r1 + gx] + (field[r1 + gx + 1] - field[r1 + gx]) * fx
            q = (z / 0.30) ** 2
            zn = z + q * (sig_c * (a + (b - a) * fy) + sig_w * gauss(0.0, 1.0))
            out[o] = int(zn * inv_s + 0.5)
    # holes along depth discontinuities and in the "shadow" right of foreground edges
    res = bytearray(DW * DH * 2)
    n = DW * DH
    for v in range(DH):
        row = v * DW
        for u in range(DW):
            o = row + u
            d = out[o]
            if d == 0:
                continue
            z = zs[o]
            drop = False
            # occlusion shadow: a much nearer surface within 3 px to the left (emitter / camera offset)
            for k in range(1, 4):
                if u - k < 0:
                    break
                zl = zs[o - k]
                if zl > 0 and z - zl > 0.010:
                    drop = True
                    break
            if not drop:
                for oo in (o - 1, o + 1, o - DW, o + DW):
                    if 0 <= oo < n:
                        if abs(zs[oo] - z) > 0.006 and rr() < 0.6:
                            drop = True
                            break
            if not drop:
                res[2 * o] = d & 255
                res[2 * o + 1] = d >> 8
    return bytes(res)


# ---- model files -----------------------------------------------------------------------------------------
HEADER = "# SPDX-License-Identifier: GPL-3.0-or-later\n# Generated by tools/asset_generators/car_rgbd_gen.py\n"


def write_model(out):
    md = os.path.join(out, "model")
    os.makedirs(os.path.join(md, "car_parts"), exist_ok=True)
    h = WWID / 2
    wp = [(0.0, h - WOUT, 0.0), (0.0, h, 0.0)]
    L = [HEADER.rstrip("\n"),
         f"# One toy-car wheel (radius {WR:g} m, width {WWID:g} m, {WOUT * 1000:g} mm of it outside the body): the cylinder",
         "# of its visible part. (No rim circle: ViSP's circle tracking crashed on this sequence in WebAssembly.)",
         f"# Wheel frame: origin at the hub centre, axle along y, outer side at y = +{h:g}.",
         "# The tracker uses cylinders for moving edges and KLT, not for the depth features.",
         "V1", "# 3D Points", f"{len(wp)}                  # Number of points"]
    what = ["axle at the body side", "outer end of the axle (rim centre)"]
    for k, p in enumerate(wp):
        L.append(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}     # Point {k}: {what[k]}")
    L += ["# 3D Lines", "0                  # Number of lines",
          "# Faces from 3D lines", "0                  # Number of faces",
          "# Faces from 3D points", "0                  # Number of faces",
          "# 3D cylinders: index of the two axis end points, radius", "1                  # Number of cylinders",
          f"0 1 {WR:g}",
          "# 3D circles", "0                  # Number of circles", ""]
    with open(os.path.join(md, "car_parts", "wheel.cao"), "w") as f:
        f.write("\n".join(L))

    bp, bf, _ = body_part()
    C = [HEADER.rstrip("\n"),
         "# Generic toy car: boxy body (0.12 x 0.056 x 0.024 m, 10 mm above the table), hatchback cabin up to",
         "# 0.056 m, four round wheels loaded from car_parts/wheel.cao. Object frame: origin on the table under",
         "# the centre of the car, x towards the front, y to the left, z up. Wheel: X_object = Rz(angle) * X_wheel + t.",
         "V1"]
    for name, ang, tr in wheel_placements():
        targ = "; ".join(f"{v:.6f}" for v in tr)
        rot = f", tu=[0; 0; {ang:g} deg]" if ang else ""
        C.append(f'load("car_parts/wheel.cao", t=[{targ}]{rot})  # {name} wheel')
    C += ["# 3D Points", f"{len(bp)}                 # Number of points"]
    for k, p in enumerate(bp):
        C.append(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}     # Point {k}")
    C += ["# 3D Lines", "0", "# Faces from 3D lines", "0",
          "# Faces from 3D points (counter-clockwise seen from outside: outward normal)",
          f"{len(bf)}                 # Number of faces"]
    for idx, tag in bf:
        C.append(f"{len(idx)} " + " ".join(str(i) for i in idx) + f"          # {tag}")
    C += ["# 3D cylinders", "0", "# 3D circles", "0", ""]
    with open(os.path.join(md, "car.cao"), "w") as f:
        f.write("\n".join(C))

    with open(os.path.join(md, "car.xml"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- SPDX-License-Identifier: GPL-3.0-or-later. Tracker settings (colour camera) for the toy car sequence. -->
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
      <edge_threshold>15</edge_threshold>
      <mu1>0.5</mu1>
      <mu2>0.5</mu2>
    </contrast>
    <sample>
      <step>5</step>
    </sample>
  </ecm>
  <klt>
    <mask_border>4</mask_border>
    <max_features>400</max_features>
    <window_size>7</window_size>
    <quality>0.01</quality>
    <min_distance>5</min_distance>
    <harris>0.01</harris>
    <size_block>3</size_block>
    <pyramid_lvl>3</pyramid_lvl>
  </klt>
  <camera>
    <px>{FX:g}</px>
    <py>{FY:g}</py>
    <u0>{CX:g}</u0>
    <v0>{CY:g}</v0>
  </camera>
  <face>
    <angle_appear>70</angle_appear>
    <angle_disappear>80</angle_disappear>
    <near_clipping>0.05</near_clipping>
    <far_clipping>2</far_clipping>
    <fov_clipping>1</fov_clipping>
  </face>
</conf>
""")
    with open(os.path.join(md, "car_depth.xml"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<!-- SPDX-License-Identifier: GPL-3.0-or-later. Tracker settings (depth camera) for the toy car sequence. -->
<conf>
  <depth_normal>
    <!-- 1 = robust SVD plane fit per face: steadier than 0 (robust 1/Z fit) on this small car -->
    <feature_estimation_method>1</feature_estimation_method>
    <PCL_plane_estimation>
      <method>2</method>
      <ransac_max_iter>200</ransac_max_iter>
      <ransac_threshold>0.001</ransac_threshold>
    </PCL_plane_estimation>
    <sampling_step>
      <step_X>1</step_X>
      <step_Y>1</step_Y>
    </sampling_step>
  </depth_normal>
  <depth_dense>
    <sampling_step>
      <step_X>2</step_X>
      <step_Y>2</step_Y>
    </sampling_step>
  </depth_dense>
  <camera>
    <px>{DFX:g}</px>
    <py>{DFY:g}</py>
    <u0>{DCX:g}</u0>
    <v0>{DCY:g}</v0>
  </camera>
  <face>
    <!-- stricter than the colour camera: faces seen at a grazing angle give few, mixed depth points -->
    <angle_appear>60</angle_appear>
    <angle_disappear>65</angle_disappear>
    <near_clipping>0.05</near_clipping>
    <far_clipping>2</far_clipping>
    <fov_clipping>1</fov_clipping>
  </face>
</conf>
""")


# ---- main ---------------------------------------------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.normpath(os.path.join(here, "..", "..", "data", "car")))
    ap.add_argument("--frames", type=int, default=220)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--preview", help="only render --preview-frames (colour PNG + depth PGM) into this directory")
    ap.add_argument("--preview-frames", default="0")
    ap.add_argument("--jpeg-q", type=int, default=3, help="ffmpeg -q:v for color/*.jpg (2 best .. 31)")
    ap.add_argument("--crf", type=int, default=20)
    a = ap.parse_args()

    t0 = time.time()
    G.update(faces=build_scene(), fps=a.fps, frames=a.frames, lut=tone_lut())
    G["wood"] = build_wood()
    G["smap"] = build_shadow_map()
    print(f"scene: {len(G['faces'])} polygons; textures + shadow map in {time.time() - t0:.1f} s", flush=True)

    look = "gblur=sigma=0.6,vignette=angle=PI/5,noise=c0s=4:c0f=t+u:c1s=2:c1f=t+u:c2s=2:c2f=t+u"
    ctx = mp.get_context("fork")
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
        ids = [int(s) for s in a.preview_frames.split(",")]
        with ctx.Pool(min(a.workers, len(ids))) as pool:
            res = pool.map(render_frame, ids)
        for i, (img, dep) in zip(ids, res):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-i", "-", "-vf", look, os.path.join(a.preview, f"{i:04d}.png")], input=img, check=True)
            with open(os.path.join(a.preview, f"{i:04d}_depth.pgm"), "wb") as f:   # 16-bit PGM is big-endian
                f.write(f"P5\n{DW} {DH}\n65535\n".encode())
                f.write(bytes(b for k in range(0, len(dep), 2) for b in (dep[k + 1], dep[k])))
            with open(os.path.join(a.preview, f"{i:04d}.bin"), "wb") as f:
                f.write(dep)
        print(f"preview done in {time.time() - t0:.1f} s")
        return

    out = a.out
    write_model(out)
    cdir, ddir = os.path.join(out, "color"), os.path.join(out, "depth")
    for d, ext in ((cdir, ".jpg"), (ddir, ".zlib")):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(ext):
                os.remove(os.path.join(d, f))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", f"{a.fps:g}", "-i", "-",
           "-filter_complex", f"[0:v]{look},split=2[a][b]",
           "-map", "[a]", "-q:v", str(a.jpeg_q), "-start_number", "0", os.path.join(cdir, "%04d.jpg"),
           "-map", "[b]", "-c:v", "libx264", "-preset", "slow", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", "-metadata", "title=Toy car RGB-D test sequence (colour)",
           os.path.join(out, "video.mp4")]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t1 = time.time()
    dbytes = 0
    with ctx.Pool(a.workers) as pool:
        for i, (img, dep) in enumerate(pool.imap(render_frame, range(a.frames), chunksize=2)):
            ff.stdin.write(img)
            z = zlib.compress(dep, 9)
            dbytes += len(z)
            with open(os.path.join(ddir, f"{i:04d}.bin.zlib"), "wb") as f:
                f.write(z)
            if i % 20 == 0:
                print(f"frame {i}/{a.frames}  {time.time() - t1:.1f} s", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    render_s = time.time() - t1

    poses = [pose_matrix(*camera_pose(i, a.fps, a.frames)) for i in range(a.frames)]
    with open(os.path.join(out, "gt_poses.json"), "w") as f:
        json.dump({"format": "cMo per frame (colour = depth camera), 4x4 row-major, metres; "
                             "object frame = model/car.cao frame",
                   "cMo": [[[round(v, 9) for v in row] for row in P] for P in poses]}, f)
    ident = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    man = {
        "name": "Toy car RGB-D (rendered)",
        "frames": a.frames,
        "fps": a.fps,
        "video": "video.mp4",
        "color": {"width": W, "height": H, "fx": FX, "fy": FY, "cx": CX, "cy": CY, "distortion": None,
                  "dir": "color", "ext": "jpg",
                  "format": "8-bit sRGB JPEG (colour), NNNN.jpg from 0000; pixel (j,i) centre at u=j, v=i"},
        "depth": {"width": DW, "height": DH, "fx": DFX, "fy": DFY, "cx": DCX, "cy": DCY, "distortion": None,
                  "scale_to_m": DEPTH_SCALE, "max_range_m": DEPTH_MAX, "dir": "depth", "ext": "bin.zlib",
                  "format": "zlib stream (RFC 1950; browsers: DecompressionStream('deflate')) of raw uint16 "
                            "little-endian, row-major, no header, width*height values; 0 = no data",
                  "note": "Same camera as the colour image at half resolution: depth pixel (j,i) is the Z of "
                          "colour pixel (2j,2i), so the depth intrinsics are the colour ones divided by 2."},
        "depth_M_color": ident,
        "depth_M_color_note": "Identity: depth and colour come from the same (virtual) camera.",
        "init_cMo": [[round(v, 9) for v in row] for row in poses[0]],
        "init_cMo_note": "ground-truth pose of frame 0",
        "gt_poses": "gt_poses.json",
        "model": {"dir": "model", "cao": "car.cao", "parts_dir": "car_parts", "parts": ["wheel.cao"],
                  "config_color": "car.xml", "config_depth": "car_depth.xml"},
        "generator": "tools/asset_generators/car_rgbd_gen.py",
        "licence": "GPL-3.0-or-later (part of this repository; own procedural content only)",
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=2)
        f.write("\n")
    print(f"rendered {a.frames} frames in {render_s:.1f} s ({a.workers} workers); depth {dbytes / 1e6:.1f} MB; "
          f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
