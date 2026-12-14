#!/usr/bin/env python3
"""Convert the ViSP-images "castel" (chateau) RGB-D sequence for browser use.

Source: https://github.com/lagadic/visp-images  (folder mbt-depth/castel, GPL-2.0)

Usage:
    python3 -I tools/asset_generators/castle_convert.py <path/to/mbt-depth/castel> [<out_dir>] [--sha <commit>]

Python 3 standard library only. Downloaded data is only parsed, never executed.

Outputs (default out_dir = data/castle next to this repo's tools/):
    color/NNNN.png   source image_NNNN.png copied byte-for-byte (8-bit grayscale PNG, lossless)
    depth/NNNN.bin   raw uint16 little-endian depth, width*height values, row-major, NO header
    model/...        .cao, .init, .0.pos, .xml, depth_M_color.txt copied unchanged
    manifest.json

ViSP facts used (example/tracking/mbtGenericTrackingDepth.cpp, read_data):
  * depth_image_%04d.bin = uint32 LE height, uint32 LE width, then height*width uint16 LE, row-major.
  * depth scale 0.000124986647 m per unit (Creative SR300).
  * cam1 (colour) 615.1674804688 615.1675415039 312.1889953613 243.4373779297, no distortion.
  * cam2 (depth)  476.0536193848 476.0534973145 311.4845581055 246.2832336426 (tracker model: no
    distortion; the point cloud deprojection uses inverse Brown-Conrady coeffs, stored in manifest).
  * depth_M_color is set as the Camera2 transformation, i.e. c2_M_c1: X_depth = depth_M_color * X_color.
  * chateau.0.pos is a vpPoseVector [tx ty tz tux tuy tuz] (metres, theta-u radians) = cMo of colour cam.
"""
import json
import math
import os
import shutil
import struct
import sys
import zlib

DEPTH_SCALE = 0.000124986647
COLOR_K = dict(fx=615.1674804688, fy=615.1675415039, cx=312.1889953613, cy=243.4373779297)
DEPTH_K = dict(fx=476.0536193848, fy=476.0534973145, cx=311.4845581055, cy=246.2832336426)
DEPTH_DEPROJECT_COEFFS = [0.165056542, -0.0508309528, 0.00435937941, 0.00541406544, 0.250085592]
MODEL_FILES = ["chateau.cao", "chateau.init", "chateau.0.pos", "chateau.xml",
               "chateau_depth.xml", "depth_M_color.txt"]


def png_chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png16_gray(path, width, height, values_le_bytes):
    """values_le_bytes: width*height uint16 little-endian. PNG stores big-endian."""
    row_bytes = width * 2
    raw = bytearray()
    for y in range(height):
        row = bytearray(values_le_bytes[y * row_bytes:(y + 1) * row_bytes])
        row[0::2], row[1::2] = row[1::2], row[0::2]  # LE -> BE byte swap
        raw.append(0)  # filter type None
        raw += row
    ihdr = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr)
                + png_chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + png_chunk(b"IEND", b""))


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError("not a PNG: " + path)
    w, h, bit_depth, color_type = struct.unpack(">IIBB", head[16:26])
    return w, h, bit_depth, color_type


def read_numbers(path):
    with open(path) as f:
        return [float(t) for t in f.read().split()]


def thetau_to_matrix(t, tu):
    theta = math.sqrt(sum(v * v for v in tu))
    if theta < 1e-12:
        R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    else:
        ux, uy, uz = (v / theta for v in tu)
        c, s, C = math.cos(theta), math.sin(theta), 1 - math.cos(theta)
        R = [[c + ux * ux * C, ux * uy * C - uz * s, ux * uz * C + uy * s],
             [uy * ux * C + uz * s, c + uy * uy * C, uy * uz * C - ux * s],
             [uz * ux * C - uy * s, uz * uy * C + ux * s, c + uz * uz * C]]
    return [R[0] + [t[0]], R[1] + [t[1]], R[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]]


def main(argv):
    sha = None
    if "--sha" in argv:
        i = argv.index("--sha")
        sha = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) < 2:
        print(__doc__)
        return 2
    src = os.path.abspath(argv[1])
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.abspath(argv[2]) if len(argv) > 2 else os.path.join(here, "..", "..", "data", "castle")
    seq = os.path.join(src, "castel")

    for d in ("color", "depth", "model/chateau_parts"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    # Model + config files, unchanged
    for name in MODEL_FILES:
        shutil.copyfile(os.path.join(src, name), os.path.join(out, "model", name))
    parts = sorted(n for n in os.listdir(os.path.join(src, "chateau_parts")) if n.endswith(".cao"))
    for name in parts:
        shutil.copyfile(os.path.join(src, "chateau_parts", name), os.path.join(out, "model", "chateau_parts", name))

    n = 0
    cw = ch = dw = dh = None
    while True:
        img = os.path.join(seq, "image_%04d.png" % n)
        dep = os.path.join(seq, "depth_image_%04d.bin" % n)
        if not (os.path.isfile(img) and os.path.isfile(dep)):
            break
        w, h, bd, ct = png_size(img)
        if (cw, ch) not in ((None, None), (w, h)):
            raise ValueError("colour size changes at frame %d" % n)
        cw, ch = w, h
        shutil.copyfile(img, os.path.join(out, "color", "%04d.png" % n))

        with open(dep, "rb") as f:
            blob = f.read()
        height, width = struct.unpack("<II", blob[:8])  # ViSP writes height first
        payload = blob[8:]
        if len(payload) != width * height * 2:
            raise ValueError("%s: size mismatch (%d x %d)" % (dep, width, height))
        dw, dh = width, height
        with open(os.path.join(out, "depth", "%04d.bin" % n), "wb") as f:
            f.write(payload)
        # (16-bit PNG copies dropped: the browser reads the raw .bin)
        n += 1
    if n == 0:
        raise SystemExit("no frames found in " + seq)

    pos = read_numbers(os.path.join(src, "chateau.0.pos"))
    dMc = read_numbers(os.path.join(src, "depth_M_color.txt"))
    dMc = [dMc[i * 4:(i + 1) * 4] for i in range(4)]

    manifest = {
        "frames": n,
        "color": dict(width=cw, height=ch, **COLOR_K, distortion=None, dir="color", ext="png",
                      format="8-bit grayscale PNG, copied unchanged from source image_%04d.png"),
        "depth": dict(width=dw, height=dh, **DEPTH_K, scale_to_m=DEPTH_SCALE, dir="depth", ext="bin",
                      format="raw uint16 little-endian, row-major, no header, width*height values; 0 = no data",
                      deproject_coeffs_inverse_brown_conrady=DEPTH_DEPROJECT_COEFFS,
                      note="Tracker uses these intrinsics without distortion; ViSP example builds the point cloud with the coeffs."),
        "depth_M_color": dMc,
        "depth_M_color_note": "Homogeneous transform color->depth camera (c2_M_c1): X_depth = depth_M_color * X_color. ViSP: setCameraTransformationMatrix({Camera2: depth_M_color}).",
        "init_cMo_pose_vector": pos,
        "init_cMo_pose_vector_format": "chateau.0.pos as stored: vpPoseVector [tx, ty, tz, tux, tuy, tuz] (m, theta-u rad), colour camera",
        "init_cMo": thetau_to_matrix(pos[:3], pos[3:6]),
        "model": {"dir": "model", "cao": "chateau.cao", "parts_dir": "chateau_parts", "parts": parts,
                  "init": "chateau.init", "pose": "chateau.0.pos", "config_color": "chateau.xml",
                  "config_depth": "chateau_depth.xml", "depth_M_color": "depth_M_color.txt"},
        "source": {"url": "https://github.com/lagadic/visp-images/tree/%s/mbt-depth/castel" % (sha or "master"),
                   "repo": "https://github.com/lagadic/visp-images", "commit": sha},
        "licence": "GPL-2.0 (ViSP-images, Inria)",
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("frames:", n, "colour %dx%d depth %dx%d ->" % (cw, ch, dw, dh), out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
