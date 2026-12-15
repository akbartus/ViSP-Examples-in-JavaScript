// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Akbar S.
//
// WebGL2 renderer for the render-based tracker demo: it replaces the Panda3D renderer that ViSP's vpRBTracker uses.
// It renders what vpPanda3DGeometryRenderer (OBJECT_NORMALS) gives the tracker: per pixel the surface normal in the
// object frame and the depth Z in metres (0 where there is no object), with the camera intrinsics and the near/far
// clipping that the tracker asks for (RbtTracker.beginFrame()), and reads back the object's bounding box only.
// It also builds a triangle mesh from a ViSP .cao model (faces + cylinders) and draws the overlay of the demo.

import { loadCAOModel } from '../visp/cao.js';

// ---------- mesh ----------

// Triangle mesh from a .cao model: polygon faces (fan-triangulated, outward normal from the vertex order, as in the
// .cao convention) and cylinders (side + both caps, `seg` segments). Also returns the edges to draw (face edges and
// the two rims of each cylinder) and the 3D extents (vpObjectCentricRenderer uses the tight bounds of the mesh).
export function meshFromModel(model, seg = 48) {
    const pos = [], nor = [], edges = [];
    const tri = (a, b, c, n) => { pos.push(...a, ...b, ...c); nor.push(...n, ...n, ...n); };
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
    for (const p of model.polygons) {
        if (p.kind !== 'facePoints' && p.kind !== 'faceLines') continue;
        const P = p.points;
        if (P.length < 3) continue;
        let n = [0, 0, 0];                       // Newell normal (robust for any planar polygon)
        for (let k = 0; k < P.length; k++) {
            const a = P[k], b = P[(k + 1) % P.length];
            n[0] += (a[1] - b[1]) * (a[2] + b[2]); n[1] += (a[2] - b[2]) * (a[0] + b[0]); n[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        n = unit(n);
        for (let k = 1; k + 1 < P.length; k++) tri(P[0], P[k], P[k + 1], n);
        for (let k = 0; k < P.length; k++) edges.push(...P[k], ...P[(k + 1) % P.length]);
    }
    for (const c of model.cylinders) {
        const a = c.p1, b = c.p2, r = c.radius, axis = unit(sub(b, a));
        const ref = Math.abs(axis[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
        const u = unit(cross(axis, ref)), v = cross(axis, u);
        const ring = (o, t) => [0, 1, 2].map((i) => o[i] + r * (Math.cos(t) * u[i] + Math.sin(t) * v[i]));
        const dir = (t) => [0, 1, 2].map((i) => Math.cos(t) * u[i] + Math.sin(t) * v[i]);
        for (let s = 0; s < seg; s++) {
            const t0 = (s / seg) * 2 * Math.PI, t1 = ((s + 1) / seg) * 2 * Math.PI;
            const a0 = ring(a, t0), a1 = ring(a, t1), b0 = ring(b, t0), b1 = ring(b, t1);
            const n0 = dir(t0), n1 = dir(t1);         // smooth side normals
            pos.push(...a0, ...a1, ...b1, ...a0, ...b1, ...b0);
            nor.push(...n0, ...n1, ...n1, ...n0, ...n1, ...n0);
            tri(a, a1, a0, axis.map((x) => -x));       // caps
            tri(b, b0, b1, axis);
            edges.push(...a0, ...a1, ...b0, ...b1);
        }
    }
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < pos.length; k += 3) for (let i = 0; i < 3; i++) {
        min[i] = Math.min(min[i], pos[k + i]); max[i] = Math.max(max[i], pos[k + i]);
    }
    return { positions: new Float32Array(pos), normals: new Float32Array(nor), edges: new Float32Array(edges), min, max };
}

export async function loadMeshFromCao(url) { return meshFromModel(await loadCAOModel(url)); }

// Box of w x d x h (metres): origin at the centre of the bottom face, x along w, y along d, z up.
export function boxMesh(w, d, h) {
    const P = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]
        .map(([x, y, z]) => [x * w / 2, y * d / 2, z * h]);
    const faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3], [1, 2, 6, 5]];
    return meshFromModel({ polygons: faces.map((f) => ({ kind: 'facePoints', points: f.map((i) => P[i]) })), cylinders: [] });
}

// A virtual gift box that stands on the table next to the object, in the object's frame: drawn at the tracked pose, it
// stays put on the table only if that pose is right. Parts are drawn in this order: shadow, box, ribbon.
export function companionParts(min, max) {
    const ext = Math.max(...[0, 1, 2].map((i) => max[i] - min[i]));
    const s = 0.31 * ext, c = [(min[0] + max[0]) / 2, min[1] - 0.12 * ext - s / 2, Math.min(min[2], 0)];
    const part = (w, d, h, z, style) => {
        const m = boxMesh(w, d, h);
        for (const a of [m.positions, m.edges]) for (let k = 0; k < a.length; k += 3) { a[k] += c[0]; a[k + 1] += c[1]; a[k + 2] += c[2] + z; }
        return { mesh: m, style };
    };
    const e = 0.012 * s, r = 0.17 * s;           // the ribbon stands out a little
    return [
        ...[1.3, 1.2, 1.1].map((k) => part(s * k, s * k, e / 4, 0, { fill: [0, 0, 0, 0.14] })),
        part(s, s, s, e, { fill: [0.16, 0.42, 0.95, 1], line: [0.05, 0.16, 0.45, 1] }),
        part(r, s + 2 * e, s + e, e, { fill: [1, 0.8, 0.2, 1] }),
        part(s + 2 * e, r, s + e, e, { fill: [1, 0.8, 0.2, 1] }),
    ];
}

// ---------- WebGL2 ----------

const VS = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNor;
uniform mat4 uMV;      // object -> camera (ViSP camera frame: x right, y down, z forward)
uniform mat4 uP;       // camera -> clip, from the intrinsics
out vec3 vNor;
out float vZ;
void main() {
  vec4 c = uMV * vec4(aPos, 1.0);
  vZ = c.z;
  vNor = aNor;           // object-frame normal, as vpPanda3DGeometryRenderer OBJECT_NORMALS
  gl_Position = uP * c;
}`;
// float target: normal + Z in metres (vpPanda3DGeometryRenderer, SHADER_FRAG_NORMAL_AND_DEPTH)
const FS_GEOM = `#version 300 es
precision highp float;
in vec3 vNor; in float vZ;
out vec4 o;
void main() { o = vec4(normalize(vNor), vZ); }`;
// 8-bit target: same encoding as its "fast" shader (SHADER_FRAG_NORMAL_AND_DEPTH_FAST)
const FS_GEOM_FAST = `#version 300 es
precision highp float;
in vec3 vNor; in float vZ;
uniform float uFar;
out vec4 o;
void main() { o = vec4((normalize(vNor) + 1.0) / 2.0, vZ / uFar); }`;
// overlay: lit, semi-transparent mesh and flat-coloured lines
const FS_SHADE = `#version 300 es
precision highp float;
in vec3 vNor; in float vZ;
uniform mat4 uMV;
uniform vec4 uColor;
uniform float uLit;
out vec4 o;
void main() {
  vec3 n = normalize(mat3(uMV) * vNor);
  float l = mix(1.0, 0.35 + 0.65 * abs(n.z), uLit);
  o = vec4(uColor.rgb * l * uColor.a, uColor.a);
}`;

function compile(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('WebGL shader: ' + gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('WebGL program: ' + gl.getProgramInfoLog(p));
    return p;
}

// Column-major matrices for GL from a row-major cMo (16) and pinhole intrinsics. ViSP pixel (j, i) has its centre at
// u = j, v = i; a GL pixel's centre is at +0.5, and GL rows go bottom-up.
function mvMatrix(M) {
    return new Float32Array([M[0], M[4], M[8], 0, M[1], M[5], M[9], 0, M[2], M[6], M[10], 0, M[3], M[7], M[11], 1]);
}
function projMatrix(px, py, u0, v0, W, H, n, f) {
    const a = (f + n) / (f - n), b = -2 * f * n / (f - n);
    return new Float32Array([2 * px / W, 0, 0, 0, 0, -2 * py / H, 0, 0,
        2 * (u0 + 0.5) / W - 1, 1 - 2 * (v0 + 0.5) / H, a, 1, 0, 0, b, 0]);
}

export class RbtRenderer {
    // W x H image; the canvas (OffscreenCanvas or <canvas>) also receives the overlay drawings.
    // fast: use the 8-bit buffers even when float render targets are available.
    constructor(W, H, canvas = new OffscreenCanvas(W, H), { fast = false } = {}) {
        this.W = W; this.H = H; this.canvas = canvas;
        canvas.width = W; canvas.height = H;
        const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true, preserveDrawingBuffer: true });
        if (!gl) throw Object.assign(new Error('WebGL2 is not available in this browser'), { name: 'NoWebGL2' });
        this.gl = gl;
        this.float = !fast && !!gl.getExtension('EXT_color_buffer_float');   // else 8-bit buffers, like Panda3D's fast mode
        this.progGeom = compile(gl, VS, this.float ? FS_GEOM : FS_GEOM_FAST);
        this.progShade = compile(gl, VS, FS_SHADE);
        this.tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.tex);
        gl.texStorage2D(gl.TEXTURE_2D, 1, this.float ? gl.RGBA32F : gl.RGBA8, W, H);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        this.rb = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, this.rb);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, W, H);
        this.fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.tex, 0);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.rb);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('WebGL framebuffer incomplete');
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        this.meshes = new Map();
        this.buf = null;
    }

    // Upload a mesh (from meshFromModel); `key` names it for later draws.
    setMesh(key, mesh) {
        const gl = this.gl;
        const old = this.meshes.get(key);
        if (old) { gl.deleteVertexArray(old.vao); gl.deleteVertexArray(old.evao); old.bufs.forEach((b) => gl.deleteBuffer(b)); }
        const mk = (data, loc) => {
            const b = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, b);
            gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
            gl.enableVertexAttribArray(loc);
            gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
            return b;
        };
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const b1 = mk(mesh.positions, 0), b2 = mk(mesh.normals, 1);
        const evao = gl.createVertexArray();
        gl.bindVertexArray(evao);
        const b3 = mk(mesh.edges, 0);
        gl.vertexAttrib3f(1, 0, 0, 1);
        gl.bindVertexArray(null);
        this.meshes.set(key, { vao, evao, n: mesh.positions.length / 3, ne: mesh.edges.length / 3, bufs: [b1, b2, b3], mesh });
    }

    // Geometry render for the tracker (vpRBTracker::updateRender): request = RbtTracker.beginFrame() result.
    // Returns { data (Float32Array or Uint8Array, rows bottom-up), x, y, w, h } for RbtTracker.setRender().
    renderGeometry(key, request, cam) {
        const gl = this.gl, m = this.meshes.get(key), { W, H } = this;
        const [l, t, r, b] = request.bbox.map((v) => Math.floor(v));
        const x = Math.max(0, l), y = Math.max(0, t), w = Math.min(W - 1, r) - x + 1, h = Math.min(H - 1, b) - y + 1;
        // GL clipping slightly wider than the tracker's near/far (the box corners touch both planes)
        const n = request.zNear * 0.98, f = request.zFar * 1.02 + 1e-4;
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.viewport(0, 0, W, H);
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(x, H - y - h, w, h);              // only the bounding box (vpObjectCentricRenderer crops too)
        gl.clearColor(0, 0, 0, 0);
        gl.clearDepth(1);
        if (this.float) gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]); else gl.clear(gl.COLOR_BUFFER_BIT);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LESS);
        gl.disable(gl.BLEND);
        gl.disable(gl.CULL_FACE);
        gl.useProgram(this.progGeom);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.progGeom, 'uMV'), false, mvMatrix(request.cMo));
        gl.uniformMatrix4fv(gl.getUniformLocation(this.progGeom, 'uP'), false,
            projMatrix(cam.get_px(), cam.get_py(), cam.get_u0(), cam.get_v0(), W, H, n, f));
        if (!this.float) gl.uniform1f(gl.getUniformLocation(this.progGeom, 'uFar'), request.zFar);
        gl.bindVertexArray(m.vao);
        gl.drawArrays(gl.TRIANGLES, 0, m.n);
        gl.bindVertexArray(null);
        gl.disable(gl.SCISSOR_TEST);
        const len = w * h * 4;
        if (!this.buf || this.buf.length < len) this.buf = this.float ? new Float32Array(len) : new Uint8Array(len);
        const data = this.buf.subarray(0, len);
        gl.readPixels(x, H - y - h, w, h, gl.RGBA, this.float ? gl.FLOAT : gl.UNSIGNED_BYTE, data);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        return { data, x, y, w, h, zFar: request.zFar };
    }

    // Overlay into this.canvas: clear(), then shaded mesh and/or visible edges at cMo (row-major 16).
    clear() {
        const gl = this.gl;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, this.W, this.H);
        gl.clearColor(0, 0, 0, 0);
        gl.clearDepth(1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    }
    drawModel(key, cMo, cam, { fill = null, line = null, hidden = true } = {}) {
        const gl = this.gl, m = this.meshes.get(key), { W, H } = this;
        if (!(cMo[11] > 0.01)) return;
        const p = this.progShade;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, W, H);
        gl.useProgram(p);
        gl.uniformMatrix4fv(gl.getUniformLocation(p, 'uMV'), false, mvMatrix(cMo));
        gl.uniformMatrix4fv(gl.getUniformLocation(p, 'uP'), false,
            projMatrix(cam.get_px(), cam.get_py(), cam.get_u0(), cam.get_v0(), W, H, Math.max(0.005, cMo[11] * 0.2), cMo[11] * 5 + 1));
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LEQUAL);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        // depth pass (hidden-line removal), then the fill colour
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1, 1);
        gl.bindVertexArray(m.vao);
        if (fill || hidden) {
            gl.colorMask(!!fill, !!fill, !!fill, !!fill);
            gl.uniform4fv(gl.getUniformLocation(p, 'uColor'), fill || [0, 0, 0, 0]);
            gl.uniform1f(gl.getUniformLocation(p, 'uLit'), 1);
            gl.drawArrays(gl.TRIANGLES, 0, m.n);
            gl.colorMask(true, true, true, true);
        }
        gl.disable(gl.POLYGON_OFFSET_FILL);
        if (line) {
            if (!hidden) gl.disable(gl.DEPTH_TEST);
            gl.uniform4fv(gl.getUniformLocation(p, 'uColor'), line);
            gl.uniform1f(gl.getUniformLocation(p, 'uLit'), 0);
            gl.bindVertexArray(m.evao);
            gl.drawArrays(gl.LINES, 0, m.ne);
        }
        gl.bindVertexArray(null);
        gl.disable(gl.BLEND);
    }
    // The virtual box next to the object `key` (companionParts). The object's mesh is first drawn into the depth buffer
    // only, so that the real object hides the box where it stands in front of it.
    drawCompanion(key, cMo, cam) {
        const m = this.meshes.get(key);
        if (m.companion !== m.mesh) {
            m.companion = m.mesh;
            const parts = companionParts(m.mesh.min, m.mesh.max);
            parts.forEach((p, i) => this.setMesh(`${key}/box${i}`, p.mesh));
            m.parts = parts.map((p) => p.style);
        }
        this.drawModel(key, cMo, cam);
        m.parts.forEach((style, i) => this.drawModel(`${key}/box${i}`, cMo, cam, style));
    }
    // the depth buffer of the overlay only hides lines of the same draw: clear it between two models
    clearDepth() { const gl = this.gl; gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.clear(gl.DEPTH_BUFFER_BIT); }
}

// One tracking step: beginFrame (pose, clipping, box) -> WebGL render -> setRender -> finishFrame.
// Returns { ok, render: last render (for the buffer views), ms: { render, mask, silhouette, features, vvs, total } }.
export function rbtTrack(tracker, renderer, key, rgba, W, H, cam) {
    const t0 = performance.now();
    const req = tracker.beginFrame(rgba, W, H);
    if (!req.ok) return { ok: false, ms: null };
    const t1 = performance.now();
    const render = renderer.renderGeometry(key, req, cam);
    const ok1 = tracker.setRender(render.data, render.x, render.y, render.w, render.h);
    const t2 = performance.now();
    const ok = ok1 && tracker.finishFrame();
    const t3 = performance.now();
    const c = tracker.getTimings();
    return { ok, render, req, ms: { begin: t1 - t0, render: t2 - t1, mask: c.mask, silhouette: c.silhouette,
        features: c.features, vvs: c.vvs, total: t3 - t0 } };
}
