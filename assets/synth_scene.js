// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Akbar S.
//
// Synthetic test sequence, rendered in the browser with WebGL2: any model (a mesh from model_upload.js rbtMesh(), or
// rbt_render.js meshFromModel()) stands on a procedural wooden table and is filmed by a hand-held-like camera that
// moves around it. Every frame's true pose is known, so a tracker can be measured against it without a video.
// Look of the frames: lit vertex colours, a soft contact shadow, a little blur (3 x 3 binomial), sensor noise and
// vignetting; none of these moves the edges, so the poses stay exact.
// Poses: cMo, row-major, metres; ViSP camera frame (x right, y down, z forward); pinhole without distortion.

// ---------- small rigid-motion helpers (row-major 4 x 4 as flat arrays of 16) ----------
export function mul4(A, B) {
    const C = new Array(16).fill(0);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) C[i * 4 + j] += A[i * 4 + k] * B[k * 4 + j];
    return C;
}
export function inv4(M) {      // rigid inverse
    const R = [M[0], M[4], M[8], M[1], M[5], M[9], M[2], M[6], M[10]];
    const t = [M[3], M[7], M[11]];
    const ti = [0, 1, 2].map((i) => -(R[i * 3] * t[0] + R[i * 3 + 1] * t[1] + R[i * 3 + 2] * t[2]));
    return [R[0], R[1], R[2], ti[0], R[3], R[4], R[5], ti[1], R[6], R[7], R[8], ti[2], 0, 0, 0, 1];
}
const norm3 = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
// cMw of a camera at `eye` looking at `target` (world z up), rolled by `roll` radians about its optical axis
export function lookAt(eye, target, roll = 0) {
    const z = norm3([0, 1, 2].map((i) => target[i] - eye[i]));
    let x = norm3(cross3(z, [0, 0, 1]));
    if (!Number.isFinite(x[0]) || Math.hypot(...cross3(z, [0, 0, 1])) < 1e-6) x = [1, 0, 0];
    let y = cross3(z, x);
    const c = Math.cos(roll), s = Math.sin(roll);
    const xr = [0, 1, 2].map((i) => c * x[i] + s * y[i]), yr = [0, 1, 2].map((i) => -s * x[i] + c * y[i]);
    x = xr; y = yr;
    const R = [x, y, z];            // rows: camera axes in the world frame
    const t = R.map((r) => -(r[0] * eye[0] + r[1] * eye[1] + r[2] * eye[2]));
    return [...R[0], t[0], ...R[1], t[1], ...R[2], t[2], 0, 0, 0, 1];
}
// wMo that stands a mesh with extents min/max on the table (z = 0), centred
export function onTable(min, max) {
    return [1, 0, 0, -(min[0] + max[0]) / 2, 0, 1, 0, -(min[1] + max[1]) / 2, 0, 0, 1, -min[2], 0, 0, 0, 1];
}
// A natural first view of an object (for the camera-mode alignment): from the front-right, `elevDeg` above,
// at the distance where its bounding sphere fills `fill` of the image height. Returns cMo (16).
export function viewPose(min, max, px, H, { azDeg = -35, elevDeg = 30, fill = 0.55 } = {}) {
    const wMo = onTable(min, max);
    const R = 0.5 * Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
    const d = px * 2 * R / (fill * H);
    const ct = [0, 0, 0.45 * (max[2] - min[2])];
    const az = azDeg * Math.PI / 180, el = elevDeg * Math.PI / 180;
    const eye = [ct[0] + d * Math.cos(el) * Math.cos(az), ct[1] + d * Math.cos(el) * Math.sin(az), ct[2] + d * Math.sin(el)];
    return mul4(lookAt(eye, ct), wMo);
}

// ---------- seeded random numbers ----------
function rng(seed) {
    let s = (seed >>> 0) || 1;
    return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

// ---------- shaders ----------
const VS_OBJ = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNor;
layout(location = 2) in vec3 aCol;
uniform mat4 uMV; uniform mat4 uP;
out vec3 vN; out vec3 vC; out vec3 vPc;
void main() {
  vec4 c = uMV * vec4(aPos, 1.0);
  vPc = c.xyz; vN = mat3(uMV) * aNor; vC = aCol;
  gl_Position = uP * c;
}`;
const FS_OBJ = `#version 300 es
precision highp float;
in vec3 vN; in vec3 vC; in vec3 vPc;
uniform vec3 uL;      // light direction (towards the light), camera frame
uniform vec3 uUp;     // world up, camera frame
out vec4 o;
void main() {
  vec3 n = normalize(vN);
  vec3 v = normalize(-vPc);
  if (dot(n, v) < 0.0) n = -n;
  float dif = max(dot(n, uL), 0.0);
  float sky = 0.5 + 0.5 * dot(n, uUp);
  vec3 h = normalize(uL + v);
  float spec = pow(max(dot(n, h), 0.0), 48.0) * 0.22;
  vec3 col = vC * (0.22 + 0.18 * sky + 0.68 * dif) + vec3(spec);
  o = vec4(col, 1.0);
}`;
const VS_TABLE = `#version 300 es
layout(location = 0) in vec2 aXY;
uniform mat4 uMV; uniform mat4 uP;
out vec2 vXY; out vec3 vPc;
void main() {
  vec4 c = uMV * vec4(aXY, 0.0, 1.0);
  vXY = aXY; vPc = c.xyz;
  gl_Position = uP * c;
}`;
const FS_TABLE = `#version 300 es
precision highp float;
in vec2 vXY; in vec3 vPc;
uniform sampler2D uTex;
uniform vec3 uL; uniform vec3 uUp;
uniform vec2 uShadowC; uniform vec2 uShadowR;
uniform vec3 uBg;
out vec4 o;
void main() {
  vec3 alb = texture(uTex, vXY / 0.5).rgb;
  float dif = max(dot(uUp, uL), 0.0);
  vec2 q = (vXY - uShadowC) / uShadowR;
  float sh = 1.0 - 0.55 * exp(-dot(q, q) * 1.4);
  vec3 col = alb * (0.45 + 0.55 * dif) * sh;
  float fog = clamp((length(vPc) - 1.2) / 2.5, 0.0, 1.0);
  o = vec4(mix(col, uBg, fog), 1.0);
}`;
function program(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(t);
        gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('WebGL shader: ' + gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('WebGL program: ' + gl.getProgramInfoLog(p));
    return p;
}
const mvGL = (M) => new Float32Array([M[0], M[4], M[8], 0, M[1], M[5], M[9], 0, M[2], M[6], M[10], 0, M[3], M[7], M[11], 1]);
function projGL(px, py, u0, v0, W, H, n, f) {
    const a = (f + n) / (f - n), b = -2 * f * n / (f - n);
    return new Float32Array([2 * px / W, 0, 0, 0, 0, -2 * py / H, 0, 0, 2 * (u0 + 0.5) / W - 1, 1 - 2 * (v0 + 0.5) / H, a, 1, 0, 0, b, 0]);
}

// procedural walnut table top, seamless (periodic sums of sines), 512 x 512
function woodTexture(seed = 3) {
    const S = 512, img = new ImageData(S, S), r = rng(seed);
    const waves = Array.from({ length: 10 }, (_, k) => ({ fx: 1 + Math.floor(r() * 4), fy: Math.floor(r() * 3) - 1, ph: r() * 6.283, a: 0.6 / (1 + k * 0.5) }));
    const fine = Array.from({ length: 8 }, () => ({ fx: 2 + Math.floor(r() * 10), fy: 20 + Math.floor(r() * 30), ph: r() * 6.283 }));
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
        const u = x / S, v = y / S;
        let w = 0;
        for (const q of waves) w += q.a * Math.sin(6.283 * (q.fx * u + q.fy * v) + q.ph);
        const ring = 0.5 + 0.5 * Math.sin(6.283 * (16 * v + 0.3 * w));
        let g = 0;
        for (const q of fine) g += Math.sin(6.283 * (q.fx * u + q.fy * v) + q.ph);
        const t = Math.pow(ring, 4) * 0.32 + 0.1 * g / 8 + 0.06 * Math.sin(6.283 * 90 * v + 2 * w) + 0.1 * w;
        const k = 4 * (y * S + x);
        img.data[k] = 120 - 55 * t; img.data[k + 1] = 80 - 38 * t; img.data[k + 2] = 50 - 24 * t; img.data[k + 3] = 255;
    }
    return img;
}

export class SyntheticSequence {
    // mesh: { positions, normals, colors? (per vertex rgb 0..1), min, max }
    constructor(mesh, { W = 640, H = 480, f = 600, N = 200, seed = 7, color = [0.42, 0.55, 0.78] } = {}) {
        this.W = W; this.H = H; this.N = N;
        this.cam = { fx: f, fy: f, cx: W / 2, cy: H / 2 };
        this.canvas = new OffscreenCanvas(W, H);
        const gl = this.canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true });
        if (!gl) throw Object.assign(new Error('WebGL2 is not available in this browser'), { name: 'NoWebGL2' });
        this.gl = gl;
        this.pObj = program(gl, VS_OBJ, FS_OBJ);
        this.pTab = program(gl, VS_TABLE, FS_TABLE);
        // object buffers
        this.vao = gl.createVertexArray();
        gl.bindVertexArray(this.vao);
        const nV = mesh.positions.length / 3;
        const colors = mesh.colors && mesh.colors.length === mesh.positions.length ? mesh.colors
            : new Float32Array(nV * 3).map((_, i) => color[i % 3]);
        [mesh.positions, mesh.normals, colors].forEach((data, loc) => {
            const b = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
            gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
        });
        this.nV = nV;
        // table quad (3 m) and its texture
        this.tvao = gl.createVertexArray();
        gl.bindVertexArray(this.tvao);
        const tb = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, tb);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-3, -3, 3, -3, 3, 3, -3, -3, 3, 3, -3, 3]), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        gl.bindVertexArray(null);
        this.tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, woodTexture(seed + 1));
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
        const an = gl.getExtension('EXT_texture_filter_anisotropic');
        if (an) gl.texParameterf(gl.TEXTURE_2D, an.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(an.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));

        // the camera path: front-right to the left side, 30-42 degrees above, a hand-held wobble
        const { min, max } = mesh;
        this.wMo = onTable(min, max);
        const R = 0.5 * Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]);
        this.R = R;
        const hgt = max[2] - min[2];
        const d0 = f * 2 * R / (0.6 * H);
        const r = rng(seed);
        const wob = () => Array.from({ length: 4 }, (_, k) => ({ f: [1.7, 3.1, 5.3, 8.9][k], ph: r() * 6.283, a: 1 / (1 + k) }));
        const W6 = Array.from({ length: 7 }, wob);
        const wv = (w, t) => w.reduce((s, q) => s + q.a * Math.sin(6.283 * q.f * t + q.ph), 0) / 2.08;
        this.gt = []; this.cMw = [];
        for (let i = 0; i < N; i++) {
            const t = i / (N - 1);
            const az = (-35 + 110 * t + 4 * wv(W6[0], t)) * Math.PI / 180;
            const el = (32 + 10 * Math.sin(Math.PI * t) + 3 * wv(W6[1], t)) * Math.PI / 180;
            const d = d0 * (1 + 0.1 * wv(W6[2], t));
            const ct = [0.06 * R * wv(W6[3], t), 0.06 * R * wv(W6[4], t), 0.45 * hgt + 0.05 * R * wv(W6[5], t)];
            const eye = [ct[0] + d * Math.cos(el) * Math.cos(az), ct[1] + d * Math.cos(el) * Math.sin(az), ct[2] + d * Math.sin(el)];
            const cMw = lookAt(eye, ct, 4 * Math.PI / 180 * wv(W6[6], t));
            this.cMw.push(cMw);
            const cMo = mul4(cMw, this.wMo);
            this.gt.push([cMo.slice(0, 4), cMo.slice(4, 8), cMo.slice(8, 12), cMo.slice(12, 16)]);
        }
        this.init_cMo = this.gt[0];
        this.seed = seed;
        this.out = new OffscreenCanvas(W, H);
        this.octx = this.out.getContext('2d', { willReadFrequently: true });
        this.cached = -1;
        this.buf = new Uint8Array(W * H * 4);
        this.img = new ImageData(W, H);
    }

    // RGBA pixels of frame i (Uint8ClampedArray W*H*4)
    rgba(i) { this.render(i); return this.img.data; }
    // frame i on an OffscreenCanvas, for drawImage()
    image(i) { this.render(i); return this.out; }

    render(i) {
        if (this.cached === i) return;
        const { gl, W, H } = this, c = this.cam;
        const cMw = this.cMw[i], cMo = mul4(cMw, this.wMo);
        const rot = (v) => [0, 1, 2].map((r) => cMw[r * 4] * v[0] + cMw[r * 4 + 1] * v[1] + cMw[r * 4 + 2] * v[2]);
        const L = rot(norm3([0.35, 0.55, 0.85])), U = rot([0, 0, 1]);
        const P = projGL(c.fx, c.fy, c.cx, c.cy, W, H, 0.01, 20);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, W, H);
        const bg = [0.78, 0.80, 0.83];
        gl.clearColor(...bg, 1); gl.clearDepth(1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
        // table
        gl.useProgram(this.pTab);
        const u = (p, n) => gl.getUniformLocation(p, n);
        gl.uniformMatrix4fv(u(this.pTab, 'uMV'), false, mvGL(cMw));
        gl.uniformMatrix4fv(u(this.pTab, 'uP'), false, P);
        gl.uniform3fv(u(this.pTab, 'uL'), L); gl.uniform3fv(u(this.pTab, 'uUp'), U); gl.uniform3fv(u(this.pTab, 'uBg'), bg);
        gl.uniform2f(u(this.pTab, 'uShadowC'), -0.15 * this.R, -0.2 * this.R);
        gl.uniform2f(u(this.pTab, 'uShadowR'), 0.75 * this.R, 0.75 * this.R);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex);
        gl.uniform1i(u(this.pTab, 'uTex'), 0);
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(2, 2);
        gl.bindVertexArray(this.tvao);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.disable(gl.POLYGON_OFFSET_FILL);
        // object
        gl.useProgram(this.pObj);
        gl.uniformMatrix4fv(u(this.pObj, 'uMV'), false, mvGL(cMo));
        gl.uniformMatrix4fv(u(this.pObj, 'uP'), false, P);
        gl.uniform3fv(u(this.pObj, 'uL'), L); gl.uniform3fv(u(this.pObj, 'uUp'), U);
        gl.bindVertexArray(this.vao);
        gl.drawArrays(gl.TRIANGLES, 0, this.nV);
        gl.bindVertexArray(null);
        gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, this.buf);
        // camera look: flip rows, 3 x 3 binomial blur, vignetting, noise
        const s = this.buf, d = this.img.data, r = rng(this.seed * 7919 + i * 104729 + 1);
        const row = W * 4;
        const cx = W / 2, cy = H / 2, rr = 1 / (cx * cx + cy * cy);
        for (let y = 0; y < H; y++) {
            const sy = H - 1 - y, y0 = Math.max(0, sy - 1), y1 = Math.min(H - 1, sy + 1);
            for (let x = 0; x < W; x++) {
                const x0 = Math.max(0, x - 1), x1 = Math.min(W - 1, x + 1);
                const vig = 1 - 0.16 * ((x - cx) ** 2 + (y - cy) ** 2) * rr;
                const n = (r() + r() + r() - 1.5) * 4.5;
                const o = y * row + x * 4;
                for (let ch = 0; ch < 3; ch++) {
                    const at = (yy, xx) => s[yy * row + xx * 4 + ch];
                    const v = (at(y0, x0) + 2 * at(y0, x) + at(y0, x1) + 2 * at(sy, x0) + 4 * at(sy, x) + 2 * at(sy, x1)
                        + at(y1, x0) + 2 * at(y1, x) + at(y1, x1)) / 16;
                    d[o + ch] = v * vig + n;
                }
                d[o + 3] = 255;
            }
        }
        this.octx.putImageData(this.img, 0, 0);
        this.cached = i;
    }
    dispose() { this.gl.getExtension('WEBGL_lose_context')?.loseContext(); }
}
