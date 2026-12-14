// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Akbar S.
//
// Your own 3D model in the tracking demos: small parsers written for this repository (no third-party code) for
// OBJ (+ MTL colours), STL (ASCII / binary), PLY (ASCII / binary, vertex colours), glTF binary .glb (and .gltf with
// embedded buffers; meshes + base colour, textures ignored) and ViSP's .cao, then units, up axis, size and recentring,
// a render mesh for the render-based tracker, and a .cao for ViSP's classic edge / KLT tracker.
// Files are read with the File API in the page: nothing is uploaded anywhere.
//
// Object frame of a prepared model (as the other models of this repository): metres, z up, origin on the table
// under the centre of the object when recentred.

import { loadCAOModel } from '../visp/cao.js';
import { meshFromModel } from '../rbt_tracking/rbt_render.js';

export const LARGE_MESH = 50000;          // above this: warn (each frame renders the mesh)
const MAX_TRIANGLES = 3000000;            // above this: refuse (memory)
export const DEFAULT_COLOR = [0.42, 0.55, 0.78];

// the built-in example models (own procedural models, data/models/README.md)
export const BUILTIN_MODELS = {
    duck: { label: 'Duck', url: new URL('../data/models/duck.obj', import.meta.url).href },
    rabbit: { label: 'Rabbit', url: new URL('../data/models/rabbit.obj', import.meta.url).href },
};

const fail = (msg) => { throw Object.assign(new Error(msg), { friendly: true }); };
const extOf = (name) => (name.match(/\.([a-z0-9]+)$/i)?.[1] || '').toLowerCase();
export const MODEL_EXTENSIONS = ['obj', 'stl', 'ply', 'glb', 'gltf', 'cao'];

// ---------- loading ----------

// Load a model from a URL (OBJ: its mtllib files are fetched next to it).
export async function loadModelFromUrl(url) {
    url = new URL(url, globalThis.location?.href).href;
    const r = await fetch(url);
    if (!r.ok) fail(`Cannot load ${url} (${r.status})`);
    const name = decodeURIComponent(url.split('/').pop().split('?')[0]);
    const buf = await r.arrayBuffer();
    const aux = new Map();
    if (extOf(name) === 'obj') {
        for (const m of new TextDecoder().decode(buf).matchAll(/^\s*mtllib\s+(.+?)\s*$/gm)) {
            const rr = await fetch(new URL(m[1], url)).catch(() => null);
            if (rr?.ok) aux.set(m[1].toLowerCase(), await rr.text());
        }
    }
    return parseModelFile(name, buf, aux);
}

// Load a model from dropped / chosen files: one model file, plus optional .mtl files for an OBJ.
export async function loadModelFromFiles(files) {
    files = [...files];
    const main = files.find((f) => MODEL_EXTENSIONS.includes(extOf(f.name)));
    if (!main) {
        if (files.some((f) => extOf(f.name) === 'mtl')) fail('This is only the material file (.mtl): select the .obj file together with it.');
        fail(`Unsupported file type (${files.map((f) => f.name).join(', ')}). Use OBJ, STL, PLY, GLB or a ViSP .cao file.`);
    }
    const aux = new Map();
    for (const f of files) if (extOf(f.name) === 'mtl') aux.set(f.name.toLowerCase(), await f.text());
    return parseModelFile(main.name, await main.arrayBuffer(), aux);
}

export async function parseModelFile(name, buf, aux = new Map()) {
    const ext = extOf(name);
    let raw;
    if (ext === 'obj') raw = parseOBJ(new TextDecoder().decode(buf), aux);
    else if (ext === 'stl') raw = parseSTL(buf);
    else if (ext === 'ply') raw = parsePLY(buf);
    else if (ext === 'glb') raw = parseGLB(buf);
    else if (ext === 'gltf') raw = parseGLTF(JSON.parse(new TextDecoder().decode(buf)), null);
    else if (ext === 'cao') raw = await parseCAO(new TextDecoder().decode(buf));
    else fail(`Unsupported file type .${ext}. Use OBJ, STL, PLY, GLB or a ViSP .cao file.`);
    raw.name = name.replace(/\.[^.]+$/, '');
    raw.fileName = name;
    raw.format = ext;
    if (!raw.indices.length) fail(`No triangles found in ${name}.`);
    if (raw.indices.length / 3 > MAX_TRIANGLES)
        fail(`${name} has ${(raw.indices.length / 3).toLocaleString('en')} triangles, too many for this page. Simplify it (decimate) below ${LARGE_MESH.toLocaleString('en')} triangles first.`);
    for (let k = 0; k < raw.positions.length; k++) if (!Number.isFinite(raw.positions[k])) fail(`${name} contains invalid coordinates (NaN or infinity).`);
    return raw;
}

// raw = { positions (Float32Array, file units and axes), indices (Uint32Array), vertColors (Float32Array rgb | null),
//         triColors (Float32Array rgb per triangle | null), notes [], caoText? }
function fanPush(out, poly) { for (let k = 1; k + 1 < poly.length; k++) out.push(poly[0], poly[k], poly[k + 1]); }

export function parseMTL(text) {
    const mats = new Map();
    let cur = null;
    for (const line of text.split(/\r?\n/)) {
        const t = line.trim().split(/\s+/);
        if (t[0] === 'newmtl') { cur = t.slice(1).join(' '); mats.set(cur, null); }
        else if (t[0] === 'Kd' && cur !== null) mats.set(cur, t.slice(1, 4).map(Number));
    }
    return mats;
}

export function parseOBJ(text, aux = new Map()) {
    const P = [], C = [], idx = [], triMat = [], notes = [];
    const matIds = new Map();
    let mat = -1, anyColor = false, colorScale = 1;
    const libs = [];
    const lines = text.split(/\r?\n/);
    for (let li = 0; li < lines.length; li++) {
        let line = lines[li];
        while (line.endsWith('\\') && li + 1 < lines.length) line = line.slice(0, -1) + ' ' + lines[++li];
        const t = line.trim().split(/\s+/);
        if (t[0] === 'v') {
            P.push(+t[1], +t[2], +t[3]);
            if (t.length >= 7) { const c = [+t[4], +t[5], +t[6]]; C.push(...c); anyColor = true; if (c.some((x) => x > 1)) colorScale = 255; }
            else C.push(NaN, NaN, NaN);
        } else if (t[0] === 'f') {
            const n = P.length / 3;
            const poly = t.slice(1).filter(Boolean).map((s) => { const i = parseInt(s, 10); return i < 0 ? n + i : i - 1; });
            if (poly.some((i) => !(i >= 0 && i < n))) fail(`OBJ: face on line ${li + 1} uses a vertex that does not exist.`);
            const before = idx.length;
            fanPush(idx, poly);
            for (let k = before; k < idx.length; k += 3) triMat.push(mat);
        } else if (t[0] === 'usemtl') {
            const name = t.slice(1).join(' ');
            if (!matIds.has(name)) matIds.set(name, matIds.size);
            mat = matIds.get(name);
        } else if (t[0] === 'mtllib') libs.push(t.slice(1).join(' '));
    }
    let triColors = null;
    if (matIds.size) {
        const mats = new Map();
        const missing = [];
        for (const lib of libs) {
            const txt = aux.get(lib.toLowerCase()) ?? aux.get(lib.split(/[\\/]/).pop().toLowerCase());
            if (txt == null) missing.push(lib); else for (const [k, v] of parseMTL(txt)) mats.set(k, v);
        }
        if (!libs.length && aux.size) for (const txt of aux.values()) for (const [k, v] of parseMTL(txt)) mats.set(k, v);
        if (missing.length) notes.push(`Material file ${missing.join(', ')} not given: select it together with the .obj for its colours.`);
        const byId = [...matIds.keys()].map((k) => mats.get(k) || null);
        if (byId.some(Boolean)) {
            triColors = new Float32Array(triMat.length * 3);
            triMat.forEach((m, f) => triColors.set((m >= 0 && byId[m]) || DEFAULT_COLOR, 3 * f));
        }
    }
    let vertColors = null;
    if (anyColor) {
        vertColors = new Float32Array(C.length);
        for (let k = 0; k < C.length; k++) vertColors[k] = Number.isFinite(C[k]) ? C[k] / colorScale : DEFAULT_COLOR[k % 3];
    }
    return { positions: new Float32Array(P), indices: new Uint32Array(idx), vertColors, triColors, notes };
}

export function parseSTL(buf) {
    const dv = new DataView(buf);
    const head = new TextDecoder().decode(new Uint8Array(buf, 0, Math.min(buf.byteLength, 512)));
    const n = buf.byteLength >= 84 ? dv.getUint32(80, true) : -1;
    const binary = n >= 0 && 84 + 50 * n === buf.byteLength;
    const P = [];
    if (binary) {
        for (let f = 0; f < n; f++) {
            const o = 84 + 50 * f + 12;
            for (let k = 0; k < 9; k++) P.push(dv.getFloat32(o + 4 * k, true));
        }
    } else if (/^\s*solid/i.test(head)) {
        const text = new TextDecoder().decode(buf);
        for (const m of text.matchAll(/vertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)) P.push(+m[1], +m[2], +m[3]);
        if (P.length % 9) fail('STL: the ASCII file is incomplete (vertex count is not a multiple of 3).');
    } else fail('STL: neither a valid binary STL (size does not match the triangle count) nor an ASCII STL.');
    const { positions, indices } = weld(new Float32Array(P), null, 0);
    return { positions, indices, vertColors: null, triColors: null, notes: [] };
}

const PLY_TYPES = { char: ['Int8', 1], int8: ['Int8', 1], uchar: ['Uint8', 1], uint8: ['Uint8', 1], short: ['Int16', 2], int16: ['Int16', 2],
    ushort: ['Uint16', 2], uint16: ['Uint16', 2], int: ['Int32', 4], int32: ['Int32', 4], uint: ['Uint32', 4], uint32: ['Uint32', 4],
    float: ['Float32', 4], float32: ['Float32', 4], double: ['Float64', 8], float64: ['Float64', 8] };
export function parsePLY(buf) {
    const bytes = new Uint8Array(buf);
    const headEnd = (() => { const s = new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
        const m = /end_header\r?\n/.exec(s); if (!s.startsWith('ply') || !m) fail('PLY: no valid header (must start with "ply" and end with "end_header").');
        return { text: s.slice(0, m.index), end: m.index + m[0].length }; })();
    const elements = [];
    let format = 'ascii';
    for (const line of headEnd.text.split(/\r?\n/)) {
        const t = line.trim().split(/\s+/);
        if (t[0] === 'format') format = t[1];
        else if (t[0] === 'element') elements.push({ name: t[1], count: +t[2], props: [] });
        else if (t[0] === 'property' && elements.length) {
            const e = elements.at(-1);
            if (t[1] === 'list') e.props.push({ list: true, countType: t[2], type: t[3], name: t[4] });
            else e.props.push({ type: t[1], name: t[2] });
        }
    }
    for (const e of elements) for (const p of e.props) for (const ty of [p.type, p.countType].filter(Boolean))
        if (!PLY_TYPES[ty]) fail(`PLY: unknown property type "${ty}".`);
    const vEl = elements.find((e) => e.name === 'vertex');
    if (!vEl) fail('PLY: no vertex element.');
    const P = new Float32Array(vEl.count * 3);
    const pi = ['x', 'y', 'z'].map((n) => vEl.props.findIndex((p) => p.name === n));
    if (pi.some((i) => i < 0)) fail('PLY: vertices need x, y and z.');
    const ci = [['red', 'r', 'diffuse_red'], ['green', 'g', 'diffuse_green'], ['blue', 'b', 'diffuse_blue']]
        .map((names) => vEl.props.findIndex((p) => names.includes(p.name)));
    const hasColor = ci.every((i) => i >= 0);
    const Cv = hasColor ? new Float32Array(vEl.count * 3) : null;
    const colorScale = hasColor ? ci.map((i) => (/float|double/.test(vEl.props[i].type) ? 1 : 255)) : null;
    const idx = [];
    let triColors = null;
    const faceColor = [];
    // value readers
    let readScalar, readListCount;
    if (format === 'ascii') {
        const tokens = new TextDecoder().decode(bytes.subarray(headEnd.end)).split(/\s+/).filter(Boolean);
        let k = 0;
        readScalar = () => { if (k >= tokens.length) fail('PLY: file ends early.'); return +tokens[k++]; };
        readListCount = readScalar;
    } else if (format === 'binary_little_endian' || format === 'binary_big_endian') {
        const dv = new DataView(buf), le = format === 'binary_little_endian';
        let o = headEnd.end;
        const rd = (ty) => { const [fn, sz] = PLY_TYPES[ty]; if (o + sz > buf.byteLength) fail('PLY: file ends early.');
            const v = dv['get' + fn](o, le); o += sz; return v; };
        readScalar = rd; readListCount = rd;
    } else fail(`PLY: unknown format "${format}".`);
    for (const e of elements) {
        const isV = e === vEl, isF = e.name === 'face';
        const fi = isF ? e.props.findIndex((p) => p.list && (p.name === 'vertex_indices' || p.name === 'vertex_index')) : -1;
        const fci = isF ? [['red', 'r'], ['green', 'g'], ['blue', 'b']].map((ns) => e.props.findIndex((p) => ns.includes(p.name))) : [];
        for (let r = 0; r < e.count; r++) {
            const vals = new Array(e.props.length);
            for (let q = 0; q < e.props.length; q++) {
                const p = e.props[q];
                if (p.list) { const n = readListCount(p.countType); const L = new Array(n); for (let j = 0; j < n; j++) L[j] = readScalar(p.type); vals[q] = L; }
                else vals[q] = readScalar(p.type);
            }
            if (isV) {
                for (let c = 0; c < 3; c++) P[3 * r + c] = vals[pi[c]];
                if (hasColor) for (let c = 0; c < 3; c++) Cv[3 * r + c] = vals[ci[c]] / colorScale[c];
            } else if (isF && fi >= 0) {
                const poly = vals[fi];
                if (poly.some((i) => !(i >= 0 && i < vEl.count))) fail('PLY: a face uses a vertex that does not exist.');
                const before = idx.length;
                fanPush(idx, poly);
                if (fci.every((i) => i >= 0)) for (let k = before; k < idx.length; k += 3) faceColor.push(...fci.map((i) => vals[i] / 255));
            }
        }
    }
    if (!elements.some((e) => e.name === 'face')) fail('PLY: no faces (a point cloud cannot be tracked; mesh it first).');
    if (faceColor.length === idx.length) triColors = new Float32Array(faceColor);
    return { positions: P, indices: new Uint32Array(idx), vertColors: Cv, triColors, notes: [] };
}

// ---------- glTF 2.0 ----------
export function parseGLB(buf) {
    const dv = new DataView(buf);
    if (buf.byteLength < 20 || dv.getUint32(0, true) !== 0x46546C67) fail('GLB: not a binary glTF file (wrong magic number).');
    if (dv.getUint32(4, true) !== 2) fail(`GLB: glTF version ${dv.getUint32(4, true)} is not supported (only 2.0).`);
    let o = 12, json = null, bin = null;
    while (o + 8 <= buf.byteLength) {
        const len = dv.getUint32(o, true), type = dv.getUint32(o + 4, true);
        if (type === 0x4E4F534A) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, o + 8, len)));
        else if (type === 0x004E4942 && !bin) bin = new Uint8Array(buf, o + 8, len);
        o += 8 + len;
    }
    if (!json) fail('GLB: no JSON chunk.');
    return parseGLTF(json, bin);
}

const GL_COMP = { 5120: [Int8Array, 127], 5121: [Uint8Array, 255], 5122: [Int16Array, 32767], 5123: [Uint16Array, 65535],
    5125: [Uint32Array, 4294967295], 5126: [Float32Array, 1] };
const GL_NCOMP = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const srgb = (c) => Math.pow(Math.min(1, Math.max(0, c)), 1 / 2.2);

export function parseGLTF(json, bin) {
    const notes = [];
    const unsupported = (json.extensionsRequired || []).filter((e) => e !== 'KHR_materials_unlit' && e !== 'KHR_texture_transform' && e !== 'KHR_mesh_quantization');
    if (unsupported.some((e) => /draco|meshopt/i.test(e))) fail(`glTF: compressed meshes (${unsupported.join(', ')}) are not supported. Export again without Draco / meshopt compression.`);
    if (unsupported.length) fail(`glTF: required extension(s) ${unsupported.join(', ')} not supported.`);
    const buffers = (json.buffers || []).map((b, i) => {
        if (b.uri === undefined) { if (!bin) fail('glTF: binary buffer missing.'); return bin; }
        const m = /^data:[^;]*;base64,(.*)$/.exec(b.uri);
        if (!m) fail(`glTF: buffer ${i} is an external file (${b.uri}). Export as a single binary .glb instead.`);
        const s = atob(m[1]); const u = new Uint8Array(s.length); for (let k = 0; k < s.length; k++) u[k] = s.charCodeAt(k); return u;
    });
    const readAccessor = (ai) => {
        const a = json.accessors[ai];
        if (a.sparse) fail('glTF: sparse accessors are not supported.');
        const [Ctor, maxv] = GL_COMP[a.componentType] || fail('glTF: unknown component type.');
        const nc = GL_NCOMP[a.type], out = new Float32Array(a.count * nc);
        if (a.bufferView === undefined) return out;
        const bv = json.bufferViews[a.bufferView], b = buffers[bv.buffer];
        const es = Ctor.BYTES_PER_ELEMENT, stride = bv.byteStride || es * nc;
        const base = b.byteOffset + (bv.byteOffset || 0) + (a.byteOffset || 0);
        const dv = new DataView(b.buffer);
        const get = { 1: (p) => (Ctor === Int8Array ? dv.getInt8(p) : dv.getUint8(p)), 2: (p) => (Ctor === Int16Array ? dv.getInt16(p, true) : dv.getUint16(p, true)),
            4: (p) => (Ctor === Float32Array ? dv.getFloat32(p, true) : dv.getUint32(p, true)) }[es];
        const norm = a.normalized && Ctor !== Float32Array;
        for (let i = 0; i < a.count; i++) for (let c = 0; c < nc; c++) {
            const v = get(base + i * stride + c * es);
            out[i * nc + c] = norm ? Math.max(v / maxv, -1) : v;
        }
        return out;
    };
    const P = [], C = [], idx = [];
    let anyVertColor = false, texIgnored = false, skipped = 0;
    const matColor = (mi) => {
        const m = json.materials?.[mi];
        const pbr = m?.pbrMetallicRoughness;
        if (pbr?.baseColorTexture) texIgnored = true;
        const f = pbr?.baseColorFactor || [1, 1, 1, 1];
        return (m ? f.slice(0, 3) : DEFAULT_COLOR.map((x) => Math.pow(x, 2.2))).map(srgb);
    };
    const mulM = (A, B) => { const R = new Array(16).fill(0); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) R[j * 4 + i] += A[k * 4 + i] * B[j * 4 + k]; return R; };
    const nodeMatrix = (n) => {
        if (n.matrix) return n.matrix.slice();
        const [x, y, z, w] = n.rotation || [0, 0, 0, 1], [sx, sy, sz] = n.scale || [1, 1, 1], t = n.translation || [0, 0, 0];
        return [(1 - 2 * (y * y + z * z)) * sx, 2 * (x * y + z * w) * sx, 2 * (x * z - y * w) * sx, 0,
            2 * (x * y - z * w) * sy, (1 - 2 * (x * x + z * z)) * sy, 2 * (y * z + x * w) * sy, 0,
            2 * (x * z + y * w) * sz, 2 * (y * z - x * w) * sz, (1 - 2 * (x * x + y * y)) * sz, 0, t[0], t[1], t[2], 1];
    };
    const addMesh = (mi, M) => {
        for (const prim of json.meshes[mi].primitives) {
            const mode = prim.mode ?? 4;
            if (mode < 4 || prim.attributes.POSITION === undefined) { skipped++; continue; }
            if (prim.extensions && Object.keys(prim.extensions).some((e) => /draco|meshopt/i.test(e)))
                fail('glTF: compressed meshes (Draco / meshopt) are not supported. Export again without compression.');
            const pos = readAccessor(prim.attributes.POSITION), nv = pos.length / 3, base = P.length / 3;
            for (let i = 0; i < nv; i++) {
                const x = pos[3 * i], y = pos[3 * i + 1], z = pos[3 * i + 2];
                P.push(M[0] * x + M[4] * y + M[8] * z + M[12], M[1] * x + M[5] * y + M[9] * z + M[13], M[2] * x + M[6] * y + M[10] * z + M[14]);
            }
            const mc = matColor(prim.material);
            if (prim.attributes.COLOR_0 !== undefined) {
                anyVertColor = true;
                const col = readAccessor(prim.attributes.COLOR_0), nc = json.accessors[prim.attributes.COLOR_0].type === 'VEC4' ? 4 : 3;
                for (let i = 0; i < nv; i++) for (let c = 0; c < 3; c++) C.push(srgb(col[i * nc + c] * Math.pow(mc[c], 2.2)));
            } else for (let i = 0; i < nv; i++) C.push(...mc);
            let ind = prim.indices !== undefined ? Array.from(readAccessor(prim.indices)) : Array.from({ length: nv }, (_, i) => i);
            if (mode === 5) { const t = []; for (let k = 0; k + 2 < ind.length; k++) t.push(...(k % 2 ? [ind[k + 1], ind[k], ind[k + 2]] : [ind[k], ind[k + 1], ind[k + 2]])); ind = t; }
            else if (mode === 6) { const t = []; for (let k = 1; k + 1 < ind.length; k++) t.push(ind[0], ind[k], ind[k + 1]); ind = t; }
            const det = M[0] * (M[5] * M[10] - M[6] * M[9]) - M[4] * (M[1] * M[10] - M[2] * M[9]) + M[8] * (M[1] * M[6] - M[2] * M[5]);
            for (let k = 0; k + 2 < ind.length; k += 3) {
                if (det < 0) idx.push(base + ind[k], base + ind[k + 2], base + ind[k + 1]);   // mirrored node: keep outward winding
                else idx.push(base + ind[k], base + ind[k + 1], base + ind[k + 2]);
            }
        }
    };
    const visit = (ni, parentM, depth = 0) => {
        if (depth > 64) fail('glTF: node hierarchy too deep (cycle?).');
        const n = json.nodes[ni], M = mulM(parentM, nodeMatrix(n));
        if (n.mesh !== undefined) addMesh(n.mesh, M);
        for (const c of n.children || []) visit(c, M, depth + 1);
    };
    const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    if (json.nodes?.length) {
        let roots = json.scenes?.[json.scene ?? 0]?.nodes;
        if (!roots) { const child = new Set(json.nodes.flatMap((n) => n.children || [])); roots = json.nodes.map((_, i) => i).filter((i) => !child.has(i)); }
        for (const r of roots) visit(r, I);
    } else (json.meshes || []).forEach((_, i) => addMesh(i, I));
    if (texIgnored) notes.push('Textures are ignored: the model is shown with its base colours only.');
    if (skipped) notes.push(`${skipped} non-triangle primitive(s) (points / lines) skipped.`);
    void anyVertColor;
    return { positions: new Float32Array(P), indices: new Uint32Array(idx), vertColors: new Float32Array(C), triColors: null, notes, defaultUp: 'y' };
}

// ---------- ViSP .cao ----------
export async function parseCAO(text) {
    let model;
    try {
        let first = true;
        model = await loadCAOModel('upload.cao', { baseUrl: 'file:///', fetchText: async (u) => {
            if (first) { first = false; return text; }
            fail(`The .cao file loads another file (${decodeURIComponent(u.split('/').pop())}): upload a single .cao file without load(...) lines.`);
        } });
    } catch (e) { if (e.friendly) throw e; fail('.cao: ' + e.message); }
    const m = meshFromModel(model);
    if (!m.positions.length) fail('.cao: the model has no faces or cylinders, so there is nothing to render (lines alone cannot be shaded).');
    const { positions, indices } = weld(m.positions, null, 0);
    return { positions, indices, vertColors: null, triColors: null, notes: [], caoText: text, caoCounts: model.counts };
}

// Scale and translate the points of a single-file .cao text (and the radii of its cylinders and circles):
// X' = s * X + t. Line-based (one record per line, as ViSP writes them).
export function transformCao(text, s, t) {
    if (s === 1 && !t.some(Boolean)) return text;
    const L = text.split(/\r?\n/);
    const rec = [];                              // indices of the non-comment, non-empty lines
    L.forEach((l, i) => { if (l.split('#')[0].trim()) rec.push(i); });
    let r = 0;
    const next = () => { if (r >= rec.length) fail('.cao: unexpected end of file while scaling.'); return rec[r++]; };
    const nums = (i) => L[i].split('#')[0].trim().split(/\s+/);
    const vline = next();
    const ver = parseInt(L[vline].trim().slice(1), 10) || 1;
    const count = () => parseInt(nums(next())[0], 10) || 0;
    const nP = count();
    for (let k = 0; k < nP; k++) {
        const i = next(), [body, ...cm] = L[i].split('#'), v = body.trim().split(/\s+/);
        const p = v.slice(0, 3).map(Number).map((x, c) => (x * s + t[c]).toFixed(7).replace(/0+$/, '0'));
        L[i] = [...p, ...v.slice(3, ver === 2 ? 5 : 3)].join(' ') + (v.length > (ver === 2 ? 5 : 3) ? ' ' + v.slice(ver === 2 ? 5 : 3).join(' ') : '') + (cm.length ? '   #' + cm.join('#') : '');
    }
    for (let sec = 0; sec < 3; sec++) { const n = count(); for (let k = 0; k < n; k++) next(); }   // lines, faces from lines, faces from points
    if (r < rec.length) {                                                  // cylinders: i1 i2 radius
        const n = count();
        for (let k = 0; k < n; k++) { const i = next(), v = nums(i); v[2] = String(+v[2] * s); L[i] = v.join(' '); }
    }
    if (r < rec.length) {                                                  // circles: radius i1 i2 i3
        const n = count();
        for (let k = 0; k < n; k++) { const i = next(), v = nums(i); v[0] = String(+v[0] * s); L[i] = v.join(' '); }
    }
    return L.join('\n');
}

// ---------- preparing: weld, axes, units, size, recentre ----------

// merge vertices closer than tol (exact when tol = 0); colours follow the first vertex of a group
export function weld(P, colors, tol) {
    const n = P.length / 3, map = new Map(), remap = new Uint32Array(n), out = [], outC = colors ? [] : null;
    const q = tol > 0 ? 1 / tol : 0;
    for (let i = 0; i < n; i++) {
        const x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
        const key = q ? `${Math.round(x * q)},${Math.round(y * q)},${Math.round(z * q)}` : `${x},${y},${z}`;
        let j = map.get(key);
        if (j === undefined) { j = out.length / 3; map.set(key, j); out.push(x, y, z); if (outC) outC.push(colors[3 * i], colors[3 * i + 1], colors[3 * i + 2]); }
        remap[i] = j;
    }
    const indices = new Uint32Array(n);
    for (let i = 0; i < n; i++) indices[i] = remap[i];
    return { positions: new Float32Array(out), indices, colors: outC && new Float32Array(outC), remap };
}

const UNIT_M = { mm: 0.001, cm: 0.01, m: 1 };
export function guessUnits(raw, maxExtent) {
    if (raw.format === 'cao' || raw.format === 'glb' || raw.format === 'gltf') return maxExtent > 20 ? 'mm' : maxExtent > 3 ? 'cm' : 'm';
    return maxExtent >= 25 ? 'mm' : maxExtent >= 1.5 ? 'cm' : 'm';
}
export function defaultUp(raw) { return raw.defaultUp || (raw.format === 'obj' ? 'y' : 'z'); }

// opts: { units: 'auto'|'mm'|'cm'|'m', up: 'auto'|'y'|'z', sizeCm: number|null (largest side), recentre: bool }
export function prepareModel(raw, opts = {}) {
    const up = opts.up && opts.up !== 'auto' ? opts.up : defaultUp(raw);
    const recentre = opts.recentre ?? raw.format !== 'cao';
    // weld (vertex colours / materials stay per triangle corner)
    const nT = raw.indices.length / 3;
    const src = raw.positions;
    const P0 = new Float32Array(src.length);
    for (let i = 0; i < src.length; i += 3) {
        const x = src[i], y = src[i + 1], z = src[i + 2];
        if (up === 'y') { P0[i] = x; P0[i + 1] = -z; P0[i + 2] = y; } else { P0[i] = x; P0[i + 1] = y; P0[i + 2] = z; }
    }
    const bb = bbox(P0);
    const ext = [0, 1, 2].map((c) => bb.max[c] - bb.min[c]), maxExt = Math.max(...ext);
    if (!(maxExt > 0)) fail('The model is flat or empty (all vertices at one point).');
    const autoUnits = guessUnits(raw, maxExt);
    const units = opts.units && opts.units !== 'auto' ? opts.units : autoUnits;
    let s = UNIT_M[units];
    if (opts.sizeCm > 0) s = opts.sizeCm / 100 / maxExt;
    const t = recentre ? [-(bb.min[0] + bb.max[0]) / 2 * s, -(bb.min[1] + bb.max[1]) / 2 * s, -bb.min[2] * s] : [0, 0, 0];
    const P = new Float32Array(P0.length);
    for (let i = 0; i < P.length; i += 3) for (let c = 0; c < 3; c++) P[i + c] = P0[i + c] * s + t[c];
    // weld: positions equal within 1e-6 of the size (seams of glTF / per-face OBJ / STL)
    const corner = new Float32Array(nT * 9);
    for (let k = 0; k < nT * 3; k++) { const v = raw.indices[k]; corner.set(P.subarray(3 * v, 3 * v + 3), 3 * k); }
    const w = weld(corner, null, maxExt * s * 1e-6);
    const cornerColors = new Float32Array(nT * 9);
    for (let k = 0; k < nT * 3; k++) {
        const v = raw.indices[k], f = Math.floor(k / 3);
        const c = raw.vertColors ? raw.vertColors.subarray(3 * v, 3 * v + 3) : raw.triColors ? raw.triColors.subarray(3 * f, 3 * f + 3) : DEFAULT_COLOR;
        cornerColors.set(c, 3 * k);
    }
    // drop degenerate triangles (two equal corners after welding)
    const keep = [];
    for (let f = 0; f < nT; f++) { const a = w.indices[3 * f], b = w.indices[3 * f + 1], c = w.indices[3 * f + 2]; if (a !== b && b !== c && a !== c) keep.push(f); }
    const indices = new Uint32Array(keep.length * 3), colors = new Float32Array(keep.length * 9);
    keep.forEach((f, j) => { indices.set(w.indices.subarray(3 * f, 3 * f + 3), 3 * j); colors.set(cornerColors.subarray(9 * f, 9 * f + 9), 9 * j); });
    if (!keep.length) fail('All triangles of the model are degenerate.');
    const fb = bbox(w.positions);
    const warnings = [];
    if (keep.length > LARGE_MESH) warnings.push(`${keep.length.toLocaleString('en')} triangles: tracking renders the mesh every frame, so it may be slow. Simplify it (decimate) below ${LARGE_MESH.toLocaleString('en')} triangles for smooth tracking.`);
    const sizeCm = maxExt * s * 100;
    if (sizeCm < 1) warnings.push(`The model is only ${sizeCm.toFixed(2)} cm large: check the units.`);
    if (sizeCm > 300) warnings.push(`The model is ${(sizeCm / 100).toFixed(1)} m large: check the units.`);
    const model = {
        name: raw.name, fileName: raw.fileName, format: raw.format, positions: w.positions, indices, cornerColors: colors,
        hasColors: !!(raw.vertColors || raw.triColors), nTris: keep.length, min: fb.min, max: fb.max,
        size: [0, 1, 2].map((c) => fb.max[c] - fb.min[c]), sizeCm, units, autoUnits, up, recentre, scale: s, offset: t,
        notes: raw.notes || [], warnings, cao: null,
    };
    if (raw.caoText) {
        if (up === 'y') warnings.push('A .cao file is in ViSP\'s frame: "Y up" turns it (the .cao written for the tracker is turned too).');
        model.cao = up === 'y' ? caoFromRotated(raw.caoText, s, t) : transformCao(raw.caoText, s, t);
    }
    return model;
}
function caoFromRotated(text, s, t) {   // Y-up .cao: rotate the points (x, y, z) -> (x, -z, y) before scaling
    const L = text.split(/\r?\n/), rec = [];
    L.forEach((l, i) => { if (l.split('#')[0].trim()) rec.push(i); });
    const nP = parseInt(L[rec[1]], 10), ver = parseInt(L[rec[0]].trim().slice(1), 10) || 1;
    for (let k = 0; k < nP; k++) {
        const i = rec[2 + k], v = L[i].split('#')[0].trim().split(/\s+/);
        const [x, y, z] = v.slice(0, 3).map(Number);
        L[i] = [x, -z, y].join(' ') + (ver === 2 ? ' ' + v.slice(3, 5).join(' ') : '');
    }
    return transformCao(L.join('\n'), s, t);
}
function bbox(P) {
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < P.length; i += 3) for (let c = 0; c < 3; c++) { const v = P[i + c]; if (v < min[c]) min[c] = v; if (v > max[c]) max[c] = v; }
    return { min, max };
}

// ---------- topology helpers ----------
function faceNormals(P, I) {
    const nT = I.length / 3, N = new Float64Array(nT * 3), A = new Float64Array(nT);
    for (let f = 0; f < nT; f++) {
        const a = 3 * I[3 * f], b = 3 * I[3 * f + 1], c = 3 * I[3 * f + 2];
        const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
        const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
        const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz);
        A[f] = l / 2;
        if (l > 0) { N[3 * f] = nx / l; N[3 * f + 1] = ny / l; N[3 * f + 2] = nz / l; }
    }
    return { N, A };
}
// undirected edges: Map key -> { a, b, faces: [f...] }
function edgeMap(I) {
    const E = new Map();
    for (let f = 0; f < I.length / 3; f++) for (let k = 0; k < 3; k++) {
        const a = I[3 * f + k], b = I[3 * f + (k + 1) % 3], key = a < b ? a * 4294967296 + b : b * 4294967296 + a;
        let e = E.get(key);
        if (!e) { e = { a: Math.min(a, b), b: Math.max(a, b), faces: [] }; E.set(key, e); }
        e.faces.push(f);
    }
    return E;
}
const ekey = (a, b) => (a < b ? a * 4294967296 + b : b * 4294967296 + a);
const dotN = (N, f, g) => N[3 * f] * N[3 * g] + N[3 * f + 1] * N[3 * g + 1] + N[3 * f + 2] * N[3 * g + 2];

// ---------- render mesh for the RBT renderer (rbt_render.js) and the synthetic scene ----------
// Smooth normals that keep creases sharper than `creaseDeg`; overlay edges = creases + open borders.
export function rbtMesh(model, creaseDeg = 40) {
    const P = model.positions, I = model.indices, nT = I.length / 3;
    const { N, A } = faceNormals(P, I);
    const cosC = Math.cos(creaseDeg * Math.PI / 180);
    const vf = new Array(P.length / 3);
    for (let f = 0; f < nT; f++) for (let k = 0; k < 3; k++) (vf[I[3 * f + k]] ??= []).push(f);
    const pos = new Float32Array(nT * 9), nor = new Float32Array(nT * 9);
    for (let f = 0; f < nT; f++) for (let k = 0; k < 3; k++) {
        const v = I[3 * f + k];
        pos.set(P.subarray(3 * v, 3 * v + 3), 9 * f + 3 * k);
        let x = 0, y = 0, z = 0;
        for (const g of vf[v]) if (g === f || dotN(N, f, g) > cosC) { x += A[g] * N[3 * g]; y += A[g] * N[3 * g + 1]; z += A[g] * N[3 * g + 2]; }
        const l = Math.hypot(x, y, z) || 1;
        nor[9 * f + 3 * k] = x / l; nor[9 * f + 3 * k + 1] = y / l; nor[9 * f + 3 * k + 2] = z / l;
    }
    const edges = [];
    for (const e of edgeMap(I).values()) {
        const sharp = e.faces.length !== 2 || dotN(N, e.faces[0], e.faces[1]) < cosC;
        if (sharp) edges.push(P[3 * e.a], P[3 * e.a + 1], P[3 * e.a + 2], P[3 * e.b], P[3 * e.b + 1], P[3 * e.b + 2]);
    }
    return { positions: pos, normals: nor, colors: new Float32Array(model.cornerColors), edges: new Float32Array(edges),
        min: model.min.slice(), max: model.max.slice(), nTris: nT };
}

// ---------- .cao for ViSP's classic model-based tracker ----------
// ViSP's edge tracker tracks every border of every face of a .cao. A triangle mesh as it is would give one tracked
// line per triangle edge, mostly on smooth surface where the image has no edge. So nearly flat neighbouring
// triangles are merged into larger polygon faces (region growing while the normals stay within `angleDeg` of the
// first triangle's, each face kept a single disc so that its border is one polygon), and collinear border points
// are removed. The face borders are then the sharp creases (dihedral angle >= angleDeg) plus, on curved
// surfaces, artificial borders between two merged faces (`split` lines: no real edge in the image).
export function meshToCao(model, angleDeg = 30, simplifyTol = 0.012) {
    const P = model.positions, I = model.indices, nT = I.length / 3;
    const { N, A } = faceNormals(P, I);
    const E = edgeMap(I);
    const cosA = Math.cos(angleDeg * Math.PI / 180);
    const region = new Int32Array(nT).fill(-1);
    const order = [...Array(nT).keys()].filter((f) => A[f] > 0).sort((f, g) => A[g] - A[f]);
    const faces = [];
    const triEdges = (f) => [0, 1, 2].map((k) => ekey(I[3 * f + k], I[3 * f + (k + 1) % 3]));
    for (const seed of order) {
        if (region[seed] >= 0) continue;
        const rid = faces.length, verts = new Set([I[3 * seed], I[3 * seed + 1], I[3 * seed + 2]]);
        const tris = [seed];
        region[seed] = rid;
        const queue = [seed];
        while (queue.length) {
            const f = queue.shift();
            for (const k of triEdges(f)) {
                const e = E.get(k);
                if (e.faces.length !== 2) continue;           // open border or non-manifold: a face border
                const g = e.faces[0] === f ? e.faces[1] : e.faces[0];
                if (region[g] >= 0 || !(A[g] > 0)) continue;
                if (dotN(N, f, g) < cosA || dotN(N, seed, g) < cosA) continue;
                // keep the region a disc: g shares 1 edge with it and brings a new vertex, or shares 2 edges
                let shared = 0;
                for (const k2 of triEdges(g)) { const e2 = E.get(k2); if (e2.faces.some((h) => h !== g && region[h] === rid)) shared++; }
                if (shared === 1) {
                    const gv = [I[3 * g], I[3 * g + 1], I[3 * g + 2]];
                    const opp = gv.find((v) => !(v === e.a || v === e.b));
                    if (verts.has(opp)) continue;
                    verts.add(opp);
                } else if (shared !== 2) continue;
                region[g] = rid; tris.push(g); queue.push(g);
            }
        }
        faces.push({ tris });
    }
    // border loop of each region (directed edges in triangle order whose other side is another region)
    const loops = [];
    let fallback = 0;
    for (let rid = 0; rid < faces.length; rid++) {
        const next = new Map();
        let ok = true;
        for (const f of faces[rid].tris) for (let k = 0; k < 3; k++) {
            const a = I[3 * f + k], b = I[3 * f + (k + 1) % 3], e = E.get(ekey(a, b));
            if (e.faces.length === 2 && e.faces.every((h) => region[h] === rid)) continue;
            if (next.has(a)) ok = false;
            next.set(a, b);
        }
        let loop = [];
        if (ok && next.size >= 3) {
            const start = next.keys().next().value;
            let v = start;
            do { loop.push(v); v = next.get(v); } while (v !== undefined && v !== start && loop.length <= next.size);
            if (v !== start || loop.length !== next.size) ok = false;
        } else ok = false;
        if (!ok) {             // should not happen with disc regions; fall back to the triangles themselves
            for (const f of faces[rid].tris) loops.push({ rid, loop: [I[3 * f], I[3 * f + 1], I[3 * f + 2]] });
            fallback++;
        } else loops.push({ rid, loop });
    }
    // Simplify the borders: split each loop into chains between junctions (points on 3+ face borders or on an open
    // border), and run Douglas-Peucker once per chain (tolerance `tol`), so that both faces along a chain keep the
    // same points and their sides stay the same ViSP lines.
    const vRegions = new Map();
    for (const { rid, loop } of loops) for (const v of loop) { const s = vRegions.get(v) || new Set(); s.add(rid); vRegions.set(v, s); }
    const isOpen = new Set();
    for (const e of E.values()) if (e.faces.length !== 2) { isOpen.add(e.a); isOpen.add(e.b); }
    const tol = simplifyTol * Math.max(...model.size);
    const segDist = (v, a, b) => {
        const ab = [0, 1, 2].map((c) => P[3 * b + c] - P[3 * a + c]), av = [0, 1, 2].map((c) => P[3 * v + c] - P[3 * a + c]);
        const l2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2, t = l2 > 0 ? Math.max(0, Math.min(1, (av[0] * ab[0] + av[1] * ab[1] + av[2] * ab[2]) / l2)) : 0;
        return Math.hypot(av[0] - t * ab[0], av[1] - t * ab[1], av[2] - t * ab[2]);
    };
    const removed = new Set(), chains = [], seen = new Set();
    for (const { loop } of loops) {
        const n = loop.length;
        const junction = (v) => vRegions.get(v).size !== 2 || isOpen.has(v);
        let starts = loop.map((v, i) => (junction(v) ? i : -1)).filter((i) => i >= 0);
        if (!starts.length) { let m = 0; loop.forEach((v, i) => { if (v < loop[m]) m = i; }); starts = [m]; }
        for (let s = 0; s < starts.length; s++) {
            const i0 = starts[s], i1 = starts[(s + 1) % starts.length];
            const len = ((i1 - i0 + n - 1) % n) + 1;
            let chain = Array.from({ length: len + 1 }, (_, k) => loop[(i0 + k) % n]);
            const rev = chain.slice().reverse();
            for (let k = 0; k < chain.length; k++) { if (rev[k] !== chain[k]) { if (rev[k] < chain[k]) chain = rev; break; } }
            const key = chain.join(',');
            if (seen.has(key) || chain.length < 3) continue;
            seen.add(key);
            chains.push(chain);
            const keepIdx = new Set([0, chain.length - 1]);
            const dp = (i, j) => {
                let far = -1, fd = -1;
                for (let k = i + 1; k < j; k++) { const d = segDist(chain[k], chain[i], chain[j]); if (d > fd) { fd = d; far = k; } }
                if (far < 0) return;
                if (fd > tol || chain[i] === chain[j]) { keepIdx.add(far); dp(i, far); dp(far, j); }
            };
            dp(0, chain.length - 1);
            for (let k = 1; k < chain.length - 1; k++) if (!keepIdx.has(k)) removed.add(chain[k]);
        }
    }
    // a face reduced to 2 points (two nearly straight chains): put back the farthest point of its chains
    for (let pass = 0; pass < 4; pass++) {
        let changed = false;
        for (const { loop } of loops) {
            if (loop.filter((v) => !removed.has(v)).length >= 3) continue;
            let best = -1, bd = -1;
            const kept = loop.filter((v) => !removed.has(v));
            for (const v of loop) if (removed.has(v)) { const d = kept.length === 2 ? segDist(v, kept[0], kept[1]) : 1; if (d > bd) { bd = d; best = v; } }
            if (best >= 0) { removed.delete(best); changed = true; }
        }
        if (!changed) break;
    }
    const isCrease = (a, b) => { const e = E.get(ekey(a, b)); return !e || e.faces.length !== 2 || dotN(N, e.faces[0], e.faces[1]) < cosA; };
    const polys = [];
    for (const { rid, loop } of loops) {
        const keep = loop.filter((v) => !removed.has(v));
        if (keep.length < 3) continue;
        // start at a convex corner, so ViSP's normal from the first three points is the outward one
        let rn = [0, 0, 0];
        for (const f of faces[rid].tris) for (let c = 0; c < 3; c++) rn[c] += A[f] * N[3 * f + c];
        let best = 0, bestV = -Infinity;
        for (let i = 0; i < keep.length; i++) {
            const a = keep[(i + keep.length - 1) % keep.length], v = keep[i], b = keep[(i + 1) % keep.length];
            const u = [0, 1, 2].map((c) => P[3 * v + c] - P[3 * a + c]), w = [0, 1, 2].map((c) => P[3 * b + c] - P[3 * v + c]);
            const cr = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
            const s = (cr[0] * rn[0] + cr[1] * rn[1] + cr[2] * rn[2]) / (Math.hypot(...u) * Math.hypot(...w) * Math.hypot(...rn) || 1);
            if (s > bestV) { bestV = s; best = i; }
        }
        polys.push({ verts: keep.slice(best).concat(keep.slice(0, best)), loop });
    }
    // lines (unique polygon sides), split into creases and artificial borders, by the mesh edge at their start
    const lineSet = new Map();
    const creaseSegs = [], splitSegs = [];
    for (const { verts: poly, loop } of polys) for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length], k = ekey(a, b);
        if (lineSet.has(k)) continue;
        // a side may stand for several mesh edges (straight border points removed): judge it by its first one
        const crease = isCrease(a, loop[(loop.indexOf(a) + 1) % loop.length]);
        lineSet.set(k, crease);
        (crease ? creaseSegs : splitSegs).push(...P.subarray(3 * a, 3 * a + 3), ...P.subarray(3 * b, 3 * b + 3));
    }
    // the .cao text: points used, no separate lines, faces from points
    const used = new Map(), pts = [];
    const pid = (v) => { if (!used.has(v)) { used.set(v, pts.length); pts.push(v); } return used.get(v); };
    const faceLines = polys.map(({ verts }) => verts.map(pid));
    const f6 = (x) => (Math.abs(x) < 5e-8 ? '0' : x.toFixed(7));
    const out = ['V1', `# Converted in the browser from ${model.fileName || model.name} (${model.nTris} triangles): faces merged within ${angleDeg} degrees.`,
        '# Units: metres. Object frame of the prepared model.', '# 3D Points', String(pts.length)];
    for (const v of pts) out.push(`${f6(P[3 * v])} ${f6(P[3 * v + 1])} ${f6(P[3 * v + 2])}`);
    out.push('# 3D Lines', '0', '# Faces from 3D lines', '0', '# Faces from 3D points', String(faceLines.length));
    for (const fl of faceLines) out.push(`${fl.length} ${fl.join(' ')}`);
    out.push('# 3D cylinders', '0', '# 3D circles', '0', '');
    const nLines = lineSet.size, nCrease = [...lineSet.values()].filter(Boolean).length;
    return { text: out.join('\n'), faces: faceLines.length, points: pts.length, lines: nLines, creaseLines: nCrease,
        splitLines: nLines - nCrease, fallback, creaseSegs: new Float32Array(creaseSegs), splitSegs: new Float32Array(splitSegs) };
}

// ---------- the upload panel ----------
// createUploadPanel(container, { onModel(model, raw), onError(msg), cao: bool }) builds a drop zone + file input +
// units / up axis / size / recentre controls inside `container`. onModel is called after every successful load
// and every change of the options.
export function createUploadPanel(container, { onModel, onError = () => {}, note = '' } = {}) {
    container.classList.add('mu-panel');
    if (!document.getElementById('mu-style')) {
        const st = document.createElement('style');
        st.id = 'mu-style';
        st.textContent = `.mu-panel { display: flex; flex-direction: column; gap: 8px; margin: 8px 0; }
.mu-drop { border: 2px dashed var(--outline, #999); border-radius: 12px; padding: 14px 16px; text-align: center; font-size: 13.5px;
  color: var(--on-surface-variant, #555); background: var(--surface-container, #f4f4f4); cursor: pointer; }
.mu-drop.over { border-color: var(--primary, #1a73e8); background: color-mix(in srgb, var(--primary, #1a73e8) 10%, transparent); }
.mu-drop b { color: var(--on-surface, #222); }
.mu-opts { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; font-size: 13px; }
.mu-opts input[type=number] { width: 72px; }
.mu-info { font-size: 13px; color: var(--on-surface-variant, #555); }
.mu-info b { color: var(--on-surface, #222); font-weight: 500; }
.mu-warn { font-size: 13px; color: var(--error, #b3261e); }
.mu-note { font-size: 12.5px; color: var(--on-surface-variant, #555); }
.mu-panel [hidden] { display: none !important; }`;
        document.head.append(st);
    }
    container.innerHTML = `
<div class="mu-drop" tabindex="0" role="button" aria-label="Choose or drop a 3D model file">
  <b>Drop a 3D model here</b> or click to choose a file<br>
  OBJ (+ its .mtl), STL, PLY, GLB or ViSP .cao. The file is read by this page only: nothing leaves your browser.
  <input type="file" multiple accept=".obj,.mtl,.stl,.ply,.glb,.gltf,.cao" hidden>
</div>
<div class="mu-opts" hidden>
  <label title="Units of the numbers in the file">Units <select class="mu-units"><option value="auto">auto</option><option value="mm">mm</option><option value="cm">cm</option><option value="m">m</option></select></label>
  <label title="Which axis of the file points up">Up <select class="mu-up"><option value="auto">auto</option><option value="y">Y up</option><option value="z">Z up</option></select></label>
  <label title="Largest side of the real object; changes the scale">Largest side <input type="number" class="mu-size" min="0.5" max="500" step="0.1"> cm</label>
  <label title="Origin on the table under the centre of the object"><input type="checkbox" class="mu-recentre" checked> Recentre</label>
</div>
<div class="mu-info" hidden></div>
<div class="mu-warn" hidden></div>
<div class="mu-note">${note}</div>`;
    const q = (s) => container.querySelector(s);
    const drop = q('.mu-drop'), input = q('input[type=file]');
    let raw = null;
    const state = { units: 'auto', up: 'auto', sizeCm: null, recentre: true };
    const emit = () => {
        if (!raw) return;
        let model;
        try { model = prepareModel(raw, state); } catch (e) { showError(e); return; }
        q('.mu-opts').hidden = false;
        q('.mu-size').value = model.sizeCm.toFixed(1);
        q('.mu-units').querySelector('option[value=auto]').textContent = `auto (${model.autoUnits})`;
        q('.mu-up').querySelector('option[value=auto]').textContent = `auto (${defaultUp(raw).toUpperCase()} up)`;
        q('.mu-recentre').checked = model.recentre;
        const s = model.size.map((v) => (v * 100).toFixed(1)).join(' × ');
        q('.mu-info').hidden = false;
        q('.mu-info').innerHTML = `<b>${escapeHtml(model.fileName)}</b>: ${model.nTris.toLocaleString('en')} triangles, ${s} cm (x × y × z)` +
            `${model.hasColors ? ', with colours' : ', no colours (shown in blue-grey)'}` + (model.notes.length ? '<br>' + model.notes.map(escapeHtml).join('<br>') : '');
        q('.mu-warn').hidden = !model.warnings.length;
        q('.mu-warn').innerHTML = model.warnings.map(escapeHtml).join('<br>');
        onModel(model, raw);
    };
    const showError = (e) => {
        if (!e.friendly) console.error(e);
        q('.mu-warn').hidden = false;
        q('.mu-warn').textContent = e.friendly ? e.message : `The file could not be read: ${e.message}`;
        onError(q('.mu-warn').textContent);
    };
    const load = async (files) => {
        if (!files?.length) return;
        q('.mu-warn').hidden = true;
        q('.mu-info').hidden = false;
        q('.mu-info').textContent = 'Reading ' + [...files].map((f) => f.name).join(', ') + '…';
        try { raw = await loadModelFromFiles(files); } catch (e) { q('.mu-info').hidden = true; showError(e); return; }
        Object.assign(state, { units: 'auto', up: 'auto', sizeCm: null, recentre: raw.format !== 'cao' });
        q('.mu-units').value = 'auto'; q('.mu-up').value = 'auto';
        emit();
    };
    drop.addEventListener('click', () => input.click());
    drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
    input.addEventListener('change', () => { load(input.files); input.value = ''; });
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); load(e.dataTransfer.files); });
    q('.mu-units').addEventListener('change', (e) => { state.units = e.target.value; state.sizeCm = null; emit(); });
    q('.mu-up').addEventListener('change', (e) => { state.up = e.target.value; emit(); });
    q('.mu-size').addEventListener('change', (e) => { const v = +e.target.value; state.sizeCm = v > 0 ? Math.min(500, Math.max(0.5, v)) : null; emit(); });
    q('.mu-recentre').addEventListener('change', (e) => { state.recentre = e.target.checked; emit(); });
    return { load, get raw() { return raw; }, reemit: emit };
}
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
