// SPDX-License-Identifier: GPL-3.0-or-later
// Live webcam helpers shared by pose_from_points and visual_servoing:
//  - startCamera / stopCamera with friendly error messages,
//  - grey frames from a <video>, pinhole intrinsics from a horizontal field of view,
//  - DotTarget: finds and tracks the 4 black dots of data/pose/printable_target.pdf with ViSP's DotBlob (vpDot2).
// Numbering rule: dot 1 is the large one, the others follow clockwise (as printed, seen from the front).

/** Open the camera in `video`. Throws an Error whose message is ready to show to the user. */
export async function startCamera(video) {
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia)
        throw new Error('The camera can only be used on a secure page: open this demo over https:// or from http://localhost.');
    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            audio: false, video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'environment' } });
    } catch (e) {
        const msg = {
            NotAllowedError: 'Camera access was not allowed. No problem: the simulation still works. To use the camera, allow it from the camera icon in the address bar and press "Use camera" again.',
            SecurityError: 'Camera access was not allowed. To use the camera, allow it from the camera icon in the address bar and press "Use camera" again.',
            NotFoundError: 'No camera was found on this device. The simulation still works without one.',
            OverconstrainedError: 'No camera was found on this device. The simulation still works without one.',
            NotReadableError: 'The camera seems to be in use by another app. Close it there and press "Use camera" again.',
        }[e.name];
        throw new Error(msg || `The camera could not be opened (${e.name || e.message}).`);
    }
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    if (!video.videoWidth) await new Promise((r) => video.addEventListener('loadedmetadata', r, { once: true }));
    return stream;
}

export function stopCamera(video) {
    const s = video.srcObject;
    if (s) s.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
}

/** Processing size: the video size, scaled down to at most 640 pixels wide. */
export function frameSize(video) {
    const k = Math.min(1, 640 / video.videoWidth);
    return { w: Math.round(video.videoWidth * k), h: Math.round(video.videoHeight * k) };
}

/** Draw the current video frame into ctx (its canvas sized w x h) and return its grey levels (Uint8Array w*h). */
export function grabGray(video, ctx, w, h) {
    ctx.drawImage(video, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data, g = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < g.length; i++, j += 4) g[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
    return g;
}

/** Pinhole intrinsics (square pixels, principal point at the centre) from the horizontal field of view in degrees. */
export function intrinsicsFromFov(w, h, fovDeg) {
    const px = (w / 2) / Math.tan(fovDeg * Math.PI / 360);
    return { px, py: px, u0: w / 2, v0: h / 2 };
}

// ---------------------------------------------------------------------------------------------------------
// 4-dot target

/** Dark, round connected regions: a first, coarse detection used to seed ViSP's blob tracker. */
function findDarkBlobs(g, w, h) {
    const hist = new Uint32Array(256);
    for (let i = 0; i < g.length; i++) hist[g[i]]++;
    let sum = 0, sumB = 0, wB = 0, best = 0, T = 100;          // Otsu threshold
    for (let i = 0; i < 256; i++) sum += i * hist[i];
    for (let t = 0; t < 256; t++) {
        wB += hist[t]; if (!wB) continue;
        const wF = g.length - wB; if (!wF) break;
        sumB += t * hist[t];
        const mB = sumB / wB, mF = (sum - sumB) / wF, s = wB * wF * (mB - mF) ** 2;
        if (s > best) { best = s; T = t; }
    }
    const label = new Int32Array(w * h), stack = new Int32Array(w * h), blobs = [];
    let next = 1;
    for (let start = 0; start < g.length; start++) {
        if (label[start] || g[start] > T) continue;
        let sp = 0, area = 0, su = 0, sv = 0, minU = w, maxU = 0, minV = h, maxV = 0;
        stack[sp++] = start; label[start] = next;
        while (sp) {
            const p = stack[--sp], u = p % w, v = (p - u) / w;
            area++; su += u; sv += v;
            if (u < minU) minU = u; if (u > maxU) maxU = u; if (v < minV) minV = v; if (v > maxV) maxV = v;
            if (u > 0 && !label[p - 1] && g[p - 1] <= T) { label[p - 1] = next; stack[sp++] = p - 1; }
            if (u < w - 1 && !label[p + 1] && g[p + 1] <= T) { label[p + 1] = next; stack[sp++] = p + 1; }
            if (v > 0 && !label[p - w] && g[p - w] <= T) { label[p - w] = next; stack[sp++] = p - w; }
            if (v < h - 1 && !label[p + w] && g[p + w] <= T) { label[p + w] = next; stack[sp++] = p + w; }
        }
        next++;
        const bw = maxU - minU + 1, bh = maxV - minV + 1, fill = area / (bw * bh);
        if (area < 25 || area > 0.05 * w * h || fill < 0.55 || fill > 0.95 || Math.max(bw / bh, bh / bw) > 3) continue;
        if (minU === 0 || minV === 0 || maxU === w - 1 || maxV === h - 1) continue;
        // the ring around the blob must be light (paper)
        const m = Math.ceil(Math.max(bw, bh) * 0.35);
        let ring = 0, n = 0;
        for (let v = minV - m; v <= maxV + m; v += 2) for (let u = minU - m; u <= maxU + m; u += 2) {
            if (u < 0 || v < 0 || u >= w || v >= h || (u >= minU && u <= maxU && v >= minV && v <= maxV)) continue;
            ring += g[v * w + u] > T ? 1 : 0; n++;
        }
        if (!n || ring / n < 0.85) continue;
        blobs.push({ u: su / area, v: sv / area, area });
    }
    return blobs;
}

/** Choose 4 blobs: one large, three smaller of similar size, forming a convex quadrilateral. Returns them ordered. */
function pickTarget(blobs) {
    const c = blobs.sort((a, b) => b.area - a.area).slice(0, 14);
    let best = null, bestScore = Infinity;
    for (let b = 0; b < c.length; b++) for (let i = 0; i < c.length; i++) for (let j = i + 1; j < c.length; j++) for (let k = j + 1; k < c.length; k++) {
        if (i === b || j === b || k === b) continue;
        const s = [c[i], c[j], c[k]], A = s.map((x) => x.area), mean = (A[0] + A[1] + A[2]) / 3;
        const ratio = c[b].area / mean, spread = Math.max(...A) / Math.min(...A);
        if (ratio < 1.4 || ratio > 4 || spread > 2) continue;
        const quad = order([c[b], ...s]);
        if (!quad) continue;
        const dmin = Math.min(...quad.map((p, q) => Math.hypot(p.u - quad[(q + 1) % 4].u, p.v - quad[(q + 1) % 4].v)));
        if (dmin < 4 * Math.sqrt(mean)) continue;           // dots far apart compared with their size
        const score = Math.abs(Math.log(ratio / 2.25)) + Math.log(spread);
        if (score < bestScore) { bestScore = score; best = quad; }
    }
    return best;
}

/** Order [big, a, b, c] clockwise in the image starting from the big dot; null if not a convex quadrilateral. */
function order(p) {
    const cu = p.reduce((s, q) => s + q.u, 0) / 4, cv = p.reduce((s, q) => s + q.v, 0) / 4;
    const a0 = Math.atan2(p[0].v - cv, p[0].u - cu);
    const ang = (q) => { let a = Math.atan2(q.v - cv, q.u - cu) - a0; while (a < 0) a += 2 * Math.PI; return a; };
    const o = [p[0], ...p.slice(1).sort((x, y) => ang(x) - ang(y))];
    let sign = 0;
    for (let i = 0; i < 4; i++) {
        const A = o[i], B = o[(i + 1) % 4], C = o[(i + 2) % 4];
        const z = (B.u - A.u) * (C.v - B.v) - (B.v - A.v) * (C.u - B.u);
        if (Math.abs(z) < 1e-6 || (sign && Math.sign(z) !== sign)) return null;
        sign = Math.sign(z);
    }
    return sign > 0 ? o : null;                            // clockwise on screen (image y axis points down)
}

export class DotTarget {
    constructor(V) { this.V = V; this.dots = null; }
    reset() { if (this.dots) this.dots.forEach((d) => d.delete()); this.dots = null; }

    /** Track (or find) the 4 dots in a grey frame. Returns [{u, v}] x 4 in target order, or null. */
    process(g, w, h) {
        if (this.dots && this.track(g, w, h)) return this.points();
        this.reset();
        const quad = pickTarget(findDarkBlobs(g, w, h));
        if (!quad) return null;
        this.dots = quad.map(() => new this.V.DotBlob());
        const ok = this.dots.every((d, i) => d.initTracking(g, w, h, quad[i].u, quad[i].v, 0));
        if (!ok || !this.sane()) { this.reset(); return null; }
        return this.points();
    }

    points() { return this.dots.map((d) => d.getCog()); }

    track(g, w, h) {
        const before = this.points();
        const lost = [];
        this.dots.forEach((d, i) => { if (!d.track(g, w, h)) lost.push(i); });
        // one small dot lost: look for it with ViSP's blob search, using a tracked small dot as the model
        if (lost.length === 1 && lost[0] !== 0) {
            const i = lost[0], model = this.dots[[1, 2, 3].find((k) => k !== i)];
            const ok = this.dots.map((_, k) => k).filter((k) => k !== i);
            const shift = ok.reduce((s, k) => { const c = this.dots[k].getCog(); return [s[0] + c.u - before[k].u, s[1] + c.v - before[k].v]; }, [0, 0]);
            const pu = before[i].u + shift[0] / ok.length, pv = before[i].v + shift[1] / ok.length;
            const r = Math.max(40, 3 * model.getWidth());
            const u0 = Math.max(0, Math.round(pu - r)), v0 = Math.max(0, Math.round(pv - r));
            const found = model.searchDotsInArea(g, w, h, u0, v0, Math.min(w - u0, 2 * r), Math.min(h - v0, 2 * r))
                .filter((f) => ok.every((k) => { const c = this.dots[k].getCog(); return Math.hypot(c.u - f.u, c.v - f.v) > 5; }))
                .sort((a, b) => Math.hypot(a.u - pu, a.v - pv) - Math.hypot(b.u - pu, b.v - pv));
            if (found.length && this.dots[i].initTracking(g, w, h, found[0].u, found[0].v, 0)) lost.pop();
        }
        return lost.length === 0 && this.sane();
    }

    sane() {                                            // still a convex quadrilateral with the big dot first
        const p = this.points(), A = this.dots.map((d) => d.getArea());
        if (A[0] < 1.2 * Math.max(A[1], A[2], A[3])) return false;
        const o = order(p);
        return !!o && o.every((q, i) => q === p[i]);
    }
}
