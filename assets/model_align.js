// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Akbar S.
//
// Initial pose for the camera modes by aligning: the model is drawn over the live image at a starting pose and the
// user drags it onto the real object (or moves the object under it), then starts tracking.
//   drag                       move in the image plane
//   Shift + drag / right drag  rotate (left-right about the vertical of the image, up-down about its horizontal)
//   Alt + drag                 turn about the line of sight
//   wheel / pinch              nearer / farther (two fingers: also turn)
// Arrow keys move, Shift + arrows rotate, + / - change the distance when the canvas has the focus.
// The pose is cMo (row-major 16, metres); rotations are about the centre of the model's box, so it turns in place.

export class PoseAligner {
    constructor(canvas, { onChange = () => {} } = {}) {
        this.canvas = canvas; this.onChange = onChange;
        this.pose = null; this.cam = null; this.centre = [0, 0, 0];
        this.enabled = false;
        this.pointers = new Map();
        const pt = (e) => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) * canvas.width / r.width, (e.clientY - r.top) * canvas.height / r.height]; };
        this.h = {
            down: (e) => {
                if (!this.enabled) return;
                canvas.setPointerCapture?.(e.pointerId);
                this.pointers.set(e.pointerId, { p: pt(e), mode: e.button === 2 || e.shiftKey ? 'rotate' : e.altKey ? 'roll' : 'move' });
                e.preventDefault();
            },
            move: (e) => {
                const s = this.pointers.get(e.pointerId);
                if (!this.enabled || !s) return;
                const p = pt(e);
                if (this.pointers.size === 2) {
                    const [a, b] = [...this.pointers.values()];
                    const before = [a.p, b.p];
                    s.p = p;
                    const after = [a.p, b.p];
                    const d0 = Math.hypot(before[0][0] - before[1][0], before[0][1] - before[1][1]), d1 = Math.hypot(after[0][0] - after[1][0], after[0][1] - after[1][1]);
                    if (d0 > 5 && d1 > 5) this.distance(d0 / d1);
                    const ang = (q) => Math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]);
                    this.roll(ang(after) - ang(before));
                    return;
                }
                const du = p[0] - s.p[0], dv = p[1] - s.p[1];
                s.p = p;
                if (s.mode === 'rotate') this.rotate(du * 0.01, dv * 0.01);
                else if (s.mode === 'roll') this.roll(du * 0.01);
                else this.move(du, dv);
            },
            up: (e) => { this.pointers.delete(e.pointerId); },
            wheel: (e) => { if (!this.enabled) return; e.preventDefault(); this.distance(Math.exp(e.deltaY * 0.0015)); },
            menu: (e) => { if (this.enabled) e.preventDefault(); },
            key: (e) => {
                if (!this.enabled) return;
                const k = e.key, st = 8, ra = 0.05;
                const m = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k];
                if (m) { e.shiftKey ? this.rotate(m[0] * ra * 2, m[1] * ra * 2) : this.move(m[0] * st, m[1] * st); e.preventDefault(); }
                else if (k === '+' || k === '=') { this.distance(0.95); e.preventDefault(); }
                else if (k === '-' || k === '_') { this.distance(1 / 0.95); e.preventDefault(); }
            },
        };
        canvas.addEventListener('pointerdown', this.h.down);
        canvas.addEventListener('pointermove', this.h.move);
        canvas.addEventListener('pointerup', this.h.up);
        canvas.addEventListener('pointercancel', this.h.up);
        canvas.addEventListener('wheel', this.h.wheel, { passive: false });
        canvas.addEventListener('contextmenu', this.h.menu);
        canvas.addEventListener('keydown', this.h.key);
        if (!canvas.hasAttribute('tabindex')) canvas.tabIndex = 0;
    }
    // cMo: start pose (16); cam: {px, py, u0, v0}; min/max: model box (object frame)
    set(cMo, cam, min, max) {
        this.pose = Array.from(cMo); this.cam = cam;
        this.centre = [0, 1, 2].map((i) => (min[i] + max[i]) / 2);
        this.onChange(this.pose);
    }
    // centre of the model in the camera frame
    centreC() { const T = this.pose, c = this.centre; return [0, 1, 2].map((r) => T[r * 4] * c[0] + T[r * 4 + 1] * c[1] + T[r * 4 + 2] * c[2] + T[r * 4 + 3]); }
    move(du, dv) {
        const C = this.centreC(), Z = Math.max(0.02, C[2]);
        this.pose[3] += du * Z / this.cam.px; this.pose[7] += dv * Z / this.cam.py;
        this.onChange(this.pose);
    }
    distance(k) {                      // scale the centre's distance along its line of sight
        const C = this.centreC();
        if (C[2] * k < 0.03 && k < 1) return;
        for (let r = 0; r < 3; r++) this.pose[r * 4 + 3] += C[r] * (k - 1);
        this.onChange(this.pose);
    }
    // rotation dR (camera frame, 3x3 row-major) about the model's centre
    applyRot(dR) {
        const T = this.pose, C = this.centreC();
        const R = [0, 1, 2].map((r) => [T[r * 4], T[r * 4 + 1], T[r * 4 + 2]]);
        const R2 = [0, 1, 2].map((r) => [0, 1, 2].map((c) => dR[r * 3] * R[0][c] + dR[r * 3 + 1] * R[1][c] + dR[r * 3 + 2] * R[2][c]));
        const c = this.centre;
        for (let r = 0; r < 3; r++) {
            for (let k = 0; k < 3; k++) T[r * 4 + k] = R2[r][k];
            T[r * 4 + 3] = C[r] - (R2[r][0] * c[0] + R2[r][1] * c[1] + R2[r][2] * c[2]);
        }
        this.onChange(this.pose);
    }
    rotate(ax, ay) {                   // drag right: about the image vertical (camera y); drag down: about camera x
        const ry = rotAxis([0, 1, 0], -ax), rx = rotAxis([1, 0, 0], ay);
        this.applyRot(mul3(rx, ry));
    }
    roll(a) { this.applyRot(rotAxis([0, 0, 1], a)); }
    dispose() {
        const c = this.canvas, h = this.h;
        c.removeEventListener('pointerdown', h.down); c.removeEventListener('pointermove', h.move);
        c.removeEventListener('pointerup', h.up); c.removeEventListener('pointercancel', h.up);
        c.removeEventListener('wheel', h.wheel); c.removeEventListener('contextmenu', h.menu); c.removeEventListener('keydown', h.key);
    }
}
function rotAxis(u, a) {
    const c = Math.cos(a), s = Math.sin(a), t = 1 - c, [x, y, z] = u;
    return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c];
}
function mul3(A, B) { const C = new Array(9).fill(0); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[i * 3 + j] += A[i * 3 + k] * B[k * 3 + j]; return C; }

// Help text for the pages (HTML)
export const ALIGN_HELP = 'Drag the model onto your object: <b>drag</b> moves it, <b>Shift + drag</b> (or right-drag) rotates it, ' +
    '<b>Alt + drag</b> turns it about the line of sight, the <b>wheel</b> (or a pinch) brings it nearer or farther. ' +
    'You can also hold the object so that it matches the outline. Then click <b>Start tracking</b>.';
