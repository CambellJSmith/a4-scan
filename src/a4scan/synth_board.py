"""Ground-truth circuit boards for the test bench: exact pads, holes and slots.

The top of the board is a class map with 0.01 mm cells, the holes are real holes: rays go
down them and see the plated wall or the paper underneath.
"""
from __future__ import annotations

import cv2
import numpy as np
from numba import njit, prange

from .geometry import undistort_pt
from .synth import _fbm, _noise, _normal, _trace

CELL = 0.01
VOID, MASK, TRACE, METAL, SILK, INK = 0, 1, 2, 3, 4, 5


def rr_sdf(x, y, a, b, r, ang=0.0):
    """Signed distance to a rounded rectangle with half sizes a, b and corner radius r."""
    c, s = np.cos(ang), np.sin(ang)
    qx, qy = np.abs(c * x + s * y) - (a - r), np.abs(-s * x + c * y) - (b - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


class Board:
    """Shapes are (x, y, half length, half width, corner radius, angle) in board coordinates."""

    def __init__(self, w, h, t, corner=0.0, yaw=0.0, at=(0.0, 0.0), mask=(0.02, 0.16, 0.05), metal=(0.78, 0.60, 0.30),
                 gloss=0.5):
        self.w, self.h, self.t, self.corner, self.yaw, self.at = w, h, t, corner, np.deg2rad(yaw), at
        self.mask, self.metal, self.gloss = mask, metal, gloss
        self.pads, self.holes, self.silk, self.traces, self.text = [], [], [], [], []
        self.dots, self.notches = [], []

    def pad(self, x, y, l, w=None, r=0.0, ang=0.0):
        w = l if w is None else w
        self.pads.append((x, y, l / 2, w / 2, r, np.deg2rad(ang)))

    def round_pad(self, x, y, d, hole=0.0):
        self.pad(x, y, d, d, d / 2)
        if hole:
            self.hole(x, y, hole)

    def hole(self, x, y, d, l=None, ang=0.0, plated=True):
        l = d if l is None else l
        self.holes.append((x, y, l / 2, d / 2, d / 2, np.deg2rad(ang), float(plated)))

    def raster(self):
        W, H = int(round(self.w / CELL)), int(round(self.h / CELL))
        m = np.full((H, W), MASK, np.uint8)

        def put(s, cls, grow=0.0):
            x, y, a, b, r, ang = s[:6]
            e = np.hypot(a, b) + grow + 0.05
            i0, i1 = [int(np.clip((v + self.w / 2) / CELL, 0, W)) for v in (x - e, x + e)]
            j0, j1 = [int(np.clip((v + self.h / 2) / CELL, 0, H)) for v in (y - e, y + e)]
            X = (np.arange(i0, i1) + 0.5) * CELL - self.w / 2 - x
            Y = (np.arange(j0, j1) + 0.5) * CELL - self.h / 2 - y
            d = rr_sdf(X[None], Y[:, None], a + grow, b + grow, r + grow if r or grow else 0.0, ang)
            m[j0:j1, i0:i1][d < 0] = cls

        for x0, y0, x1, y1, w in self.traces:
            l = np.hypot(x1 - x0, y1 - y0)
            put(((x0 + x1) / 2, (y0 + y1) / 2, l / 2 + w / 2, w / 2, w / 2, np.arctan2(y1 - y0, x1 - x0)), TRACE)
        for s in self.silk:
            put(s, SILK)
        for x, y, s, size in self.text:
            im = np.ascontiguousarray(m[::-1])
            cv2.putText(im, s, (int((x + self.w / 2) / CELL), H - int((y + self.h / 2) / CELL)),
                        cv2.FONT_HERSHEY_SIMPLEX, size / CELL / 22, SILK, max(int(0.15 / CELL), 1), cv2.LINE_8)
            m = np.ascontiguousarray(im[::-1])
        for s in self.pads:
            put(s, METAL)
        for s in self.dots:
            put(s, INK)
        for s in self.holes + self.notches:
            put(s, VOID)
        X = (np.arange(W) + 0.5) * CELL - self.w / 2
        Y = (np.arange(H) + 0.5) * CELL - self.h / 2
        for j0 in range(0, H, 500):
            m[j0:j0 + 500][rr_sdf(X[None], Y[j0:j0 + 500, None], self.w / 2, self.h / 2, self.corner) > 0] = VOID
        return m

    def packed(self):
        return dict(cls=self.raster(), pose=np.array([*self.at, np.cos(self.yaw), np.sin(self.yaw), self.t]),
                    holes=np.array(self.holes + self.notches, float).reshape(-1, 7),
                    rim=np.array([self.w / 2, self.h / 2, self.corner]),
                    col=np.array([[0, 0, 0], self.mask, np.array(self.mask) * 1.45 + 0.012, self.metal, [0.78, 0.78, 0.76], [0.02, 0.02, 0.02]], float),
                    gloss=float(self.gloss))

    def truth(self):
        return dict(size=[self.w, self.h, self.t], corner=self.corner, yaw=self.yaw, at=list(self.at),
                    pads=[list(map(float, p)) for p in self.pads], holes=[list(map(float, p)) for p in self.holes],
                    notches=[list(map(float, p)) for p in self.notches])


@njit(cache=True, fastmath=True)
def _cls(cls, x, y):
    H, W = cls.shape
    i, j = int(np.floor(x / CELL + W / 2)), int(np.floor(y / CELL + H / 2))
    if i < 0 or j < 0 or i >= W or j >= H:
        return 0
    return cls[j, i]


@njit(cache=True, fastmath=True)
def _plate(cls, pose, ox, oy, oz, dx, dy, dz):
    """First hit of a ray with the board: (t, class at the top or -1 for a wall). t < 0: none.
    Coordinates are world; works for rays going down (view) and up (light)."""
    T = pose[4]
    if abs(dz) < 1e-9:
        return -1.0, 0
    t0, t1 = (T - oz) / dz, (0.0 - oz) / dz
    if t0 > t1:
        t0, t1 = t1, t0
    t0 = max(t0, 0.0)
    if t1 <= t0:
        return -1.0, 0
    c, s = pose[2], pose[3]
    px, py = ox + dx * t0 - pose[0], oy + dy * t0 - pose[1]
    qx, qy = ox + dx * t1 - pose[0], oy + dy * t1 - pose[1]
    ax, ay = c * px + s * py, -s * px + c * py
    bx, by = c * qx + s * qy, -s * qx + c * qy
    hw, hh = cls.shape[1] * CELL / 2, cls.shape[0] * CELL / 2
    if max(ax, bx) < -hw or min(ax, bx) > hw or max(ay, by) < -hh or min(ay, by) > hh:
        return -1.0, 0
    k = _cls(cls, ax, ay)
    if k > 0:
        return t0, (int(k) if dz < 0 else 1)
    n = int(np.sqrt((bx - ax) ** 2 + (by - ay) ** 2) / 0.015) + 1
    last = 0.0
    for i in range(1, n + 1):
        f = i / n
        if _cls(cls, ax + (bx - ax) * f, ay + (by - ay) * f) > 0:
            lo, hi = last, f
            for _ in range(5):
                m = (lo + hi) / 2
                if _cls(cls, ax + (bx - ax) * m, ay + (by - ay) * m) > 0:
                    hi = m
                else:
                    lo = m
            return t0 + (t1 - t0) * lo, -1
        last = f
    return -1.0, 0


@njit(cache=True, fastmath=True)
def _rr_grad(x, y, a, b, r, ang):
    """Distance and outward direction for a rounded rectangle."""
    c, s = np.cos(ang), np.sin(ang)
    u, v = c * x + s * y, -s * x + c * y
    su, sv = (1.0 if u >= 0 else -1.0), (1.0 if v >= 0 else -1.0)
    qx, qy = abs(u) - (a - r), abs(v) - (b - r)
    if qx > 0 and qy > 0:
        l = np.sqrt(qx * qx + qy * qy) + 1e-12
        d, gu, gv = l - r, su * qx / l, sv * qy / l
    elif qx > qy:
        d, gu, gv = qx - r, su, 0.0
    else:
        d, gu, gv = qy - r, 0.0, sv
    return d, c * gu - s * gv, s * gu + c * gv


@njit(cache=True, fastmath=True)
def _wall(pose, holes, rim, px, py):
    """Normal of the wall at a point and whether it is plated."""
    c, s = pose[2], pose[3]
    x, y = c * (px - pose[0]) + s * (py - pose[1]), -s * (px - pose[0]) + c * (py - pose[1])
    d, gx, gy = _rr_grad(x, y, rim[0], rim[1], rim[2], 0.0)
    best, plated = abs(d), 0.0
    for i in range(holes.shape[0]):
        h = holes[i]
        if abs(x - h[0]) > h[2] + 1 or abs(y - h[1]) > h[2] + 1:
            continue
        d, a, b = _rr_grad(x - h[0], y - h[1], h[2], h[3], h[4], h[5])
        if abs(d) < best:
            best, gx, gy, plated = abs(d), -a, -b, h[6]
    return c * gx - s * gy, s * gx + c * gy, plated


@njit(parallel=True, cache=True, fastmath=True)
def render(H, W, R, t, intr, cls, pose, holes, rim, col, gloss, prims, mat, table, sheet, light, lens_r, focus, psf, spp,
           seed, bound):
    img = np.zeros((H, W, 3), np.float32)
    C0 = -(R.T @ t)
    f, cx, cy = intr[0], intr[1], intr[2]
    hw, hh, T = sheet[0] / 2, sheet[1] / 2, pose[4]
    reach = np.sqrt(rim[0] ** 2 + rim[1] ** 2) + 3.0
    parts = prims.shape[0] > 0
    for v in prange(H):
        np.random.seed(seed * 100003 + v)
        buf = np.empty(64)
        buf[60:64] = bound
        for u in range(W):
            acc0 = acc1 = acc2 = 0.0
            x0, y0 = undistort_pt((u - cx) / f, (v - cy) / f, intr[3], intr[4], intr[5], intr[6], intr[7])
            xa, ya = undistort_pt((u + 1 - cx) / f, (v - cy) / f, intr[3], intr[4], intr[5], intr[6], intr[7])
            xb, yb = undistort_pt((u - cx) / f, (v + 1 - cy) / f, intr[3], intr[4], intr[5], intr[6], intr[7])
            # pixels on an edge get many more samples: a real sensor collects thousands of photons there
            first, same = -2, True
            for q in range(13):
                rr = 0.0 if q == 0 else 1.3 if q < 5 else 2.6
                x = x0 + rr * (np.cos(q * 0.7854) * (xa - x0) + np.sin(q * 0.7854) * (xb - x0))
                y = y0 + rr * (np.cos(q * 0.7854) * (ya - y0) + np.sin(q * 0.7854) * (yb - y0))
                dx = R[0, 0] * x + R[1, 0] * y + R[2, 0]
                dy = R[0, 1] * x + R[1, 1] * y + R[2, 1]
                dz = R[0, 2] * x + R[1, 2] * y + R[2, 2]
                tb, k = _plate(cls, pose, C0[0], C0[1], C0[2], dx, dy, dz)
                k = -3 if tb < 0 else k
                if k == -1 or (q > 0 and k != first):
                    same = False
                    break
                first = k
            ns = spp if same else 8 * spp
            for _ in range(ns):
                pu, pv = np.random.normal() * psf, np.random.normal() * psf
                x = x0 + pu * (xa - x0) + pv * (xb - x0)
                y = y0 + pu * (ya - y0) + pv * (yb - y0)
                ang, rad = 2 * np.pi * np.random.random(), lens_r * np.sqrt(np.random.random())
                lx, ly = rad * np.cos(ang), rad * np.sin(ang)
                qx, qy, qz = x * focus - lx, y * focus - ly, focus
                nrm = np.sqrt(qx * qx + qy * qy + qz * qz)
                qx /= nrm; qy /= nrm; qz /= nrm
                dx = R[0, 0] * qx + R[1, 0] * qy + R[2, 0] * qz
                dy = R[0, 1] * qx + R[1, 1] * qy + R[2, 1] * qz
                dz = R[0, 2] * qx + R[1, 2] * qy + R[2, 2] * qz
                ox = C0[0] + R[0, 0] * lx + R[1, 0] * ly
                oy = C0[1] + R[0, 1] * lx + R[1, 1] * ly
                oz = C0[2] + R[0, 2] * lx + R[1, 2] * ly
                if dz > -1e-6:
                    acc0 += 0.25; acc1 += 0.26; acc2 += 0.28
                    continue
                to = _trace(prims, ox, oy, oz, dx, dy, dz, buf) if parts else -1.0
                tb, k = _plate(cls, pose, ox, oy, oz, dx, dy, dz)
                nx, ny, nz, spec, env = 0.0, 0.0, 1.0, 0.0, 0.0
                if to > 0 and (tb < 0 or to < tb):
                    px, py, pz = ox + dx * to, oy + dy * to, oz + dz * to
                    nx, ny, nz = _normal(prims, px, py, pz)
                    m = 1.0 + mat[3] * 2.0 * (_fbm(px, py, pz, mat[4], 5) - 0.5)
                    a0, a1, a2 = mat[0] * m, mat[1] * m, mat[2] * m
                elif tb >= 0:
                    px, py, pz = ox + dx * tb, oy + dy * tb, oz + dz * tb
                    if k > 0:
                        m = 1.0 + 0.10 * (_noise(px * 3.1, py * 3.1, 0.0) - 0.5)
                        a0, a1, a2 = col[k, 0] * m, col[k, 1] * m, col[k, 2] * m
                        spec = 0.10 if k != 3 else 0.35
                        env = gloss if k == 3 else 0.03
                    else:
                        nx, ny, pl = _wall(pose, holes, rim, px, py)
                        nz = 0.0
                        if pl > 0:
                            a0, a1, a2 = col[3, 0] * 0.8, col[3, 1] * 0.8, col[3, 2] * 0.8
                        else:
                            a0, a1, a2 = 0.42, 0.38, 0.20
                else:
                    tp = -oz / dz
                    px, py, pz = ox + dx * tp, oy + dy * tp, 0.0
                    if abs(px) <= hw and abs(py) <= hh:
                        g = 0.84 + 0.02 * (_noise(px * 1.3, py * 1.3, 0.0) - 0.5)
                        a0, a1, a2 = g, g, g * 0.99
                    else:
                        tp = (-0.1 - oz) / dz
                        px, py, pz = ox + dx * tp, oy + dy * tp, -0.1
                        m = max(1.0 + table[3] * 2.0 * (_fbm(px * 0.25, py, 0.0, table[4], 5) - 0.5), 0.05)
                        a0, a1, a2 = table[0] * m, table[1] * m, table[2] * m
                near = pz < T - 1e-6 and (px - pose[0]) ** 2 + (py - pose[1]) ** 2 < reach * reach
                lit = 0.0
                cells = 0
                for c in range(20):
                    if c < 4:
                        a, b = float(c & 1), float(c >> 1)
                    else:
                        if c == 4 and (lit == 0.0 or lit == 4.0):
                            break
                        a = (((c - 4) % 4) + np.random.random()) / 4
                        b = (((c - 4) // 4) + np.random.random()) / 4
                    if c == 4:
                        lit, cells = 0.0, 0
                    Lx = light[0] + (a - 0.5) * light[3] - px
                    Ly = light[1] + (b - 0.5) * light[3] - py
                    Lz = light[2] - pz
                    ln = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
                    Lx /= ln; Ly /= ln; Lz /= ln
                    cells += 1
                    if nx * Lx + ny * Ly + nz * Lz <= 0:
                        continue
                    if near and _plate(cls, pose, px + nx * 0.02, py + ny * 0.02, pz + 1e-4, Lx, Ly, Lz)[0] >= 0:
                        continue
                    if parts and _trace(prims, px + nx * 0.02, py + ny * 0.02, pz + nz * 0.02, Lx, Ly, Lz, buf) > 0:
                        continue
                    lit += 1
                vis = lit / cells
                Lx, Ly, Lz = light[0] - px, light[1] - py, light[2] - pz
                ln = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
                Lx /= ln; Ly /= ln; Lz /= ln
                nl = nx * Lx + ny * Ly + nz * Lz
                amb = 0.42 + 0.18 * nz
                if near:                                    # little sky reaches the bottom of a hole
                    inside = _cls(cls, pose[2] * (px - pose[0]) + pose[3] * (py - pose[1]),
                                  -pose[3] * (px - pose[0]) + pose[2] * (py - pose[1])) == 0
                    c_, s_ = pose[2], pose[3]
                    xl, yl = c_ * (px - pose[0]) + s_ * (py - pose[1]), -s_ * (px - pose[0]) + c_ * (py - pose[1])
                    if inside and abs(xl) < rim[0] and abs(yl) < rim[1]:
                        amb *= 0.45 + 0.4 * pz / T
                sh = amb + 0.62 * max(nl, 0.0) * vis
                sp = 0.0
                if spec > 0 and vis > 0:
                    hx, hy, hz = Lx - dx, Ly - dy, Lz - dz
                    hn = np.sqrt(hx * hx + hy * hy + hz * hz)
                    sp = spec * vis * max((nx * hx + ny * hy + nz * hz) / hn, 0.0) ** 60
                if env > 0:                                 # metal mirrors a blurry room, different from every side
                    rx, ry, rz = dx, dy, -dz
                    e = 0.25 + 1.1 * _noise(rx * 2.3 + 5, ry * 2.3 + 9, rz * 2.3 + 1)
                    sh = sh * (1 - 0.6 * env) + env * e
                acc0 += a0 * sh + sp; acc1 += a1 * sh + sp; acc2 += a2 * sh + sp
            img[v, u, 0] = acc0 / ns; img[v, u, 1] = acc1 / ns; img[v, u, 2] = acc2 / ns
    return img


# ---------------------------------------------------------------- boards
def _smd(b, x, y, l, w, gap, ang=0.0, r=0.0):
    """Two pads of a chip part, `gap` between their centres."""
    a = np.deg2rad(ang)
    for s in (-1, 1):
        b.pad(x + s * gap / 2 * np.cos(a), y + s * gap / 2 * np.sin(a), l, w, r, ang)


def _soic(b, x, y, n=8, pitch=1.27, span=5.4, l=1.6, w=0.6, r=0.0):
    for i in range(n // 2):
        for s in (-1, 1):
            b.pad(x + (i - (n / 2 - 1) / 2) * pitch, y + s * span / 2, w, l, r)


def _qfp(b, x, y, side=8, pitch=0.5, span=8.4, l=1.4, w=0.3):
    for i in range(side):
        o = (i - (side - 1) / 2) * pitch
        for s in (-1, 1):
            b.pad(x + o, y + s * span / 2, w, l)
            b.pad(x + s * span / 2, y + o, l, w)


def make_boards():
    """name -> (Board, prims of the parts on it)"""
    from .synth import BOX, CYL, prim
    out = {}

    b = Board(70, 50, 1.6, corner=3.0, yaw=17, at=(4, -3))
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.hole(31.5 * sx, 21.5 * sy, 3.2, plated=False)
    for i in range(10):
        b.traces.append((-11.43 + 2.54 * i, 21, -11.43 + 2.54 * i, 12 - i % 3, 0.3))
    for i in range(10):                                         # pin header
        b.round_pad(-11.43 + 2.54 * i, 21, 1.8, 1.0)
    for i in range(5):                                          # screw terminal, wide holes
        b.round_pad(-28, -10 + 5.08 * i, 2.6, 1.3)
    for i in range(4):
        b.pad(27, -8 + 4 * i, 2.4, 1.5, 0.75)                   # oval pads with round holes
        b.hole(27, -8 + 4 * i, 0.8)
    b.pad(20, 14, 3.0, 1.9, 0.95); b.hole(20, 14, 1.0, 2.0)     # plated slot
    _qfp(b, 2, 0)
    b.pad(2, 0, 4.0, 4.0, 0.3)
    _soic(b, -16, -14)
    for i in range(4):
        _smd(b, 12 + 3.6 * i, -16, 1.0, 1.45, 1.9, 90)          # 0805
        _smd(b, -18, 2 + 2.6 * i, 0.8, 0.95, 1.6)               # 0603
        _smd(b, 14, -4 + 2.0 * i, 0.5, 0.6, 0.98)               # 0402
    for x, y in ((-24, 16), (24, -21), (-4, -21)):
        b.round_pad(x, y, 1.0)                                  # fiducials
    for i in range(12):                                         # vias
        a = 2 * np.pi * i / 12
        b.round_pad(2 + 7.6 * np.cos(a), 0.0 + 7.6 * np.sin(a), 0.7, 0.35)
    for i in range(6):
        b.round_pad(-8 + 2.2 * i, -11.5, 0.6, 0.3)
    b.silk += [(-16, -14, 4.2, 0.08, 0.0, 0.0), (20, 6, 3.0, 0.08, 0.0, 0.0), (20, 9, 3.0, 0.08, 0.0, 0.0)]
    b.text += [(-27, -21, "REV 1.2", 1.6), (8, 17, "J1", 1.4), (-22, -8.5, "U2", 1.2), (13, 8, "C4 C5", 1.2)]
    out["pcb"] = (b, [])

    b = Board(34, 22, 1.0, corner=0.0, yaw=-31, at=(-6, 5), mask=(0.022, 0.022, 0.026), metal=(0.72, 0.73, 0.74), gloss=0.6)
    for i in range(8):                                          # small black module, tin finish
        for s in (-1, 1):
            b.round_pad(-8.89 + 2.54 * i, 8.89 * s, 1.6, 0.95)
    _soic(b, -7, 0, 8, 1.27, 5.2, 1.5, 0.6)
    for i in range(3):
        _smd(b, 4 + 3 * i, 2.5, 0.8, 0.95, 1.6, 90)
        _smd(b, 4 + 3 * i, -2.5, 0.5, 0.6, 1.0, 90)
    b.hole(14.6, 0, 2.2, plated=False)
    for i in range(4):
        b.round_pad(-13.5, -4 + 2.4 * i, 0.7, 0.3)
    b.text += [(1, -6.3, "A4M-01", 1.3)]
    out["pcb_black"] = (b, [])

    b = Board(96, 62, 1.6, corner=2.0, yaw=8, at=(0, 0), mask=(0.015, 0.05, 0.22))
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.round_pad(44 * sx, 27 * sy, 5.6, 3.0)
    parts, a, T = [], b.yaw, b.t

    def part(x, y, l, w, h, round_=False):
        X, Y = np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y
        parts.append(prim(CYL, (X, Y, T + h / 2), (l / 2, 0, h / 2)) if round_ else
                     prim(BOX, (X, Y, T + h / 2), (l / 2, w / 2, h / 2), yaw=8))
    part(-30, 12, 16, 11, 9); part(8, 2, 10, 10, 1.6); part(-12, -16, 8, 8, 10.5, True)
    part(26, 20, 5.0, 4.0, 1.75); part(40, -4, 7.5, 9, 3.2)
    for i in range(12):
        b.round_pad(-14 + 2.54 * i, -26, 1.7, 1.0)
    for i in range(6):
        b.round_pad(18 + 3.96 * i - 6, -14, 2.4, 1.4)
        _smd(b, -8 + 5 * i, 22 if i < 5 else 14, 1.0, 1.45, 1.9, 90)
        b.round_pad(-24 + 3 * i, -2.5, 0.8, 0.4)
    _soic(b, 24, 6)
    b.text += [(-20, 25, "POWER IN", 1.8), (18, 13, "U3", 1.4)]
    out["pcb_parts"] = (b, parts)

    b = Board(60, 40, 1.6, corner=0.0, yaw=-9, at=(2, 4), mask=(0.16, 0.02, 0.02), gloss=0.55)
    b.notches = [(-30, 6, 3.0, 2.0, 2.0, 0.0, 0.0), (12, -20, 2.5, 4.0, 0.0, 0.0, 0.0)]     # round notch, square notch
    b.holes.append((8, 6, 7.0, 3.5, 0.0, 0.0, 0.0))                                         # square cut-out
    b.hole(-24, 14, 3.2, plated=False)
    b.hole(24, -14, 2.7, plated=False)
    for i in range(8):
        b.round_pad(-12 + 2.54 * i, 16, 1.7, 1.0)
        b.pad(-20 + 1.27 * i, -8, 0.6, 1.8)
    _smd(b, 24, 10, 1.0, 1.45, 1.9)
    b.text += [(-22, -16, "X7", 1.8)]
    out["pcb_notch"] = (b, [])

    # sizes, colours and angles none of the settings were chosen with
    b = Board(82, 47, 1.2, corner=5.0, yaw=41, at=(-5, 6), mask=(0.10, 0.03, 0.17), metal=(0.83, 0.70, 0.42), gloss=0.4)
    for x, y, d in ((-36, 18.5, 4.3), (36, 18.5, 4.3), (-36, -18.5, 2.2), (36, -18.5, 2.2)):
        b.hole(x, y, d, plated=False)
    for i in range(7):
        b.round_pad(-20 + 2.0 * i, 19, 1.5, 0.8)                                            # 2 mm header
        b.round_pad(9 + 3.5 * i, -19.5, 2.2, 1.2)
    for i in range(3):
        b.pad(-35, -8 + 5 * i, 3.4, 2.2, 0.0)                                               # square pads, drilled
        b.hole(-35, -8 + 5 * i, 1.5)
    for i in range(10):                                                                     # fine pitch, two sides
        for q in (-1, 1):
            b.pad(-10 + 0.65 * (i - 4.5), 3 + 2.9 * q, 0.4, 1.5)
    for k, ang in enumerate((30, 45, 75)):
        _smd(b, 8 + 6 * k, 8, 1.1, 1.3, 2.1, ang)
        _smd(b, 8 + 6 * k, 1, 0.7, 0.8, 1.4, ang, 0.15)
    for x, y in ((-0.95, -1.1), (0.95, -1.1), (0, 1.1)):
        b.pad(28 + x, 5 + y, 0.8, 0.9)                                                      # small transistor
    b.pad(31, -5, 6.2, 5.4, 0.5)                                                            # big tab
    b.pad(-22, -14, 4.0, 1.7, 0.85); b.hole(-22, -14, 0.9, 3.0)                             # long plated slot
    b.hole(-8, -15, 1.6, 6.0, plated=False)                                                 # bare slot
    for i in range(5):
        b.round_pad(-28 + 2.6 * i, 10.5, 1.0, 0.5)
        b.round_pad(-24 + 3.1 * i, -7.5, 0.8, 0.4)
    b.silk += [(28, 5, 2.4, 0.07, 0.0, 0.0), (-10, 3, 0.4, 0.4, 0.4, 0.0)]
    b.text += [(-30, 14.5, "PSU-7 V3", 1.5), (4, 13, "R1 R2 R3", 1.2), (16, -14, "OUT", 1.6)]
    out["pcb_fresh"] = (b, [])

    b = Board(58, 73, 1.6, corner=1.0, yaw=-63, at=(7, -2), mask=(0.03, 0.12, 0.14), metal=(0.70, 0.71, 0.72), gloss=0.5)
    b.notches = [(29, 10, 4.0, 3.0, 0.0, 0.0, 0.0)]
    for x, y, d in ((-25, 32, 2.8), (25, 32, 2.8), (-25, -32, 3.7), (25, -32, 3.7)):
        b.hole(x, y, d, plated=False)
    b.hole(0, 31, 1.8, plated=False)
    b.hole(-24, 0, 1.4, 5.0, 90, plated=False)                                              # bare slot, upright
    for i in range(6):
        b.round_pad(-12 + 2.54 * i, -31, 1.6, 0.9)
        b.round_pad(-12 + 2.54 * i, -28.46, 1.6, 0.9)
    for i in range(4):
        b.pad(-11 + 5 * i, 24, 2.6, 2.6, 0.6)                                               # rounded squares, drilled
        b.hole(-11 + 5 * i, 24, 1.4)
        _smd(b, -14 + 5 * i, 17, 1.2, 1.8, 2.6, 0, 0.25)
        _smd(b, -14 + 5 * i, -20, 0.6, 0.7, 1.1, 90)
    _soic(b, -8, 4, 14, 1.27, 5.6, 1.5, 0.55)
    for i in range(6):
        b.pad(14 + 0.8 * (i - 2.5), -6, 0.45, 1.2)
        b.pad(14 + 0.8 * (i - 2.5), -12, 0.45, 1.2)
    b.pad(14, -9, 3.0, 2.0)
    for i in range(7):
        b.round_pad(-18 + 5.5 * i, -14.5, 0.9, 0.45)
    b.round_pad(20, 20, 5.0, 2.5)
    b.text += [(-14, 12, "LED DRIVER", 1.6), (8, -2, "Q4", 1.3), (-20, -25, "2026", 1.4)]
    out["pcb_fresh2"] = (b, [])

    # what many real boards have: a square first pin among round or oval ones, plated mounting holes with a wide ring
    b = Board(64, 38, 1.6, corner=1.5, yaw=23, at=(1, -4), mask=(0.04, 0.09, 0.03), metal=(0.80, 0.63, 0.33), gloss=0.5)
    for sx in (-1, 1):
        b.round_pad(28.5 * sx, 15.5 * sx, 5.4, 2.9)
        b.hole(28.5 * sx, -15.5 * sx, 3.0, plated=False)
    for i in range(7):                                                                      # chip in a socket, oval pads
        for q in (-1, 1):
            first = i == 0 and q < 0
            b.pad(-18 + 2.54 * i, -2 + 3.81 * q, 1.5, 2.3, 0.0 if first else 0.75)
            b.hole(-18 + 2.54 * i, -2 + 3.81 * q, 0.8)
    for i in range(5):                                                                      # header with a square first pin
        b.pad(-8 + 2.54 * i, 15, 1.7, 1.7, 0.85 if i else 0.0)
        b.hole(-8 + 2.54 * i, 15, 1.0)
    for i in range(4):
        b.pad(9 + 2.0 * (i - 1.5), -13, 1.0, 1.0, 0.5 if i else 0.0)                        # small ones, square first
        b.hole(9 + 2.0 * (i - 1.5), -13, 0.5)
    for i in range(3):
        b.pad(17 + 2.3 * (i - 1), 0, 1.2, 1.8)                                              # power transistor
    b.pad(17, 6.3, 6.5, 3.2)
    for i in range(4):
        _smd(b, 2 + 3.2 * i, -6.5, 0.9, 1.25, 1.75, 90)
    b.traces += [(-18, 10, -4, 10, 0.4), (4, 3, 12, 3, 0.4)]
    b.text += [(-20, 11.5, "IC1", 1.4), (22, -4, "T2", 1.4), (-24, -16, "V1", 1.4)]
    out["pcb_fresh3"] = (b, [])

    # not a board: a printed card with dots and squares but no holes at all
    b = Board(85.6, 54, 0.8, corner=3.2, yaw=12, at=(3, 2), mask=(0.10, 0.12, 0.40), metal=(0.8, 0.62, 0.1), gloss=0.0)
    for i in range(6):
        b.pad(-30 + 8 * i, 15, 5, 5, 0.0)
        b.round_pad(-30 + 8 * i, -4, 4.0)
    b.silk += [(-30 + 8 * i, 5, 2.0, 2.0, 2.0, 0.0) for i in range(6)]
    b.dots = [(-28 + 9 * i, -16, 1.5, 1.5, 1.5, 0.0) for i in range(5)]
    b.text += [(-30, -24, "MEMBER 0042", 3.0)]
    out["card"] = (b, [])
    return out
