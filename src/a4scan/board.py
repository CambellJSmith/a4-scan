"""Thin circuit boards lying on the sheet.

A bare board is barely thicker than the usual surface matching can tell from the sheet, and its
holes are only a few pixels wide. But it is flat, so everything on it can be drawn and compared
with the photos directly (see shapes.py). This module notices such a board, finds its pads, holes
and outline, and builds the solid from them.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi

from . import mesh
from . import shapes as sh
from . import solid
from .geometry import SRGB_LUT, camera_center, project_points

THICK = (0.3, 3.6)          # heights of the top face that a board lying flat can have, mm


def _nan(f, *a):
    """Median or mean without a warning on the console where all values are missing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a)


# ---------------------------------------------------------------- is there a flat, thin thing?
def top_plane(X, sheet):
    """The level most tracked points on the sheet share, as z = a x + b y + c, or None."""
    w, h = sheet
    P = X[(np.abs(X[:, 0]) < w / 2 - 4) & (np.abs(X[:, 1]) < h / 2 - 4) & (X[:, 2] > 0.2) & (X[:, 2] < 80)]
    if len(P) < 40:
        return None
    # not the level with the most points but the one that covers the most ground: parts have flat tops too
    cell = lambda p: len(np.unique(np.floor(p[:, :2] / 6).astype(int), axis=0))
    levels = np.arange(P[:, 2].min(), P[:, 2].max(), 0.1)
    n = [cell(P[np.abs(P[:, 2] - l - 0.15) < 0.15]) for l in levels]
    c = np.array([0.0, 0.0, levels[int(np.argmax(n))] + 0.15])
    for k in range(12):
        A = np.column_stack([P[:, :2], np.ones(len(P))])
        r = P[:, 2] - A @ c
        ok = np.abs(r) < (0.4 if k < 4 else 0.25)
        if ok.sum() < 30:
            return None
        A, b = A[ok], P[ok, 2]
        s = max(1.4826 * np.median(np.abs(r[ok])), 0.02)
        q = 1 / np.sqrt(1 + (r[ok] / (2 * s)) ** 2)
        # a few points close together must not tilt the plane
        pull = np.diag([40.0, 40.0, 0.0]) * np.sqrt(len(b))
        c = np.linalg.lstsq(np.vstack([A * q[:, None], pull]), np.r_[b * q, 0, 0, 0], rcond=None)[0]
    r = P[:, 2] - np.column_stack([P[:, :2], np.ones(len(P))]) @ c
    ok = np.abs(r) < 0.3
    if ok.sum() < 40 or (r < -0.6).sum() > 0.4 * len(P) or cell(P[ok]) < 0.4 * cell(P):
        return None
    return c, P[ok], P[r > 0.5]


@njit(cache=True, parallel=True)
def _maps(R, t, it, xs, ys):
    H, W = len(ys), len(xs)
    mx, my = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
    for j in prange(H):
        for i in range(W):
            u, v = sh._to_pixel(R, t, it, xs[i], ys[j])
            mx[j, i], my[j, i] = u, v
    return mx, my


@dataclass
class Picture:
    """The top face seen straight from above, averaged over all photos, in linear light."""
    xs: np.ndarray
    ys: np.ndarray
    rgb: np.ndarray
    spread: np.ndarray          # how much the brightness changes from photo to photo, relative

    def at(self, x, y):
        s = self.xs[1] - self.xs[0]
        return (np.asarray(x) - self.xs[0]) / s, (np.asarray(y) - self.ys[0]) / s


def frame_of(c, yaw=0.0, at=(0.0, 0.0)):
    n = np.array([-c[0], -c[1], 1.0])
    n /= np.linalg.norm(n)
    e = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    e -= n * (e @ n)
    e /= np.linalg.norm(e)
    return np.column_stack([e, np.cross(n, e), n]), np.array([*at, c[0] * at[0] + c[1] * at[1] + c[2]])


def read_brightness(p):
    return read_colour(p, cv2.IMREAD_GRAYSCALE)


def read_colour(p, kind=cv2.IMREAD_COLOR):
    im = cv2.imread(str(p.path), kind | cv2.IMREAD_IGNORE_ORIENTATION)
    if im.shape[:2] != p.green.shape:
        im = cv2.resize(im, p.green.shape[::-1], interpolation=cv2.INTER_AREA)
    return im


def picture(sol, B, o, half, step, shift=None, hidden=None):
    """The top face seen straight from above, averaged over the photos. `hidden` tells for places (x, y)
    which photos have something in the way; those are left out there."""
    xs, ys = np.arange(-half[0], half[0] + step, step), np.arange(-half[1], half[1] + step, step)
    acc, sw = np.zeros((len(ys), len(xs), 3), np.float32), np.zeros((len(ys), len(xs)), np.float32)
    s1, s2 = sw.copy(), sw.copy()
    if hidden is not None:
        cx, cy = np.arange(xs[0], xs[-1] + 0.4, 0.4), np.arange(ys[0], ys[-1] + 0.4, 0.4)
        G = np.stack(np.meshgrid(cx, cy), -1).reshape(-1, 2)
        free = 1.0 - hidden(G, np.full(len(G), 0.5)).reshape(len(cy), len(cx), -1).astype(np.float32)
        free = np.maximum(free, 1e-3)           # better a wrong colour than none
        far = np.float32((xs - xs[0]) / 0.4), np.float32((ys - ys[0]) / 0.4)
        far = np.meshgrid(*far)
    for i, p in enumerate(sol.photos):
        R, t = sol.pose(i)
        R, t = R @ B, R @ o + t
        mx, my = _maps(np.ascontiguousarray(R), t, sol.intr(i), xs, ys)
        if shift is not None:
            mx, my = mx + np.float32(shift[i, 0]), my + np.float32(shift[i, 1])
        h, w = p.green.shape
        ok = (mx > 2) & (my > 2) & (mx < w - 3) & (my < h - 3)
        if ok.mean() < 0.2:
            continue
        x0, y0 = int(max(mx[ok].min() - 4, 0)), int(max(my[ok].min() - 4, 0))
        im = read_colour(p)[y0:int(my[ok].max()) + 5, x0:int(mx[ok].max()) + 5]
        q = cv2.remap(SRGB_LUT[im], mx - x0, my - y0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[:, :, ::-1]
        c = camera_center(R, t)
        g = ok * np.float32((c[2] / np.linalg.norm(c)) ** 2)
        if hidden is not None:
            g = g * cv2.remap(np.ascontiguousarray(free[..., i]), *far, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        acc += q * g[..., None]
        sw += g
        s1 += q[..., 1] * g
        s2 += q[..., 1] ** 2 * g
    m = np.maximum(sw, 1e-6)
    rgb = acc / m[..., None]
    var = np.maximum(s2 / m - (s1 / m) ** 2, 0)
    return Picture(xs, ys, rgb, np.sqrt(var) / np.maximum(rgb[..., 1], 0.02))


# ---------------------------------------------------------------- first look at the picture
def region_of(pic, pts):
    """The object: whatever is not bare paper around the tracked points. Boolean image or None."""
    lum = pic.rgb[..., 1]
    step = pic.xs[1] - pic.xs[0]
    # paper brightness changes slowly across the sheet
    small = cv2.resize(lum, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(int(45 / (4 * step)) | 1, 3)
    paper = cv2.dilate(cv2.GaussianBlur(small, (0, 0), 1.0), np.ones((k, k), np.uint8))
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), k / 2), lum.shape[::-1], interpolation=cv2.INTER_LINEAR)
    q = pic.rgb / np.maximum(paper, 1e-3)[..., None]
    hue = q.max(2) - q.min(2)
    off = ((q[..., 1] < 0.62) | (hue > 0.22)).astype(np.uint8)
    r = lambda mm: np.ones((2 * max(int(round(mm / step)), 1) + 1,) * 2, np.uint8)
    off = cv2.morphologyEx(cv2.morphologyEx(off, cv2.MORPH_CLOSE, r(0.5)), cv2.MORPH_OPEN, r(0.8))
    lab, n = ndi.label(off)
    if not n:
        return None
    u, v = np.round(pic.at(pts[:, 0], pts[:, 1])).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < off.shape[1]) & (v < off.shape[0])
    c = np.bincount(lab[v[ok], u[ok]], minlength=n + 1)
    c[0] = 0
    if c.max() < 0.6 * len(pts):
        return None
    return ndi.binary_fill_holes(lab == c.argmax())


@dataclass
class Spots:
    """Candidates for pads and holes in board coordinates, as in shapes.py."""
    S: list = field(default_factory=list)
    kind: list = field(default_factory=list)
    colour: list = field(default_factory=list)
    spread: list = field(default_factory=list)
    row: list = field(default_factory=list)         # number of the row a pad was seen in, -1 for none


def _first_shape(m, step):
    """Rough shape of a blob: circle, slot or rectangle from its area and extent."""
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(c, key=len)
    (x, y), (a, b), ang = cv2.minAreaRect(c)
    a, b = a + 1, b + 1
    if a < b:
        a, b, ang = b, a, ang + 90
    fill = m.sum() / (a * b)
    a, b, th = a * step / 2, b * step / 2, np.deg2rad(ang)
    if fill < 0.88 and a < 1.18 * b:
        r = np.sqrt(m.sum() / np.pi) * step
        return x, y, np.array([0, 0, r, r, r, 0.0]), fill
    return x, y, np.array([0, 0, a, b, b if fill < 0.93 and a > 1.18 * b else 0.0, th]), fill


def _row(pic, d, S, level, gsd):
    """A row of narrow pads that blur into one long bar still shows as a regular ripple along it."""
    from scipy.signal import find_peaks
    step = pic.xs[1] - pic.xs[0]
    c, s = np.cos(S[5]), np.sin(S[5])
    t = np.arange(-S[2] - 0.4, S[2] + 0.4, step)
    v = np.linspace(-0.6 * S[3], 0.6 * S[3], 9)
    x, y = S[0] + c * t[None] - s * v[:, None], S[1] + s * t[None] + c * v[:, None]
    u, w = pic.at(x, y)
    p = cv2.remap(d.astype(np.float32), u.astype(np.float32), w.astype(np.float32), cv2.INTER_LINEAR).mean(0) / level
    k, _ = find_peaks(p, prominence=0.05, height=0.4)
    if len(k) < 3:
        return None
    pitch = np.median(np.diff(k)) * step
    if pitch < 1.3 * gsd or np.abs(np.diff(k) * step - pitch).max() > max(0.25 * pitch, 1.5 * step):
        return None
    n = len(k)
    mid = t[0] + k.mean() * step
    q = mid + (np.arange(n) - (n - 1) / 2) * pitch
    return [np.array([S[0] + c * a, S[1] + s * a, max(S[3] - 0.6 * gsd, 0.3 * pitch), 0.28 * pitch, 0.0, S[5] + np.pi / 2]) for a in q]


@njit(cache=True)
def _filled(v):
    """Raise every pit to the level at which it would overflow to the border."""
    H, W = v.shape
    top = v.max()
    out = np.full((H, W), top, np.float32)
    out[0], out[-1], out[:, 0], out[:, -1] = v[0], v[-1], v[:, 0], v[:, -1]
    for _ in range(60):
        moved = False
        for step in (1, -1):
            for j in range(1, H - 1) if step > 0 else range(H - 2, 0, -1):
                for i in range(1, W - 1) if step > 0 else range(W - 2, 0, -1):
                    if out[j, i] > v[j, i]:
                        m = max(v[j, i], min(out[j - 1, i], out[j + 1, i], out[j, i - 1], out[j, i + 1]))
                        if m < out[j, i]:
                            out[j, i] = m
                            moved = True
        if not moved:
            break
    return out


def spots(pic, inside, gsd):
    """Everything on the board that stands out from its base colour as a compact blob."""
    step = pic.xs[1] - pic.xs[0]
    g = pic.rgb @ np.float32([0.299, 0.587, 0.114])
    m = cv2.erode(inside.astype(np.uint8), np.ones((2 * int(round(0.5 / step)) + 1,) * 2, np.uint8)) > 0
    base = np.median(g[m])
    for _ in range(3):
        s = 1.4826 * np.median(np.abs(g[m] - base)) + 0.002
        near = m & (np.abs(g - base) < 4 * s)
        base = np.median(g[near])
    w = near.astype(np.float32)
    k = 4 / step
    under = cv2.GaussianBlur(g * w, (0, 0), k) / np.maximum(cv2.GaussianBlur(w, (0, 0), k), 1e-3)
    under = np.where(cv2.GaussianBlur(w, (0, 0), k) > 0.02, under, base)
    d = np.where(m, g - under, 0)
    out = Spots()
    bright = d[m & (d > 8 * s)]
    if len(bright) < 20:
        return out, base, s, d
    typical = np.percentile(bright, 85)
    # a hole is a dark spot inside something bright; fill those before looking for outlines
    top = cv2.morphologyEx(d.astype(np.float32), cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(0.9 / step)) + 1,) * 2))
    lab, n = ndi.label(d > max(0.16 * typical, 6 * s))
    for k, sl in enumerate(ndi.find_objects(lab)):
        sl = tuple(slice(max(q.start - 2, 0), q.stop + 2) for q in sl)
        b = lab[sl] == k + 1
        if b.sum() * step ** 2 < 0.02:
            continue
        v = np.where(b, d[sl], 0)
        lv = np.percentile(v[b], 88)
        x, y, S, _ = _first_shape(b, step)
        S[0], S[1] = pic.xs[sl[1].start] + x * step, pic.ys[sl[0].start] + y * step
        row = _row(pic, d, S, lv, gsd) if 0.8 < S[2] < 40 and S[2] > 1.3 * S[3] and S[3] < 3 else None
        if row is not None:
            for q in row:
                out.row += [-1] * (len(out.S) - len(out.row)) + [k]
                out.S.append(q); out.kind.append(sh.PAD); out.colour.append(np.median(pic.rgb[sl][v > 0.5 * lv], 0))
                out.spread.append(float(np.median(pic.spread[sl][v > 0.5 * lv])))
            continue
        lab2, n2 = ndi.label(v > 0.5 * lv)
        for j in range(1, n2 + 1):
            c = lab2 == j
            area = c.sum() * step ** 2
            if area < 0.03:
                continue
            f = ndi.binary_fill_holes(c)
            x, y, S, fill = _first_shape(f, step)
            if S[2] > 25 or S[3] < 0.3 * gsd or S[2] > 9 and fill < 0.72:
                continue
            S[0], S[1] = pic.xs[sl[1].start] + x * step, pic.ys[sl[0].start] + y * step
            out.S.append(S); out.kind.append(sh.PAD)
            ring = c & ~ndi.binary_erosion(f, iterations=2) if f.sum() > c.sum() else c
            out.colour.append(np.median(pic.rgb[sl][ring if ring.any() else c], 0))
            out.spread.append(float(np.median(pic.spread[sl][c])))
            # a real dip is darker than everything around it, not just part of the soft rim
            blur = cv2.GaussianBlur(d[sl], (0, 0), 0.35 * gsd / step)
            dip = np.where(f, _filled(np.where(f, blur, 0).astype(np.float32)) - blur, 0)
            if dip.max() < 0.12 * np.percentile(blur[f], 90):
                continue
            q, p = np.unravel_index(dip.argmax(), dip.shape)
            lab3, _ = ndi.label(dip > 0.5 * dip[q, p])
            e = lab3 == lab3[q, p]
            hx, hy, H, _ = _first_shape(e, step)
            if H[2] < 1.35 * H[3]:
                H[2] = H[3] = H[4] = np.sqrt(e.sum() / np.pi) * step
            H[0], H[1] = pic.xs[sl[1].start] + hx * step, pic.ys[sl[0].start] + hy * step
            out.S.append(H); out.kind.append(sh.HOLE); out.colour.append(np.zeros(3)); out.spread.append(0.0)
    lab, n = ndi.label((d < -max(0.3 * base, 6 * s)) & m)
    for k, sl in enumerate(ndi.find_objects(lab)):
        b = lab[sl] == k + 1
        if 0.12 < b.sum() * step ** 2 < 150:
            x, y, S, fill = _first_shape(ndi.binary_fill_holes(b), step)
            if S[2] < (12.0 if S[3] > max(0.5, 2 * gsd) else 3.5) * S[3] and fill > 0.65:
                S[0], S[1] = pic.xs[sl[1].start] + x * step, pic.ys[sl[0].start] + y * step
                out.S.append(S); out.kind.append(sh.HOLE); out.colour.append(np.zeros(3)); out.spread.append(0.0)
    out.row += [-1] * (len(out.S) - len(out.row))
    return out, base, s, d


# ---------------------------------------------------------------- outlines
@dataclass
class Rim:
    S: np.ndarray           # the shape, or None for a free outline
    form: int
    share: float            # share of the outline that was measured and agrees
    rms: float
    sd: float
    X: np.ndarray           # measured points, or the free outline
    d: np.ndarray


def area_of(P):
    q = np.roll(P, -1, 0)
    return 0.5 * float((P[:, 0] * q[:, 1] - P[:, 1] * q[:, 0]).sum())


def distance(X, S):
    """Signed distance of points to the outline of a shape, negative inside."""
    c, s = np.cos(S[5]), np.sin(S[5])
    x, y = X[:, 0] - S[0], X[:, 1] - S[1]
    qx, qy = np.abs(c * x + s * y) - (S[2] - S[4]), np.abs(-s * x + c * y) - (S[3] - S[4])
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - S[4]


def around(S, spacing, clear=0.0):
    """Places along the outline of a shape: x, y, direction outwards, curvature. Keeps `clear` from
    sharp corners."""
    x, y, a, b, r, ang = S
    out = []
    for k in range(4):
        d = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]][k], float)
        t = np.array([-d[1], d[0]])
        far, side = (a, b) if k % 2 == 0 else (b, a)
        l = side - r - (clear if r < clear else 0.0)
        if l > 0.3 * spacing:
            n = max(int(round(2 * l / spacing)), 1)
            for u in (np.arange(n) + 0.5) / n * 2 * l - l:
                out.append([*(d * far + t * u), *d, 0.0])
        if r > 1e-6 and r >= clear * 0.3:
            c = d * (far - r) + t * (side - r)
            n = max(int(round(np.pi / 2 * r / spacing)), 3)
            for w in (np.arange(n) + 0.5) / n * np.pi / 2:
                e = d * np.cos(w) + t * np.sin(w)
                out.append([*(c + r * e), *e, 1 / r])
    E = np.array(out)
    c, s = np.cos(ang), np.sin(ang)
    M = np.array([[c, s], [-s, c]])
    E[:, :2] = E[:, :2] @ M + [x, y]
    E[:, 2:4] = E[:, 2:4] @ M
    return E


def _even(P, spacing):
    """A closed line with evenly spaced points."""
    Q = np.vstack([P, P[:1]])
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    n = max(int(round(l[-1] / spacing)), 8)
    t = np.arange(n) / n * l[-1]
    return np.column_stack([np.interp(t, l, Q[:, 0]), np.interp(t, l, Q[:, 1])])


def _straight(P, tol):
    """Replace stretches that are straight by exact straight sides, meeting in sharp corners."""
    n = len(P)
    v = cv2.approxPolyDP(P.astype(np.float32)[:, None], 3 * tol, True)[:, 0]
    i = np.sort([np.linalg.norm(P - q, axis=1).argmin() for q in v])
    if len(i) < 3:
        return P
    sides = []
    for a, b in zip(i, np.r_[i[1:], i[0] + n]):
        k = np.arange(a, b + 1) % n
        q = P[k[1:-1]] if len(k) > 6 else P[k]
        fit = None
        if len(k) >= 5:
            c = np.median(q, 0) if len(q) < 4 else q.mean(0)
            w = np.ones(len(q))
            for _ in range(5):
                c = (q * w[:, None]).sum(0) / w.sum()
                d = np.linalg.svd((q - c) * np.sqrt(w)[:, None], full_matrices=False)[2][0]
                e = (q - c) @ [-d[1], d[0]]
                w = 1 / (1 + (e / tol) ** 2)
            if np.median(np.abs(e)) < tol:
                fit = (c, d if d @ (P[k[-1]] - P[k[0]]) > 0 else -d)
        sides.append((k, fit))
    # a corner that falls between two points shows as a tiny side of its own
    m = len(sides)
    tiny = [f is None and np.linalg.norm(P[k[-1]] - P[k[0]]) < 1.0 and sides[j - 1][1] is not None and sides[(j + 1) % m][1] is not None
            for j, (k, f) in enumerate(sides)]
    sides = [q for q, t in zip(sides, tiny) if not t]
    out = []
    for j, (k, f) in enumerate(sides):
        g = sides[j - 1][1]
        p = P[k[0]]
        if f and g:
            A = np.column_stack([g[1], -f[1]])
            if abs(np.linalg.det(A)) > 0.15:
                x = g[0] + g[1] * np.linalg.solve(A, f[0] - g[0])[0]
                if np.linalg.norm(x - p) < 1.0:
                    p = x
        elif f or g:
            c, d = f or g
            p = c + d * ((p - c) @ d)
        out.append(p)
        if not f:
            out += list(P[k[1:-1]])
    return np.array(out)


# ---------------------------------------------------------------- pads and holes
@njit(cache=True, parallel=True)
def _behind(H, x0, y0, step, X, reach, Cs, look):
    out = np.zeros((len(X), len(Cs)), np.bool_)
    top = H.max()
    for k in prange(len(X)):
        for i in range(len(Cs)):
            if look[i] <= 0.33:
                continue
            dx, dy = Cs[i, 0] - X[k, 0], Cs[i, 1] - X[k, 1]
            h = np.sqrt(dx * dx + dy * dy)
            dx, dy, up = dx / h, dy / h, Cs[i, 2] / h
            for side in range(-1, 2):
                a = side * (reach[k] + 0.4)
                r = step
                while max(r - reach[k], 0.0) * up < top:
                    u = int(np.round((X[k, 0] - a * dy + r * dx - x0) / step))
                    v = int(np.round((X[k, 1] + a * dx + r * dy - y0) / step))
                    if 0 <= u < H.shape[1] and 0 <= v < H.shape[0] and H[v, u] > max(r - reach[k], 0.0) * up + 0.05:
                        out[k, i] = True
                        break
                    r += step
                if out[k, i]:
                    break
    return out


class Layout:
    """All shapes found on one board, with the photos they are measured in."""

    def __init__(self, sol, B, o, half, th):
        self.sol, self.B, self.o, self.half, self.th = sol, B, o, half, th
        self.S, self.kind, self.form = np.zeros((0, 6)), np.zeros(0, int), np.zeros(0, int)
        self.photos = None
        self.row = np.zeros(0, int)
        self.block = None           # height map of the parts that stand on the board
        self.edge = None            # the outline as last measured
        self.load()

    def load(self):
        old, sol = self.photos, self.sol
        n = len(sol.photos)
        pose = [sol.pose(i) for i in range(n)]
        self.photos = sh.Photos(((read_brightness(p), read_colour(p)) for p in sol.photos), np.stack([p[0] for p in pose]), np.stack([p[1] for p in pose]),
                                np.stack([sol.intr(i) for i in range(n)]), self.B, self.o, self.half)
        if old is not None:
            for k in ("psf", "blur", "sharp", "tone"):
                setattr(self.photos, k, getattr(old, k))
            self.photos.develop()
        self.gsd = float(np.median(np.linalg.norm(self.photos.C, axis=1) / self.photos.its[:, 0]))
        self.look = self.photos.C[:, 2] / np.linalg.norm(self.photos.C, axis=1)

    def add(self, S, kind, row=None):
        S = np.asarray(S, float).reshape(-1, 6)
        self.row = np.r_[self.row, np.full(len(S), -1) if row is None else np.asarray(row, int)].astype(int)
        self.S = np.vstack([self.S, S])
        self.kind = np.r_[self.kind, np.asarray(kind, int)]
        self.form = np.r_[self.form, [self.form_of(s) for s in S]].astype(int)
        for n, v in (("cov", 9.0), ("stat", 0.0), ("level", 0.0), ("proof", 0.0), ("clearly", False), ("cost", 0.0)):
            if hasattr(self, n):
                a = getattr(self, n)
                setattr(self, n, np.concatenate([a, np.full((len(S), *a.shape[1:]), v)]))
        self.relate()

    @staticmethod
    def form_of(s):
        if abs(s[2] - s[3]) < 1e-9 and abs(s[4] - s[2]) < 1e-9:
            return sh.CIRCLE
        return sh.SLOT if s[4] >= min(s[2], s[3]) - 1e-9 else sh.RECT if s[4] == 0 else sh.ROUNDED

    def keep(self, k):
        self.S, self.kind, self.form, self.row = self.S[k], self.kind[k], self.form[k], self.row[k]
        for n in ("cov", "stat", "level", "proof", "clearly", "cost"):
            if hasattr(self, n):
                setattr(self, n, getattr(self, n)[k])
        self.relate()

    def relate(self):
        """Which pad surrounds which hole, and which photo can see which shape."""
        n = len(self.S)
        self.inside = np.full(n, -1)
        P = np.nonzero(self.kind == sh.PAD)[0]
        for j in np.nonzero(self.kind == sh.HOLE)[0]:
            if len(P):
                s = self.S[P]
                c, k = np.cos(s[:, 5]), np.sin(s[:, 5])
                x, y = self.S[j, 0] - s[:, 0], self.S[j, 1] - s[:, 1]
                u, v = np.abs(c * x + k * y), np.abs(-k * x + c * y)
                d = np.maximum(u - s[:, 2], v - s[:, 3])
                i = d.argmin()
                if d[i] < -0.6 * min(self.S[j, 2:4]):
                    self.inside[j] = P[i]
        self.vis = np.broadcast_to(self.look > 0.33, (n, len(self.look))).copy()
        if self.block is not None and n:
            self.vis &= ~self.hidden(self.S[:, :2], self.S[:, 2:4].max(1))

    def rough(self, above, step=0.25):
        """Height map of the parts from a few tracked points on them, good enough to tell which photos
        a part gets in the way of. None if nothing stands on the board."""
        P = (above - self.o) @ self.B
        P = P[(P[:, 2] > 0.5) & (np.abs(P[:, 0]) < self.half[0] - 2) & (np.abs(P[:, 1]) < self.half[1] - 2)]
        if len(P) < 12:
            return None
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        lab = connected_components(cKDTree(P).sparse_distance_matrix(cKDTree(P), 3.0), directed=False)[1]
        H = np.zeros((int(2 * self.half[1] / step) + 2, int(2 * self.half[0] / step) + 2), np.float32)
        for k in np.unique(lab):
            q = P[lab == k]
            if len(q) >= 8:
                hull = cv2.convexHull(((q[:, :2] + self.half) / step).astype(np.float32))
                one = np.zeros(H.shape, np.uint8)
                cv2.fillConvexPoly(one, np.round(hull).astype(np.int32), 1)
                H = np.maximum(H, one * np.float32(np.percentile(q[:, 2], 95)))
        return (H, -self.half[0], -self.half[1], step) if H.max() > 0 else None

    def hidden(self, X, reach):
        """Photos in which a part standing on the board is in the way."""
        return _behind(*self.block, np.ascontiguousarray(X, float), np.ascontiguousarray(reach, float), self.photos.C, self.look)

    def fit(self, todo=None, forms=None, iters=10, start=None, hold=None, th=None):
        todo = np.arange(len(self.S)) if todo is None else np.asarray(todo, int)
        forms = self.form[todo] if forms is None else np.broadcast_to(forms, len(todo))
        if not len(todo):
            return np.zeros((0, 6)), np.zeros((0, 6, 6)), np.zeros((0, 8)), None
        return sh.fit(self.photos, self.S, self.kind, self.inside, self.vis, todo, forms, self.th if th is None else th,
                      self.expect(todo), iters,
                      start=start, hold=hold)

    def expect(self, todo):
        """How bright small shapes should be, going by larger ones of the same kind in the same photo.
        Below about three pixels the photos only show size times brightness, not each by itself."""
        prior = sh.flat_prior(len(todo), len(self.look))
        if not hasattr(self, "level"):
            return prior
        size = 2 * np.minimum(self.S[:, 2], self.S[:, 3]) / self.gsd
        good = (self.stat[:, 1] > 2.5) & (size > 3.5)
        L = self.level
        seen = L[:, :, 0] != 0
        P = np.nonzero(good & (self.kind == sh.PAD))[0]
        W = np.nonzero(good & (self.kind == sh.HOLE) & (self.inside >= 0))[0]
        if len(P) < 3:
            return prior
        rest = np.where(seen[P], L[P, :, 3], np.nan)
        with np.errstate(all="ignore"):
            ratio = np.nan
            if len(W):
                q = np.where(seen[W], (L[W, :, 0] + L[W, :, 5]) / np.maximum(L[W, :, 0] + L[W, :, 3], 0.02), np.nan)
                ratio = _nan(np.nanmedian, q)
        if not np.isfinite(ratio):
            ratio = 0.3
        for n, f in enumerate(todo):
            if size[f] > 3.5:
                continue
            soft = 0.12 * max(size[f] / 2.0, 1.0) ** 2
            d = np.hypot(*(self.S[P, :2] - self.S[f, :2]).T) + 99 * (P == f)
            near = np.argsort(d)[:5]
            with np.errstate(all="ignore"):
                v = _nan(np.nanmedian, rest[near], 0)
            v = np.where(np.isfinite(v), v, _nan(np.nanmedian, rest))
            if self.kind[f] == sh.PAD:
                prior[n, :, 3, 0], prior[n, :, 3, 1] = v, soft * np.abs(v) + 0.01
            elif self.inside[f] >= 0:
                # b + W is the wall, b + P the ring around it
                base = np.where(L[f, :, 0] != 0, L[f, :, 0], np.median(L[P, :, 0]))
                prior[n, :, 3, 0], prior[n, :, 3, 1] = v, 0.15 * np.abs(v) + 0.01
                prior[n, :, 5, 0], prior[n, :, 5, 1] = ratio * (base + v) - base, soft * (base + v) + 0.01
                prior[n, :, 6, 0], prior[n, :, 6, 1] = prior[n, :, 5, 0], 2 * prior[n, :, 5, 1]
        return prior

    def sweep(self, times=1, iters=8, todo=None):
        n = len(self.S)
        if not hasattr(self, "cov") or len(self.cov) != n:
            self.cov, self.stat = np.full((n, 6, 6), 9.0), np.zeros((n, 8))
            self.level = np.zeros((n, len(self.look), sh.M))
        for _ in range(times):
            t = np.arange(n) if todo is None else np.asarray(todo, int)
            # pads first, then the holes in them
            for k in (sh.PAD, sh.HOLE):
                q = t[self.kind[t] == k]
                if len(q):
                    S, C, Q, L = self.fit(q, iters=iters)
                    self.S[q], self.cov[q], self.stat[q], self.level[q] = S, C, Q, L

    def clear(self, count=20):
        """The shapes that show best how the camera draws an edge."""
        s = self.S
        size = np.minimum(s[:, 2], s[:, 3]) * 2 / self.gsd
        k = np.nonzero((self.stat[:, 1] > 1.5) & (size > 2.4) & (self.kind == sh.PAD) & (s[:, 2] < 25 * self.gsd))[0]
        if len(k) < 4:
            k = np.nonzero((self.stat[:, 1] > 1.2) & (size > 1.8))[0]
        k = k[np.argsort(-self.stat[k, 1] * np.minimum(size[k], 6))]
        # spread over the board
        pick = []
        for i in k:
            if len(pick) < count and all(np.hypot(*(s[i, :2] - s[j, :2])) > 1.5 for j in pick):
                pick.append(i)
        return np.array(pick, int)

    def tune(self, rounds=1, level=True):
        k = self.clear()
        if len(k) >= 3:
            sh.tune(self.photos, self.S, self.kind, self.inside, self.vis, k, self.form[k], self.th, rounds, level)
        return k

    def choose(self, todo):
        """Circle, slot, rectangle or rounded rectangle: the simplest that explains the photos."""
        todo = np.asarray(todo, int)
        if not len(todo):
            return
        cost, par, cov = [], [], []
        for f in (sh.CIRCLE, sh.SLOT, sh.RECT, sh.ROUNDED):
            S0 = self.S[todo].copy()
            if f == sh.CIRCLE:
                S0[:, 2] = np.sqrt(S0[:, 2] * S0[:, 3])
            else:
                was = self.form[todo] == sh.CIRCLE      # a circle has no direction yet: use the board's
                S0[was, 2] *= 0.94; S0[was, 3] = 0.94 * S0[was, 2]; S0[was, 5] = self.turn()
            if f == sh.ROUNDED:
                S0 = par[2].copy()
                S0[:, 4] = 0.3 * S0[:, 2:4].min(1)
            S, C, Q, _ = self.fit(todo, f, 14, S0)
            cost.append(Q[:, 0] * 5 / 9 + 4.0 * sh.NPAR[f])         # neighbouring pixels are not independent
            par.append(S); cov.append(C)
        cost = np.array(cost)
        # half a tenth of a pixel is not a difference in shape
        e = 0.12 * self.gsd
        cost[sh.SLOT, np.abs(par[1][:, 2] - par[1][:, 3]) < e] = np.inf
        cost[sh.ROUNDED, par[3][:, 2:4].min(1) - par[3][:, 4] < e] = np.inf
        soft = par[3][:, 4] < 0.5 * self.gsd            # the blur alone rounds corners that much
        cost[sh.RECT, soft] = np.minimum(cost[sh.RECT, soft], cost[sh.ROUNDED, soft])
        cost[sh.ROUNDED, soft] = np.inf
        hole = self.kind[todo] == sh.HOLE
        cost[2:, hole] += 60.0                          # drilled or routed: round ends, unless clearly not
        cost[1, hole & (self.S[todo, 2:4].min(1) < 1.5 * self.gsd)] += 60.0         # and tiny ones are drilled
        if not hasattr(self, "cost"):
            self.cost = np.zeros((len(self.S), 4))
        # what each form costs more than the best one; shapes of the same size on a board are the same shape
        self.cost[todo] = np.minimum(cost - cost.min(0), 200.0).T
        f = cost.argmin(0)
        ring = np.isin(np.arange(len(self.S)), self.inside)
        size = np.sort(self.S[:, 2:4], 1)
        for n, i in enumerate(todo):
            like = (self.cost.max(1) > 0) & (self.kind == self.kind[i]) & (ring == ring[i]) & (self.row < 0) \
                & (np.abs(size - size[i]) < (0.45 if size[i, 0] < 2.5 * self.gsd else 0.3) * self.gsd).all(1)
            if like.sum() >= 3:
                g = np.minimum(self.cost[like], 100.0).sum(0).argmin()
                # small ones look much alike, so there the company they keep counts for more
                if self.cost[i, g] < (120 if like.sum() >= 5 and size[i, 0] < 2.5 * self.gsd else 60):
                    f[n] = g
        i = np.arange(len(todo))
        self.form[todo] = f
        self.S[todo] = np.array(par)[f, i]
        self.cov[todo] = np.array(cov)[f, i]
        order = np.sort(cost, 0)
        if not hasattr(self, "clearly"):
            self.clearly = np.zeros(len(self.S), bool)
        self.clearly[todo] = order[1] - order[0] > 60

    def turn(self):
        """The direction most straight-sided pads share, modulo a right angle."""
        k = (self.form != sh.CIRCLE) & (self.stat[:, 1] > 2) & (self.kind == sh.PAD) if hasattr(self, "stat") else np.zeros(0, bool)
        if k.sum() < 3:
            return 0.0
        w = np.minimum(self.stat[k, 1], 10) * self.S[k, 2]
        a = np.angle((w * np.exp(4j * self.S[k, 5])).sum()) / 4
        for _ in range(5):
            d = (self.S[k, 5] - a + np.pi / 4) % (np.pi / 2) - np.pi / 4
            q = w / (1 + (d / 0.01) ** 2)
            a += (q * d).sum() / q.sum()
        return a

    def rows(self, rounds=3, slack=0.02):
        """Narrow pads in a row are alike. They blur into each other, so their common size and direction
        are found from all of them together."""
        groups = [k for r in np.unique(self.row[self.row >= 0]) if len(k := np.nonzero(self.row == r)[0]) >= 3]
        if not groups:
            return
        for k in groups:
            self.form[k] = sh.RECT
            self.S[k, 4] = 0.0
            self.S[k, 5] = np.angle(np.exp(2j * self.S[k, 5]).sum()) / 2
            self.S[k, 2:4] = np.median(self.S[k, 2:4], 0)
        every = np.concatenate(groups)
        hold = np.zeros((len(every), 6))
        hold[:, 2:4], hold[:, 4] = 1 / slack ** 2, 1 / 0.004 ** 2
        for _ in range(rounds):
            S, C, Q, L = self.fit(every, None, 5, hold=hold)
            self.S[every], self.cov[every], self.stat[every], self.level[every] = S, C, Q, L
            for k in groups:
                for j in (2, 3):
                    w = 1 / (self.cov[k, j, j] + 1e-6)
                    v = (w * self.S[k, j]).sum() / w.sum()
                    self.S[k, j] = v
                self.S[k, 5] = np.angle(np.exp(2j * self.S[k, 5]).sum()) / 2

    def families(self):
        """Pads of one footprint and holes of one drill are made with the same size. Where the photos agree
        with that, measure the common size."""
        S, sd = self.S, np.sqrt(np.stack([self.cov[:, 2, 2], self.cov[:, 3, 3]], 1))
        S = S.copy()
        turn = self.turn()
        flip = (self.form != sh.CIRCLE) & (S[:, 3] > S[:, 2])       # length first
        S[flip, 2], S[flip, 3] = S[flip, 3].copy(), S[flip, 2].copy()
        S[flip, 5] += np.pi / 2
        self.S = S.copy()
        turned = [0, 1, 3, 2, 4, 5]
        self.cov[flip] = self.cov[flip][:, turned][:, :, turned]
        sd[flip] = sd[flip][:, ::-1]
        sd[self.form == sh.CIRCLE, 1] = sd[self.form == sh.CIRCLE, 0]
        left = np.ones(len(S), bool)
        ring = np.isin(np.arange(len(S)), self.inside)
        self.family = np.arange(len(S))
        for i in np.argsort(sd.max(1)):
            if not left[i]:
                continue
            tol = np.minimum(0.17 * self.gsd + 3 * np.hypot(sd, sd[i]), 0.35 * self.gsd)
            if self.kind[i] == sh.HOLE and S[i, 3] < 1.2 * self.gsd:
                tol = np.maximum(tol, 0.35 * self.gsd)      # too small to tell one drill from the next
            tol = np.where((self.row >= 0)[:, None] & (self.row[i] >= 0), 0.06, tol)
            m = left & (self.kind == self.kind[i]) & (self.form == self.form[i]) & (ring == ring[i]) & (np.abs(S[:, 2:4] - S[i, 2:4]) < tol).all(1)
            left[m] = False
            k = np.nonzero(m)[0]
            self.family[k] = i
            if len(k) < 3:
                continue
            w = 1 / (sd[k] ** 2 + (0.02 * self.gsd) ** 2)
            c = np.median(S[k, 2:4], 0) if len(k) >= 5 else (w * S[k, 2:4]).sum(0) / w.sum(0)
            self.S[k, 2:4] = c
            if self.form[i] == sh.CIRCLE:
                self.S[k, 4] = c[0]
            elif self.form[i] == sh.SLOT:
                self.S[k, 4] = c[1]
            elif self.form[i] == sh.ROUNDED:
                self.S[k, 4] = np.median(S[k, 4])
        # straight pads run along the board, or at 45 degrees
        k = np.nonzero(self.form != sh.CIRCLE)[0]
        d = (self.S[k, 5] - turn + np.pi / 8) % (np.pi / 4) - np.pi / 8
        near = np.abs(d) < np.maximum(3 * np.sqrt(self.cov[k, 4, 4]), 0.012)
        self.S[k[near], 5] -= d[near]

    def metal(self):
        """Print is as bright as solder, but it shines differently as the phone moves around. Pads with a
        hole are certainly metal; the others must behave like them."""
        P = np.nonzero(self.kind == sh.PAD)[0]
        # a faint dark spot in a printed letter is not a drilled hole
        ring = np.isin(P, self.inside[(self.kind == sh.HOLE) & (self.stat[:, 1] > 4)])
        size = 2 * np.minimum(self.S[P, 2], self.S[P, 3]) / self.gsd
        L = self.level[P]
        with np.errstate(all="ignore"):
            V = np.where(L[:, :, 0] != 0, L[:, :, 3], np.nan)
            sure = ring & (size > 4) & (self.stat[P, 1] > 3)
            if sure.sum() < 2:
                sure = (size > 3) & (self.stat[P, 1] > 0.5 * np.percentile(self.stat[P, 1], 90))
            ref = _nan(np.nanmedian, V[sure], 0)
        # solder mirrors the room, so its brightness changes from photo to photo; ink and paper hardly do
        b = np.where(L[:, :, 0] != 0, L[:, :, 0], np.nan)
        with np.errstate(all="ignore"):
            q = ref / _nan(np.nanmedian, b, 0)
        q = ref[np.isfinite(ref)]
        self.shine = float(np.std(q) / max(abs(np.mean(q)), 1e-3)) if len(q) > 5 else 0.0
        typical = float(np.median(self.stat[P[sure], 1]))
        ok = np.ones(len(self.S), bool)
        self.like = np.ones(len(self.S))
        for i, f in enumerate(P):
            q = np.isfinite(V[i]) & np.isfinite(ref)
            if q.sum() < 6:
                ok[f] = False
                continue
            a, b = V[i, q], ref[q]
            g = (a @ b) / (b @ b)
            same = np.corrcoef(a, b)[0, 1] if np.std(b) > 0.02 * abs(b.mean()) else 1.0
            self.like[f] = same
            if ring[i] and (size[i] < 4.5 or same > 0.35):
                ok[f] = self.stat[f, 1] > (1.5 if size[i] > 4 else 5.0) and (same > 0.65 or self.stat[f, 1] > 0.5 * typical)
            elif self.row[f] >= 0:
                k = np.nonzero(self.row[P] == self.row[f])[0]       # judge a row as a whole
                with np.errstate(all="ignore"):
                    m = _nan(np.nanmean, V[k], 0)
                q = np.isfinite(m) & np.isfinite(ref)
                ok[f] = np.corrcoef(m[q], ref[q])[0, 1] > (0.5 if np.median(self.stat[P[k], 1]) > 0.5 * typical else 0.8)
            else:
                ok[f] = (same > (0.5 if self.stat[f, 1] > 0.6 * typical else 0.7) and 0.55 < g < 1.7 and self.stat[f, 1] > 2.5) or (same > 0.3 and 0.8 < g < 1.25 and self.stat[f, 1] > 6)
        for h in np.nonzero((self.kind == sh.HOLE) & (self.inside >= 0))[0]:
            ok[h] &= ok[self.inside[h]] or self.proof[h] > 0.1         # the middle of a letter goes with the letter
        self.keep(ok)
        self.real()

    def real(self):
        """Drop holes that shrank to nothing, and doubtful ones without a pad around them."""
        self.keep((self.kind == sh.PAD) | ((self.S[:, 2:4].min(1) > 0.4 * self.gsd)
                  & ((self.inside >= 0) | (self.stat[:, 1] > 4) & ((self.proof > 0.1) | (self.S[:, 3] < 3 * self.gsd)))))

    def shade(self, rim=None):
        """Measure the shadow the board casts on the sheet, around it and inside its holes."""
        step = 0.1
        xs, ys = np.arange(-self.half[0], self.half[0], step), np.arange(-self.half[1], self.half[1], step)
        gx, gy = np.meshgrid(xs, ys)
        P = np.column_stack([gx.ravel(), gy.ravel()])
        if rim is not None and rim.S is not None:
            D = distance(P, rim.S)
        else:
            if rim is not None:
                loop = [rim.X]
            else:
                m, mx, my, c = self.mask
                loop = [q[:, 0] * c + [mx[0], my[0]] for q in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
            full = np.zeros(gx.shape, np.uint8)
            cv2.fillPoly(full, [np.round((q - [xs[0], ys[0]]) / step * 16).astype(np.int32) for q in loop], 1, shift=4)
            D = cv2.distanceTransform(1 - full, cv2.DIST_L2, 5).ravel() * step
        for f in np.nonzero((self.kind == sh.HOLE) & (self.S[:, 3] > 0.5) & (self.S[:, 3] > 3 * self.gsd))[0]:
            D = np.maximum(D, -distance(P, self.S[f]))
        sh.ground(self.photos, np.maximum(D, 0).reshape(gx.shape), xs, ys, self.th)

    def rims(self):
        """Bare holes of many pixels: measured at their rim only, which is free of what goes on inside them.
        Not those in a pad: their wall is metal too, so the rim hardly stands out."""
        self.shade(self.edge)
        for f in np.nonzero((self.kind == sh.HOLE) & (self.inside < 0) & (self.S[:, 3] > 3.5 * self.gsd))[0]:
            t = self.trace(self.S[f], self.form[f], True, self.vis[f])
            if self.form[f] != sh.CIRCLE and self.S[f, 2:4].max() < 1.25 * self.S[f, 2:4].min():
                q = self.S[f].copy()                # nearly round: then most likely drilled round
                q[2:5], q[5] = np.sqrt(q[2] * q[3]), 0.0
                c = self.trace(q, sh.CIRCLE, True, self.vis[f])
                if c is not None and (t is None or c.share > 0.9 * t.share and c.rms < 1.3 * t.rms + 0.05 * self.gsd):
                    t, self.form[f] = c, sh.CIRCLE
            if t is not None and t.share > 0.7:
                self.S[f] = t.S
                self.cov[f, 2, 2], self.cov[f, 3, 3] = t.sd ** 2, t.sd ** 2
            elif t is not None:         # the photos disagree along this rim: keep the fit, but say it is less certain
                for i in range(4):
                    self.cov[f, i, i] = max(self.cov[f, i, i], (0.03 + 0.5 * t.rms) ** 2)

    def places(self, E, vis, hole, half=0.5):
        """Exact position of the edge at the places E: points, 1-sigma, usable."""
        E = np.ascontiguousarray(E)
        v = np.broadcast_to(vis, (len(E), len(self.look))) if np.ndim(vis) == 1 else vis
        o, sd, con, used = sh.edges(self.photos, E, np.ascontiguousarray(v), self.th, half, span=3.0 if hole else 4.0).T
        return E[:, :2] + o[:, None] * E[:, 2:4], sd, (used >= 4) & (sd < 0.1) & (con > 2)

    def trace(self, S, form, hole, vis, rounds=6):
        """Fit a shape to its measured rim."""
        from scipy.optimize import least_squares
        S = np.array(S, float)
        round_ = form in (sh.CIRCLE, sh.SLOT)
        half = 0.5 * min(1.0, 0.5 * min(S[2], S[3])) if round_ else 0.5
        for k in range(rounds):
            E = around(S, max(1.5 * self.gsd, 2 * (S[2] + S[3]) / 400), 1.0 if form == sh.RECT else 0.0)
            if hole:
                E[:, 2:5] *= -1
            X, sd, ok = self.places(E, vis if np.ndim(vis) == 1 else self.seen(E), hole, half)
            if ok.sum() < 10:
                return None
            X, sd = X[ok], np.hypot(sd[ok], 0.01)
            p0 = np.array([S[0], S[1], S[2], S[3], S[5], S[4]])[:sh.NPAR[form]]
            f = least_squares(lambda p: distance(X, sh.shape_of(np.r_[p, np.zeros(6 - len(p))], form)) / sd, p0, loss="soft_l1", f_scale=2.0,
                              x_scale=np.array([0.01, 0.01, 0.01, 0.01, 1e-3, 0.01])[:len(p0)])
            new = sh.shape_of(np.r_[f.x, np.zeros(6 - len(p0))], form)
            moved = np.abs(new - S).max()
            S = new
            if moved < 2e-4:
                break
        d = distance(X, S)
        good = np.abs(d) < np.maximum(4 * sd, 0.06)
        rms = float(np.sqrt((d[good] ** 2).mean())) if good.any() else 9.0
        # places next to each other are wrong together, so count only a few as independent
        return Rim(S, form, float(good.sum() / len(E)), rms, float(rms / np.sqrt(max(good.sum() / 6, 1))), X, d)

    def seen(self, E):
        """Photos that see each place, with the parts on the board in mind."""
        v = np.broadcast_to(self.look > 0.33, (len(E), len(self.look))).copy()
        if self.block is not None:
            v &= ~self.hidden(E[:, :2], np.full(len(E), 0.3))
        return v

    def outline(self, mask, xs, ys):
        """The edge of the board itself: one of the usual shapes if that fits, else as measured."""
        step = xs[1] - xs[0]
        c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        (x, y), (a, b), ang = cv2.minAreaRect(c)
        if a < b:
            a, b, ang = b, a, ang + 90
        S0 = np.array([xs[0] + x * step, ys[0] + y * step, a * step / 2, b * step / 2, 0.0, np.deg2rad(ang)])
        C = np.column_stack([xs[0] + c[:, 0, 0] * step, ys[0] + c[:, 0, 1] * step])
        self.shade(self.edge)
        best = None
        for form in (sh.RECT, sh.ROUNDED, sh.CIRCLE, sh.SLOT):
            S = S0.copy()
            if form == sh.ROUNDED:
                S = (best.S if best else S0).copy()
                S[4] = self._corner(C, S)
            elif form == sh.CIRCLE:
                if S0[2] > 1.05 * S0[3]:
                    continue
                S[2] = S[3] = S[4] = np.sqrt(mask.sum() / np.pi) * step
                S[5] = 0.0
            elif form == sh.SLOT:
                S[4] = S[3]
            if np.mean(np.abs(distance(C, S)) > 0.7) > (0.25 if self.block is not None else 0.04):
                continue                                    # has notches or tabs, or is another shape altogether
            t = self.trace(S, form, False, None)
            if t is None or t.share < (0.6 if self.block is not None else 0.85):
                continue
            t.gap = float(np.abs(distance(C, t.S)).mean())
            if best is None or t.share * np.exp(-(t.rms - best.rms) / 0.01) > 1.02 * best.share:
                best = t
        if best is None:
            self.edge = self._freeform(C)
            return self.edge
        self.shade(best)
        t = self.trace(best.S, best.form, False, None)
        if t is not None and t.share > 0.95 * best.share:
            best = t
        # corners are not covered by the straight sides, so a square one needs a look of its own
        if best.form == sh.ROUNDED and best.S[4] < 0.5 * self.gsd:
            best.S[4], best.form = 0.0, sh.RECT
        self.edge = best
        return best

    @staticmethod
    def _corner(C, S):
        """Corner radius from how much of each corner is missing."""
        q = S.copy()
        q[4] = 0.0
        out = []
        c, s = np.cos(S[5]), np.sin(S[5])
        for sx in (-1, 1):
            for sy in (-1, 1):
                p = np.array([S[0] + c * sx * S[2] - s * sy * S[3], S[1] + s * sx * S[2] + c * sy * S[3]])
                out.append(np.linalg.norm(C - p, axis=1).min())
        return float(np.clip(np.median(out) / (np.sqrt(2) - 1), 0.2, 0.95 * min(S[2], S[3])))

    def _freeform(self, C):
        """Any other outline: measured place by place, with straight stretches made straight."""
        P = _even(C, 0.6)
        for k in range(5):
            t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            n = np.column_stack([t[:, 1], -t[:, 0]])
            if area_of(P) < 0:
                n = -n
            E = np.column_stack([P, n, np.zeros(len(P))])
            X, sd, ok = self.places(E, self.seen(E), False, 0.3)
            ok &= np.linalg.norm(X - P, axis=1) < 0.8
            P = np.where(ok[:, None], X, P)
            P = _even(P, 0.6)
        out = _straight(P, 0.035)
        return Rim(None, -1, float(ok.mean()), float(np.median(sd)), float(np.median(sd)), out, np.zeros(len(out)))

    def tidy(self):
        """One shape per place, and nothing drawn inside a hole."""
        n = len(self.S)
        ok = np.ones(n, bool)
        for i in np.argsort(-self.stat[:, 1]):
            if not ok[i]:
                continue
            d = np.hypot(*(self.S[:, :2] - self.S[i, :2]).T)
            same = (self.kind == self.kind[i]) & (d < 0.5 * np.maximum(self.S[:, 2:4].min(1), self.S[i, 2:4].min()))
            if self.kind[i] == sh.HOLE:
                same |= (d < 0.9 * self.S[i, 2:4].min()) & (self.S[:, 2:4].min(1) < 1.05 * self.S[i, 2:4].min())
            same[i] = False
            ok &= ~same
        self.keep(ok)

    # ------------------------------------------------------------ what is a hole and what is not
    def compare(self, todo):
        """Do the photos see through the board here? A real hole shows its wall and the paper below, and both
        shift the right way as the camera moves. The same drawing with the depth reversed is just as
        flexible but wrong, so only a real hole prefers one over the other.
        Returns the preference (log of the misfit), the fitted shapes and their figures."""
        todo = np.asarray(todo, int)
        kind, inside, vis = self.kind.copy(), self.inside.copy(), self.vis.copy()
        self.kind[todo] = sh.HOLE
        self.relate()
        S, C, Q, _ = self.fit(todo, None, 10)
        _, _, R, _ = self.fit(todo, None, 10, th=-self.th)
        self.kind, self.inside, self.vis = kind, inside, vis
        return R[:, 4] - Q[:, 4], S, Q

    def pierce(self):
        """Tell holes from flat spots, and look for small holes in the middle of round pads."""
        self.vias(2.5)          # first, or a pad whose hole was overlooked would itself look like a hole
        size = 2 * np.minimum(self.S[:, 2], self.S[:, 3])
        filled = np.isin(np.arange(len(self.S)), self.inside)
        k = np.nonzero((self.kind == sh.PAD) & ~filled & (size > 0.7)
                       & (self.S[:, 2:4].max(1) < np.where(size > max(1.0, 4 * self.gsd), 12.0, 2.2) * self.S[:, 2:4].min(1)))[0]
        if len(k):
            better, S, Q = self.compare(k)
            self.seen1 = np.column_stack([2 * self.S[k, 2:4], better, Q[:, 1]])
            for f, b, s, q in zip(k, better, S, Q):
                if b > 0.12 and q[1] > 1.0:
                    self.kind[f], self.S[f] = sh.HOLE, s
        # holes seen inside a pad or in the bare board
        k = np.nonzero(self.kind == sh.HOLE)[0]
        self.relate()
        ok = np.ones(len(self.S), bool)
        self.proof = np.zeros(len(self.S))
        if len(k):
            better, S, Q = self.compare(k)
            self.proof[k] = better
            size = 2 * np.minimum(S[:, 2], S[:, 3]) / self.gsd
            # below about six pixels too little of the wall shows; there, a dark round spot in a pad is a hole
            dark = Q[:, 6] < Q[:, 5]
            ringed = (self.inside[k] >= 0) & dark
            # a clear round spot right in the middle of a pad is one too, unless the photos speak against it
            pad = self.S[np.maximum(self.inside[k], 0)]
            centred = (self.inside[k] >= 0) & (Q[:, 1] > 4) & (np.hypot(*(S[:, :2] - pad[:, :2]).T) < 0.2 * pad[:, 3])
            ok[k] = (Q[:, 1] > 0.8) & np.where(size > 6, (better > 0.015) | centred & (better > -0.015),
                                               ringed | ((Q[:, 1] > 4) & (Q[:, 6] < 0) & (size > 3)))
            self.S[k] = S
            self.seen2 = np.column_stack([2 * S[:, 2:4], better, Q[:, 1], ringed, ok[k]])
        self.keep(ok)
        self.tidy()
        self.vias(0.75)

    def solve(self, step=lambda f: None):
        """The whole way from first candidates to measured pads and holes. False: this is no board."""
        free = lambda: np.nonzero(self.row < 0)[0]
        self.sweep(1, 6)
        self.keep(self.stat[:, 1] > 0.6)
        if len(self.S) < 4:
            return False
        self.tune()
        self.keep(self.stat[:, 1] > 0.6)
        self.sweep(1, 6)
        self.rows(8)
        self.choose(np.nonzero((self.kind == sh.PAD) & (self.row < 0))[0])
        self.tidy()
        self.tune()
        step(0.4)
        self.pierce()
        self.sweep(1, 6)
        self.choose(np.nonzero(self.kind == sh.HOLE)[0])
        self.rows()
        self.metal()
        step(0.55)
        if not self.sure():
            return False
        for k in range(3):
            self.tune()
            if not (k == 0 and self.polish()):
                self.settle()
            self.sweep(1, 8, free())
            self.rows()
            step(0.6 + 0.08 * k)
        self.choose(np.nonzero((self.row < 0) & ~self.clearly)[0])
        self.sweep(1, 8, free())
        self.metal()
        self.settle()
        self.sweep(1, 8, free())
        self.rims()
        # a pad that loses its hole again was only fitted as round to go with it
        had = np.isin(np.arange(len(self.S)), self.inside)
        self.row[had] -= 1000
        self.real()
        had = self.row < -500
        self.row[had] += 1000
        k = np.nonzero(had & ~np.isin(np.arange(len(self.S)), self.inside) & (self.row < 0))[0]
        if len(k):
            self.choose(k)
            self.sweep(1, 8, k)
        step(0.9)
        return self.sure()

    def found(self, old, rim=None, above=None):
        mask, xs, ys, cell = self.mask
        if rim is None:
            rim = self.outline(mask, xs, ys) or old.rim
        self.families()
        v = lambda i: np.maximum(self.cov[:, i, i], 0)
        sd = np.sqrt(np.column_stack([(v(0) + v(1)) / 2, v(2), np.where(self.form == sh.CIRCLE, v(2), v(3))]))
        return Found(self.B, self.o, self.th, rim, self.S, self.kind, self.form, sd, self.inside, self.gsd,
                     picture(self.sol, self.B, self.o, self.half, cell, hidden=None if self.block is None else self.hidden), above if old is None else old.above, self, self.smear())

    def smear(self):
        """Width of the blur in the photos, on the board: typical 1-sigma in mm."""
        ph = self.photos
        x, y = np.meshgrid(np.linspace(-0.7, 0.7, 5) * self.half[0], np.linspace(-0.7, 0.7, 5) * self.half[1])
        d = np.array([sh._defocus(R, t, x, y, ph.psf) for R, t in zip(ph.R, ph.t)])
        return self.gsd * float(np.sqrt(max(ph.psf[0] ** 2 + np.median(d), 0.05)))

    def polish(self):
        """Solve the cameras again from where each photo sees each pad, which is known to a few hundredths
        of a pixel, and move the frame along. True if that held up."""
        from . import dense
        from .solve import polish
        size = 2 * np.minimum(self.S[:, 2], self.S[:, 3]) / self.gsd
        k = np.nonzero((self.stat[:, 1] > 3) & (size > 2.2) & (size < 25) & (self.kind == sh.PAD))[0]
        nv = len(self.look)
        if len(k) < 6:
            return False
        s = sh.sightings(self.photos, self.S, self.kind, self.inside, self.vis, k, self.form[k], self.th)
        s = s[s[:, 4] < 0.25]
        if len(s) < 6 * nv:
            return False
        ph, sol = self.photos, self.sol
        up = lambda S: ph.lift[0] + S[:, :2] @ ph.lift[1:]
        X = self.o + np.column_stack([self.S[k, :2], up(self.S[k])]) @ self.B.T
        cam, who, uv, sd = s[:, 0].astype(np.int64), np.searchsorted(k, s[:, 1].astype(int)), s[:, 2:4], np.hypot(s[:, 4], 0.04)
        # the table and the sheet around the board hold the level
        views = dense.make_views(sol, min(1.0, 1600 / max(p.green.shape[1] for p in sol.photos)))
        g = np.stack(np.meshgrid(*[np.arange(-h, h, 3.0) for h in self.half]), -1).reshape(-1, 2)
        Q = np.zeros((len(g), 9))
        Q[:, :3], Q[:, 3:6], Q[:, 6] = self.o + np.column_stack([g, 0 * g[:, 0]]) @ self.B.T, self.B[:, 2], 0.02
        F = dense.ties(Q, sol, views, np.zeros((nv, *views[0].img.shape), np.float32), self.gsd)
        new = polish(sol, np.vstack([X, F[0]]), np.r_[cam, F[1]], np.r_[who, F[2] + len(X)], np.vstack([uv, F[3]]), np.r_[sd, F[4]])
        a, b = sol.stats, new.stats
        if b["edge_rms"] > 1.1 * a["edge_rms"] + 0.02 or b["tie_rms"] > 0.6:
            return False
        # where the pads are now: the point closest to all lines of sight
        from .geometry import undistort_pt
        A, y = np.zeros((len(k), 3, 3)), np.zeros((len(k), 3))
        for i in range(nv):
            R, t = new.pose(i)
            it, C = new.intr(i), camera_center(R, t)
            for w, p, e in zip(who[cam == i], uv[cam == i], sd[cam == i]):
                d = R.T @ np.array([*undistort_pt((p[0] - it[1]) / it[0], (p[1] - it[2]) / it[0], *it[3:8]), 1.0])
                d /= np.linalg.norm(d)
                M = (np.eye(3) - np.outer(d, d)) / e ** 2
                A[w] += M
                y[w] += M @ C
        ok = np.bincount(who, minlength=len(k)) >= 5
        N = np.linalg.solve(A[ok], y[ok][..., None])[..., 0]
        P = np.column_stack([self.S[k][ok, :2], np.zeros(ok.sum())])
        q = np.sqrt(np.minimum(size[k][ok], 8))
        for _ in range(4):
            mp, mn = np.average(P, 0, q), np.average(N, 0, q)
            U, D, Vt = np.linalg.svd(((N - mn) * q[:, None]).T @ (P - mp))
            Z = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            B = U @ Z @ Vt
            f = (D * np.diag(Z)).sum() / (((P - mp) ** 2).sum(1) * q).sum()
            e = np.linalg.norm(N - mn - f * (P - mp) @ B.T, axis=1)
            q = np.sqrt(np.minimum(size[k][ok], 8)) / (1 + (e / max(2 * np.median(e), 1e-4)) ** 2)
        if abs(f - 1) > 0.02 or np.median(e) > 0.1:
            return False
        self.sol, self.B, self.o = new, B, mn - f * B @ mp
        self.th = float(self.o[2])
        self.S[:, :5] *= f
        self.half = tuple(h * f for h in self.half)
        if hasattr(self, "mask"):
            m, xs, ys, c = self.mask
            self.mask = m, xs * f, ys * f, c
        self.edge = None
        self.load()
        return True

    def settle(self):
        """Move the frame to where the top face turned out to be."""
        l = self.photos.lift
        n = self.B @ np.array([-l[1], -l[2], 1.0])
        n /= np.linalg.norm(n)
        e = self.B[:, 0] - n * (n @ self.B[:, 0])
        e /= np.linalg.norm(e)
        self.o = self.o + self.B[:, 2] * l[0]
        self.th += l[0]
        self.B = np.column_stack([e, np.cross(n, e), n])
        self.load()

    def sure(self):
        """Is this a circuit board? Holes that go through pads, or drilled holes together with pads."""
        P = self.kind == sh.PAD
        size = 2 * np.minimum(self.S[:, 2], self.S[:, 3]) / self.gsd
        H = ~P & (self.stat[:, 1] > 2)
        ringed = H & (self.inside >= 0)
        through = H & (self.proof > 0.03) & (size > 4)          # the photos see through it
        flat = P & (self.stat[:, 1] > 3)
        self.count = int(ringed.sum()), int(through.sum()), int(flat.sum())
        # letters like an O look like small ringed holes, but print does not shine like solder
        return bool(through.sum() >= 1 and flat.sum() >= 4 or self.shine > 0.05 and (ringed.sum() >= 2 or flat.sum() >= 8))

    def vias(self, most):
        """The hole of a via is darker than its ring but too small to stand out by itself, so try one in
        every round pad (up to a radius of `most`) and keep it where the photos are explained clearly better."""
        filled = np.isin(np.arange(len(self.S)), self.inside)
        k = np.nonzero((self.kind == sh.PAD) & ~filled & (self.S[:, 2:4].max(1) < most)
                       & (self.S[:, 2:4].max(1) < 1.3 * self.S[:, 2:4].min(1)))[0]
        if not len(k):
            return
        n = len(self.S)
        was, form, flat = self.S.copy(), self.form.copy(), self.stat[:, 4].copy()
        self.S[k, 2:5] = np.sqrt(self.S[k, 2] * self.S[k, 3])[:, None] * 0.97
        self.S[k, 5], self.form[k] = 0.0, sh.CIRCLE
        T = self.S[k].copy()
        T[:, 2:5] *= 0.5
        self.add(T, np.full(len(k), sh.HOLE))
        self.sweep(3, 8, np.r_[k, np.arange(n, n + len(k))])
        H, Q = self.S[n:], self.stat[n:]
        rel = H[:, 2] / self.S[k, 2]
        gain = flat[k] - self.stat[k, 4]
        good = (gain > 0.02) & (Q[:, 1] > 0.5) & (rel > 0.2) & (rel < 0.85) & (H[:, 2] > 0.5 * self.gsd) & ((Q[:, 6] < Q[:, 5]) | (H[:, 2] > 2.5 * self.gsd)) \
            & (np.hypot(*(H[:, :2] - self.S[k, :2]).T) < 0.25 * self.S[k, 2])
        # a hole is darker than its ring from every side, a reflection only from some
        L = self.level[n:]
        seen = L[:, :, 0] != 0
        dark = (seen & (L[:, :, 5] < L[:, :, 3])).sum(1) / np.maximum(seen.sum(1), 1)
        good &= (dark > 0.85) | (H[:, 2] > 2.5 * self.gsd)
        self.trial = np.column_stack([self.S[k, 2], H[:, 2], Q[:, 1], gain, dark, good])
        self.S[k[~good]], self.form[k[~good]] = was[k[~good]], form[k[~good]]
        self.keep(np.r_[np.ones(n, bool), good])


# ---------------------------------------------------------------- the whole thing
@dataclass
class Found:
    """A board: its frame, thickness, outline, pads and holes."""
    B: np.ndarray
    o: np.ndarray
    th: float
    rim: Rim
    S: np.ndarray
    kind: np.ndarray
    form: np.ndarray
    sd: np.ndarray          # 1-sigma of position, half length and half width
    inside: np.ndarray
    gsd: float
    pic: Picture
    above: np.ndarray       # tracked points that stand clearly above the top face, world
    layout: object = None
    blur: float = 0.1       # how far the photos smear an edge, 1-sigma, mm

    @property
    def parts(self):
        """Does anything stand on the board?"""
        q = (self.above - self.o) @ self.B
        if self.rim.S is not None:
            ok = distance(q[:, :2], self.rim.S) < 1.0
        else:
            ok = solid.inside(q[:, :2], [self.rim.X])
        return int((ok & (q[:, 2] > 0.5)).sum()) >= 12


def measure(sol, step=lambda f: None):
    """Look for a circuit board and measure it. None if the object is anything else."""
    w, h = sol.stats["sheet"]
    top = top_plane(sol.problem.X, (w, h))
    if top is None:
        return None
    c, on, above = top
    mid = np.median(on[:, :2], 0)
    if not THICK[0] < c[0] * mid[0] + c[1] * mid[1] + c[2] < THICK[1]:
        return None
    B, o = frame_of(c)
    rough = picture(sol, B, o, (w / 2, h / 2), 0.25)
    m = region_of(rough, on)
    if m is None:
        return None
    (x, y), (a, b), ang = cv2.minAreaRect(max(cv2.findContours(m.astype(np.uint8), 0, 1)[0], key=len))
    if a < b:
        a, b, ang = b, a, ang + 90
    if b * 0.25 < 8:
        return None
    step(0.1)
    B, o = frame_of(c, np.deg2rad(ang), (rough.xs[0] + x * 0.25, rough.ys[0] + y * 0.25))
    half = (a * 0.125 + 3, b * 0.125 + 3)
    size = float(np.median(np.linalg.norm(np.array([camera_center(*sol.pose(i)) for i in range(len(sol.photos))]) - o, axis=1)
                           / np.array([sol.intr(i)[0] for i in range(len(sol.photos))])))
    cell = float(np.clip(0.3 * size, 0.03, 0.12))
    pic = picture(sol, B, o, half, cell)
    gx, gy = np.meshgrid(pic.xs, pic.ys)
    W = np.stack([gx, gy, 0 * gx], -1) @ B.T + o
    inside = cv2.remap(m.astype(np.float32), ((W[..., 0] - rough.xs[0]) / 0.25).astype(np.float32),
                       ((W[..., 1] - rough.ys[0]) / 0.25).astype(np.float32), cv2.INTER_LINEAR) > 0.5
    sp, base, noise, over = spots(pic, inside, size)
    core = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(int(0.5 / cell), 1)) > 0
    plain = float((np.abs(over[core]) < max(4 * noise, 0.25 * base)).mean())        # a board has one colour
    if len(sp.S) < 4 or plain < 0.3:
        return None
    step(0.2)
    L = Layout(sol, B, o, half, c[0] * o[0] + c[1] * o[1] + c[2])
    L.mask, L.plain = (inside, pic.xs, pic.ys, cell), plain
    L.block = L.rough(above)
    L.add(sp.S, sp.kind, sp.row)
    if not L.solve(step):
        return None
    rim = L.outline(*L.mask[:3])
    if rim is None or rim.share < 0.5:
        return None
    step(0.95)
    out = L.found(None, rim, above)
    step(1.0)
    return out


# ---------------------------------------------------------------- the model
def _srgb(v):
    v = np.clip(v, 0, 1)
    return np.clip(np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)


def _paint(f, loop, cuts):
    """Colours of the top face with every edge as sharp as it really is. The photos smear about a pixel
    across each edge, so there the colour comes from the nearest clean place of the same kind.
    Returns the picture of the bare board and one that has the pads as well."""
    pic, gap = f.pic, 1.6 * f.gsd
    gx, gy = np.meshgrid(pic.xs, pic.ys)
    X = np.column_stack([gx.ravel(), gy.ravel()])
    shape = gx.shape
    step = pic.xs[1] - pic.xs[0]
    P, H = np.nonzero(f.kind == sh.PAD)[0], np.nonzero(f.kind == sh.HOLE)[0]
    on = solid.inside(X, [loop]).reshape(shape)
    clean = cv2.erode(on.astype(np.uint8), np.ones((2 * int(np.ceil(gap / step)) + 1,) * 2, np.uint8)) > 0

    def window(s, more):
        e = np.hypot(s[2], s[3]) + more
        i, j = np.searchsorted(pic.xs, [s[0] - e, s[0] + e]), np.searchsorted(pic.ys, [s[1] - e, s[1] + e])
        return slice(max(j[0], 0), j[1] + 1), slice(max(i[0], 0), i[1] + 1)

    def dist(s, w):
        return distance(np.column_stack([gx[w].ravel(), gy[w].ravel()]), s).reshape(gx[w].shape)

    drilled = np.zeros(shape, bool)
    for h in f.S[H]:
        w = window(h, gap)
        drilled[w] |= dist(h, w) < gap
    bare = clean & ~drilled
    for q in f.S[P]:
        w = window(q, gap)
        bare[w] &= dist(q, w) > gap
    if not bare.any():
        bare = clean
    k = ndi.distance_transform_edt(~bare, return_distances=False, return_indices=True)
    board = pic.rgb[k[0], k[1]]
    full = board.copy()
    metal = []
    for q in f.S[P]:
        w = window(q, step)
        m = (dist(q, w) < -min(gap, 0.8 * min(q[2], q[3]))) & ~drilled[w]
        metal.append(np.median(pic.rgb[w][m], 0) if m.sum() > 3 and min(q[2], q[3]) > 0.8 * gap else None)
    known = np.array([m for m in metal if m is not None])
    usual = np.median(known, 0) if len(known) else np.array([0.6, 0.6, 0.6])
    for q, c in zip(f.S[P], metal):
        w = window(q, 2 * step)
        d = dist(q, w)
        m = (d < -gap) & ~drilled[w]
        v = np.where(m[..., None], pic.rgb[w], usual if c is None else c)
        full[w] = np.where((d < 0)[..., None], v, full[w])
    return board, full


def build(f, soft=()):
    """The board as a solid. Returns V, F, colours, top or side, underside, points for measuring.
    `soft`: more points for the top face, where colours will change."""
    loop = solid.ring(f.rim.S, most=0.4) if f.rim.S is not None else solid.divide(f.rim.X, 0.4)
    if solid.area(loop) < 0:
        loop = loop[::-1]
    P, H = np.nonzero(f.kind == sh.PAD)[0], np.nonzero(f.kind == sh.HOLE)[0]
    cuts = []
    used = np.zeros(len(f.S), bool)
    for h in H:
        c = solid.ring(f.S[h])
        # only holes that stay clear of the edge and of each other
        if not solid.inside(c, [loop]).all() or _apart(c, loop) < 0.04 or any(_apart(c, q) < 0.04 or solid.inside(c[:1], [q])[0] for q in cuts):
            continue
        cuts.append(c)
        used[h] = True
    # two lines close together keep the colours apart; with points further apart triangles slip through
    soft = [solid.ring(f.S[p], g, most=0.07) for p in P for g in (-0.01, 0.01)] + list(soft)
    area = abs(solid.area(loop))
    spacing = float(np.clip(np.sqrt(area / 40000), 0.25, 0.8))
    for k in range(5):
        V, F, part, _ = solid.plate(loop, cuts, f.th, soft, spacing=spacing * (1 + 0.07 * k))
        if mesh.is_watertight(F):
            break
    else:
        F = mesh.close(F)
    board, full = _paint(f, loop, cuts)
    pad = np.zeros(len(V), bool)
    for p in P:
        near = np.nonzero(np.hypot(*(V[:, :2] - f.S[p, :2]).T) < np.hypot(f.S[p, 2], f.S[p, 3]) + 0.05)[0]
        pad[near[distance(V[near, :2], f.S[p]) < 0]] = True
    # the rim of a hole in a pad belongs to the pad
    u, v = f.pic.at(V[:, 0], V[:, 1])
    u, v = np.clip(np.round(u).astype(int), 0, len(f.pic.xs) - 1), np.clip(np.round(v).astype(int), 0, len(f.pic.ys) - 1)
    C = board[v, u]
    own = np.zeros((len(V), 3))
    for p in P:
        near = np.nonzero(pad & (np.hypot(*(V[:, :2] - f.S[p, :2]).T) < np.hypot(f.S[p, 2], f.S[p, 3]) + 0.05))[0]
        near = near[distance(V[near, :2], f.S[p]) < 0]
        if len(near):
            # step inwards a little: the picture is coarser than the outline
            q = f.S[p, :2] + (V[near, :2] - f.S[p, :2]) * max(1 - 1.5 * (f.pic.xs[1] - f.pic.xs[0]) / min(f.S[p, 2:4]), 0.3)
            a, b = f.pic.at(q[:, 0], q[:, 1])
            a, b = np.clip(np.round(a).astype(int), 0, len(f.pic.xs) - 1), np.clip(np.round(b).astype(int), 0, len(f.pic.ys) - 1)
            own[near] = full[b, a]
    C = np.where(pad[:, None], own, C)
    C[part == 1] *= 0.7
    C = _srgb(C)
    C[part == 2] = 170
    # points for the measuring tools: the top face and the sides
    step = float(np.clip(np.sqrt(area / 20000), 0.3, 1.0))
    lo, hi = loop.min(0), loop.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    X = np.column_stack([gx.ravel(), gy.ravel()])
    X = X[solid.inside(X, [loop, *cuts])]
    top = np.column_stack([X, np.zeros(len(X)), np.zeros((len(X), 2)), np.ones(len(X))])
    L = _even(loop, 0.25)
    t = np.roll(L, -1, 0) - np.roll(L, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    z = -np.linspace(0.12, 0.92, 6) * f.th
    side = np.concatenate([np.column_stack([L, np.full(len(L), a), t[:, 1], -t[:, 0], np.zeros(len(L))]) for a in z])
    Q = np.vstack([top, side])
    W = Q.copy()
    W[:, :3], W[:, 3:] = Q[:, :3] @ f.B.T + f.o, Q[:, 3:] @ f.B.T
    Q = np.column_stack([W, np.full(len(W), max(0.05 * f.gsd, 0.005))])
    V = V @ f.B.T + f.o
    V[part == 2, 2] = 0.0
    low = np.nonzero(part == 1)[0]
    V[low[V[low, 2] < 0.5 * f.th], 2] = 0.0
    return V, F, C, part < 2, part == 2, Q, used


def _apart(P, Q):
    from scipy.spatial import cKDTree
    return float(cKDTree(Q).query(P)[0].min())


def table(f, used):
    """Everything found, for the measuring tools: shapes in world position with their accuracy."""
    k = (f.kind == sh.PAD) | used
    n = np.cumsum(k) - 1
    inside = np.where((f.inside >= 0) & k, n[np.maximum(f.inside, 0)], -1)[k]
    return dict(B=f.B, o=f.o, S=f.S[k], hole=f.kind[k] == sh.HOLE, form=f.form[k], sd=f.sd[k], inside=inside, blur=f.blur)


# ---------------------------------------------------------------- parts standing on the board
def _boolean(kind, A, B):
    import pymeshlab
    ms = pymeshlab.MeshSet()
    for V, F in (A, B):
        ms.add_mesh(pymeshlab.Mesh(np.asarray(V, float), np.asarray(F, np.int32)))
    getattr(ms, f"generate_boolean_{kind}")(first_mesh=0, second_mesh=1)
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix().astype(np.int64)


def _above(V, F, z):
    """The part of a closed solid above a level, closed again with a flat bottom."""
    h = V[:, 2] - z
    h = np.where(np.abs(h) < 1e-9, 1e-9, h)
    up = h > 0
    k = up[F].sum(1)
    whole = F[k == 3]
    # turn every cut triangle so that the vertex on its own comes first
    C = F[(k == 1) | (k == 2)]
    one = up[C].sum(1) == 1
    first = np.argmax(up[C] == one[:, None], axis=1)
    C = np.stack([C[np.arange(len(C)), (first + i) % 3] for i in range(3)], 1)
    n = len(V)
    E = np.concatenate([np.sort(C[:, [0, 1]], 1), np.sort(C[:, [0, 2]], 1)]).astype(np.int64)
    key, idx = np.unique(E[:, 0] * n + E[:, 1], return_inverse=True)
    a, b = key // n, key % n
    t = (h[a] / (h[a] - h[b]))[:, None]
    W = V[a] + t * (V[b] - V[a])
    W[:, 2] = z
    p, q = n + idx[:len(C)], n + idx[len(C):]
    G = np.concatenate([whole, np.column_stack([C[one, 0], p[one], q[one]]), np.column_stack([p[~one], C[~one, 1], C[~one, 2]]),
                        np.column_stack([p[~one], C[~one, 2], q[~one]])])
    G = mesh.close(G)
    used, G = np.unique(G, return_inverse=True)
    return np.vstack([V, W])[used], G.reshape(-1, 3)


def _pieces(V, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(F) * 2), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), shape=(len(V), len(V)))
    return connected_components(g, directed=False)[1]


def _unfold(V, F, rounds=25):
    """Smooth the few places where a surface folds through itself; joining solids would turn them into
    little tunnels."""
    import pymeshlab
    from scipy.sparse import coo_matrix
    n = len(V)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    near = np.asarray(A.sum(1)).ravel()
    V = V.copy()
    for k in range(rounds):
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(V, F.astype(np.int32)))
        ms.compute_selection_by_self_intersections_per_face()
        bad = ms.current_mesh().face_selection_array()
        if not bad.any():
            break
        s = np.zeros(n)
        s[F[bad].ravel()] = 1
        if k > 4:                               # stubborn: take the neighbours along
            s = np.maximum(s, A @ s > 0)
        s = s > 0
        V[s] = 0.4 * V[s] + 0.6 * (A[s] @ V) / near[s, None]
    return V


def standing(f, V, F):
    """The parts on the board, cut from the general model and led straight down into the board.
    Works in board coordinates: points, triangles, and the lines where the feet begin (two points each).
    None if there are none."""
    W = (V - f.o) @ f.B
    low = max(0.3, 1.5 * f.gsd)
    if W[:, 2].max() < low + 0.3:
        return None
    P, T = _above(W, F, low)
    if not len(T):
        return None
    lab = _pieces(P, T)
    line = np.vstack([f.rim.X, solid.ring(f.rim.S, most=0.4)]) if f.rim.S is not None else solid.divide(f.rim.X, 0.4)
    from scipy.spatial import cKDTree
    edge = cKDTree(line)
    Vs, Fs, feet, n = [], [], [], 0
    for k in np.unique(lab[T[:, 0]]):
        q = P[lab == k]
        size = np.ptp(q, 0)
        if size[2] < 0.35 or min(size[:2]) < 0.5:
            continue
        if min(size[:2]) < 3.0 and np.median(edge.query(q[:, :2])[0]) < 0.8:
            continue                        # the general model often has a bead along the edge of the board
        # the general model runs out in a skirt at the foot of a part, so cut above that
        cut = float(np.clip(0.4 * (size[2] + low), low, 1.5))
        A, G = _above(P[lab == k], (np.cumsum(lab == k) - 1)[T[lab[T[:, 0]] == k]], cut)
        if not len(G):
            continue
        ring = np.abs(A[:, 2] - cut) < 1e-6
        cap = ring[G].all(1)
        if not cap.any():
            continue
        # a straight foot: the flat bottom moves down, and upright walls close the gap
        E = np.concatenate([G[cap][:, [0, 1]], G[cap][:, [1, 2]], G[cap][:, [2, 0]]])
        m = len(A)
        E = E[~np.isin(E[:, 0] * m + E[:, 1], E[:, 1] * m + E[:, 0])]
        low_ = np.full(m, -1)
        low_[ring] = m + np.arange(ring.sum())
        feet.append(np.hstack([A[E[:, 0]], A[E[:, 1]]]))
        B = A[ring].copy()
        B[:, 2] = -0.05
        a, b = E[:, 0], E[:, 1]
        G = np.concatenate([G[~cap], low_[G[cap]], np.column_stack([a, b, low_[b]]), np.column_stack([a, low_[b], low_[a]])])
        A = np.vstack([A, B])
        Vs.append(_unfold(A, G))
        Fs.append(G + n)
        n += len(A)
    return (np.vstack(Vs), np.vstack(Fs), np.vstack(feet)) if Vs else None


def _tidy(V, F):
    """Merge points that would coincide in a file, and drop specks. The solid as it was if that opens it."""
    W, G = V, F.copy()
    for _ in range(4):
        E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
        E = np.unique(E[np.linalg.norm(W[E[:, 0]] - W[E[:, 1]], axis=1) < 2e-3], axis=0)
        if not len(E):
            break
        # one short edge after the other, where that keeps the surface whole: its ends share just the two
        # corners opposite; and never two that touch in one go
        faces = {}
        for k in np.nonzero(np.isin(G, E).any(1))[0]:
            for v in G[k]:
                faces.setdefault(int(v), []).append(k)
        used, to = set(), np.arange(len(V))
        for a, b in E.tolist():
            A, B = ({int(v) for k in faces[x] for v in G[k]} for x in (a, b))
            if (A | B) & used or len((A & B) - {a, b}) != 2:
                continue
            to[b] = a
            used |= A | B
        G = to[G]
        G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]
    # a triangle whose third corner lies on its longest side: turn that side over to the neighbour
    for _ in range(4):
        L = np.stack([np.linalg.norm(W[G[:, (i + 1) % 3]] - W[G[:, i]], axis=1) for i in range(3)], 1)
        k = L.argmax(1)
        flat = np.linalg.norm(np.cross(W[G[:, 1]] - W[G[:, 0]], W[G[:, 2]] - W[G[:, 0]]), axis=1) < 2e-5 * L.max(1)
        if not flat.any():
            break
        n = len(W)
        side = {int(a) * n + int(b): m for m, t in enumerate(G) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))} if flat.any() else {}
        done = set()
        for m in np.nonzero(flat)[0]:
            a, b, c = (int(G[m, (k[m] + i) % 3]) for i in range(3))
            o = side.get(b * n + a)
            if o is None or m in done or o in done:
                continue
            d = int(G[o].sum()) - a - b
            if c * n + d in side or d * n + c in side or c == d:
                continue
            G[m], G[o] = (a, d, c), (d, b, c)
            done |= {m, o}
            side[c * n + d] = side[d * n + c] = m
        if not done:
            break
    if not mesh.is_watertight(G):
        G = F
    lab = _pieces(W, G)[G[:, 0]]
    t = W[G]
    vol = np.abs(np.bincount(lab, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6))
    G = G[vol[lab] > 0.2]
    used, G = np.unique(G, return_inverse=True)
    return W[used], G.reshape(-1, 3)


def trim(f, Q, sol):
    """Measured points of the general scan, for a board with parts on it.

    Matching small windows makes dark parts too fat: points at the height of the part, but beside it. There
    the photos show the bare board, so whatever most of them look straight through is not real. The board
    itself is known better than the general scan can measure it, and takes the place of its points.
    Returns the points and the ones on the underside."""
    W = (Q[:, :3] - f.o) @ f.B
    low = max(0.3, 1.5 * f.gsd)
    high = np.nonzero(W[:, 2] > low)[0]
    X = W[high]
    seen, through = np.zeros(len(X)), np.zeros(len(X))
    P, H = f.S[f.kind == sh.PAD], f.S[f.kind == sh.HOLE]
    loop = solid.ring(f.rim.S, most=0.4) if f.rim.S is not None else f.rim.X
    # where the solder mask shows: a map in board coordinates, away from pads, holes and the edge
    gx, gy = np.meshgrid(f.pic.xs, f.pic.ys)
    G = np.column_stack([gx.ravel(), gy.ravel()])
    on = solid.inside(G, [loop]).reshape(gx.shape)
    bare = on.copy()
    step = f.pic.xs[1] - f.pic.xs[0]
    keep = int(np.ceil(1.5 * f.gsd / step))
    for q in np.vstack([P, H]):
        e = np.hypot(q[2], q[3]) + 2 * f.gsd
        i, j = np.searchsorted(f.pic.xs, [q[0] - e, q[0] + e]), np.searchsorted(f.pic.ys, [q[1] - e, q[1] + e])
        w = slice(j[0], j[1] + 1), slice(i[0], i[1] + 1)
        bare[w] &= (distance(np.column_stack([gx[w].ravel(), gy[w].ravel()]), q) > 1.5 * f.gsd).reshape(gx[w].shape)
    bare = cv2.erode(bare.astype(np.uint8), np.ones((2 * keep + 1,) * 2, np.uint8)) > 0
    # ground under tracked points above the board does not count when learning the colour of the mask
    clear = bare.copy()
    u, v = np.round((X[:, 0] - f.pic.xs[0]) / step).astype(int), np.round((X[:, 1] - f.pic.ys[0]) / step).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < bare.shape[1]) & (v < bare.shape[0])
    busy = np.zeros(bare.shape, np.uint8)
    busy[v[ok], u[ok]] = 1
    clear &= cv2.dilate(busy, np.ones((2 * int(1.0 / step) + 1,) * 2, np.uint8)) == 0
    if clear.sum() < 500:
        clear = bare
    k = 2 * int(np.ceil(2.5 * f.gsd / step)) + 1
    paper = cv2.dilate(on.astype(np.uint8), np.ones((k, k), np.uint8)) == 0
    beside = ~solid.inside(X[:, :2], [loop])
    rng = np.random.default_rng(1)
    # what may show behind a point: the board, and for points beside the board also the sheet
    grounds = []
    for z, area, learn, who in ((0.0, bare, clear, np.ones(len(X), bool)), (-f.th, paper, paper, beside)):
        j, i = np.nonzero(learn)
        pick = rng.permutation(len(j))[:4000]
        grounds.append((z, area, np.column_stack([gx[j[pick], i[pick]], gy[j[pick], i[pick]], np.full(len(pick), z)]) @ f.B.T + f.o, who))
    for n, p in enumerate(sol.photos):
        R, t = sol.pose(n)
        C = (camera_center(R, t) - f.o) @ f.B
        im = SRGB_LUT[cv2.blur(read_colour(p), (3, 3))]
        look = lambda Y: _sample(im, project_points(np.ascontiguousarray(R), np.asarray(t, float), sol.intr(n), np.ascontiguousarray(Y))[0])
        c = look(Q[high, :3])
        for z, area, M, who in grounds:
            m = look(M)
            m = m[np.isfinite(m[:, 0])]
            if len(m) < 200:
                continue
            total = np.median(m.sum(1))
            hue = m / np.maximum(m.sum(1, keepdims=True), 1e-4)
            hm = np.median(hue, 0)
            hs = 1.4826 * np.median(np.abs(hue - hm), 0) + 0.02
            bs = 1.4826 * np.median(np.abs(m.sum(1) - total)) / total + 0.05
            q = X[:, :2] + (X[:, :2] - C[:2]) * ((X[:, 2] - z) / (C[2] - X[:, 2]))[:, None]     # where the view ends
            u, v = np.round((q[:, 0] - f.pic.xs[0]) / step).astype(int), np.round((q[:, 1] - f.pic.ys[0]) / step).astype(int)
            ok = who & (u >= 0) & (v >= 0) & (u < bare.shape[1]) & (v < bare.shape[0]) & np.isfinite(c[:, 0])
            ok[ok] = area[v[ok], u[ok]]
            with np.errstate(all="ignore"):
                h = c / np.maximum(c.sum(1, keepdims=True), 1e-4)
                g = c.sum(1) / total
                like = (np.abs(h - hm) < 3.5 * hs).all(1) & (g > 0.3) & (g < 1 + 4 * bs)       # darker is fine: shadow
            seen += ok
            through += ok & like
    # seen from the side of the part itself, the wall shows behind such a point, so half the photos never object
    false = (seen >= 4) & (through > 0.28 * seen)
    # a whole part of the same colour as the board: then this tells nothing
    u, v = np.clip(np.round((X[:, 0] - f.pic.xs[0]) / step).astype(int), 0, bare.shape[1] - 1), np.clip(np.round((X[:, 1] - f.pic.ys[0]) / step).astype(int), 0, bare.shape[0] - 1)
    lab = ndi.label(cv2.dilate(busy, np.ones((2 * int(0.6 / step) + 1,) * 2, np.uint8)))[0][v, u]
    for k in np.unique(lab):
        m = lab == k
        if m.sum() > 200 and false[m].mean() > 0.85 and np.ptp(X[m, :2], 0).min() > 4 and X[m, 2].max() > 1.5:
            false[m] = False
    Y = Q[high[~false]]
    y = X[~false]
    # the board in place of what was measured of it, except under the parts
    Q0 = build(f)[5]
    q = (Q0[:, :3] - f.o) @ f.B
    u, v = np.round((y[:, 0] - f.pic.xs[0]) / step).astype(int), np.round((y[:, 1] - f.pic.ys[0]) / step).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < bare.shape[1]) & (v < bare.shape[0])
    busy[:] = 0
    busy[v[ok], u[ok]] = 1
    busy = cv2.morphologyEx(busy, cv2.MORPH_CLOSE, np.ones((2 * int(np.ceil(1.0 / step)) + 1,) * 2, np.uint8))
    u, v = np.clip(np.round((q[:, 0] - f.pic.xs[0]) / step).astype(int), 0, bare.shape[1] - 1), np.clip(np.round((q[:, 1] - f.pic.ys[0]) / step).astype(int), 0, bare.shape[0] - 1)
    Q0 = Q0[(busy[v, u] == 0) | (q[:, 2] < -0.02)]
    under = Q0[(Q0[:, 5] > 0.9)].copy()
    under[:, 2], under[:, 3:6] = 0.0, [0, 0, -1.0]
    pad = np.zeros((len(Q0), Q.shape[1]))
    pad[:, :7] = Q0[:, :7]
    return np.vstack([Y, pad]), under


def _sample(im, uv):
    """Colour at pixel positions, nan outside."""
    u, v = np.round(uv[..., 0]).astype(int), np.round(uv[..., 1]).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < im.shape[1]) & (v < im.shape[0])
    out = np.full((len(u), 3), np.nan)
    out[ok] = im[v[ok], u[ok]]
    return out


def heights(P, T, step=0.25):
    """Height map of what stands on the board: map, x0, y0, step."""
    (x0, y0), (x1, y1) = P[:, :2].min(0) - step, P[:, :2].max(0) + step
    H = np.zeros((int((y1 - y0) / step) + 2, int((x1 - x0) / step) + 2), np.float32)
    order = np.argsort(P[T][:, :, 2].max(1))
    for t in T[order]:
        q = np.round((P[t, :2] - [x0, y0]) / step).astype(np.int32)
        cv2.fillConvexPoly(H, q, float(P[t, 2].max()))
    return H, x0, y0, step


def again(f, V, F):
    """Measure once more now that it is known which photos a part gets in the way of."""
    L = f.layout
    got = standing(f, V, F)
    if got is None:
        return f
    L.block = heights(*got[:2])
    H, x0, y0, step = L.block
    u, v = np.round((L.S[:, 0] - x0) / step).astype(int), np.round((L.S[:, 1] - y0) / step).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < H.shape[1]) & (v < H.shape[0])
    under = np.zeros(len(L.S), bool)
    under[ok] = H[v[ok], u[ok]] > 0.2
    L.keep(~under)                          # what lies under a part cannot be seen
    L.relate()
    enough = L.vis.sum(1) >= 6
    L.keep(enough)
    L.sweep(2, 8, np.nonzero(L.row < 0)[0])
    L.rows()
    L.rims()
    return L.found(f)


def join(f, V, F, C, measured, contact, Q):
    """Board and parts as one solid. Arguments as they come from the general model."""
    from scipy.spatial import cKDTree
    got = standing(f, V, F)
    soft = []
    if got is not None:
        P, T, feet = got
        d = feet[:, 3:5] - feet[:, :2]
        d = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
        for s in (0.1, 0.3, 0.5, 0.7, 0.9):     # the board keeps its own colour right up to a part
            # staggered, so that no two edges cross the foot at one spot
            soft += [feet[:, :2] * (1 - q) + feet[:, 3:5] * q + g * d for g, q in ((-0.03, s), (0.03, s - 0.07))]
    V0, F0, C0, m0, c0, Q0, used = build(f, soft)
    exact = table(f, used)
    if got is None:
        return V0, F0, C0, m0, c0, Q0, exact
    W0 = (V0 - f.o) @ f.B
    try:
        N, G = _tidy(*_boolean("union", (W0, F0), (P, T)))
        whole = len(G) > 0
    except Exception:
        whole = False
    if not whole:
        N, G = np.vstack([W0, P]), np.vstack([F0, T + len(W0)])
    d, i = cKDTree(W0).query(N)
    X = N @ f.B.T + f.o
    plate = d < 1e-3
    e, j = cKDTree(V).query(X)
    X[plate] = V0[i[plate]]
    colour = np.where(plate[:, None], C0[i], C[j])
    # a foot has the colour of the part right above it
    e, k = cKDTree(feet[:, :2]).query(N[:, :2])
    foot = np.nonzero(~plate & (e < 0.35) & (N[:, 2] < feet[k, 2] + 0.01))[0]
    if len(foot):
        Y = np.column_stack([N[foot, :2], feet[k[foot], 2] + 0.5])
        colour[foot] = np.median(C[cKDTree(V).query(Y @ f.B.T + f.o, k=15)[1]], axis=1)
    ok = np.where(plate, m0[i], measured[j])
    low = np.where(plate, c0[i], False)
    # measured points: parts from the general scan, the rest from the board
    H, x0, y0, step = heights(P, T)
    q = (Q0[:, :3] - f.o) @ f.B
    u, v = np.round((q[:, 0] - x0) / step).astype(int), np.round((q[:, 1] - y0) / step).astype(int)
    on = (u >= 0) & (v >= 0) & (u < H.shape[1]) & (v < H.shape[0])
    under = np.zeros(len(q), bool)
    under[on] = (H[v[on], u[on]] > 0) & (q[on, 2] > -0.02)
    z = (Q[:, :3] - f.o) @ f.B[:, 2]
    keep = Q[z > max(0.3, 1.5 * f.gsd)][:, :7]
    return X, G, colour, ok.astype(bool), low.astype(bool), np.vstack([Q0[~under], keep]), exact
