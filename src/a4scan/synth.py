"""Ground-truth test bench: ray-traced phone photos of objects of exactly known size.

The renderer works per ray through the real (distorted) lens model with a finite
aperture, so nothing is resampled and the geometry is exact. On top of that it
simulates what phone cameras do to pictures: focus breathing, stabiliser shift,
defocus, noise, tone curve, sharpening and JPEG.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from numba import njit, prange

from .geometry import look_at, undistort_pt

BOX, CYL, SPH = 0, 1, 2


# ---------------------------------------------------------------- scene math
@njit(cache=True, fastmath=True)
def _hash(ix, iy, iz):
    h = (ix * 374761393 + iy * 668265263 + iz * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / 16777215.0


@njit(cache=True, fastmath=True)
def _noise(x, y, z):
    fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
    ix, iy, iz = int(fx), int(fy), int(fz)
    x -= fx; y -= fy; z -= fz
    x = x * x * (3 - 2 * x); y = y * y * (3 - 2 * y); z = z * z * (3 - 2 * z)
    r = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w = (x if a else 1 - x) * (y if b else 1 - y) * (z if c else 1 - z)
                r += w * _hash(ix + a, iy + b, iz + c)
    return r


@njit(cache=True, fastmath=True)
def _fbm(x, y, z, scale, octaves):
    a, s, r, n = 1.0, 1.0 / scale, 0.0, 0.0
    for o in range(octaves):
        r += a * _noise(x * s + 17.3 * o, y * s - 9.1 * o, z * s + 3.7 * o)
        n += a
        a *= 0.75
        s *= 2.03
    return r / n


@njit(cache=True, fastmath=True)
def _inside_prim(p, x, y, z):
    c, s = p[8], p[9]
    dx, dy, dz = x - p[1], y - p[2], z - p[3]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    k = int(p[0])
    if k == BOX:
        return abs(lx) <= p[4] and abs(ly) <= p[5] and abs(dz) <= p[6]
    if k == CYL:
        return lx * lx + ly * ly <= p[4] * p[4] and abs(dz) <= p[6]
    return lx * lx + ly * ly + dz * dz <= p[4] * p[4]


@njit(cache=True, fastmath=True)
def _inside(prims, x, y, z):
    r = False
    for i in range(prims.shape[0]):
        if _inside_prim(prims[i], x, y, z):
            r = prims[i, 7] > 0
    return r


@njit(cache=True, fastmath=True)
def _roots(p, ox, oy, oz, dx, dy, dz, out, n):
    c, s = p[8], p[9]
    ax, ay, az = ox - p[1], oy - p[2], oz - p[3]
    lx, ly = c * ax + s * ay, -s * ax + c * ay
    vx, vy = c * dx + s * dy, -s * dx + c * dy
    k = int(p[0])
    if k == SPH:
        b = lx * vx + ly * vy + az * dz
        q = b * b - (lx * lx + ly * ly + az * az - p[4] * p[4])
        if q <= 0:
            return n
        q = np.sqrt(q)
        out[n] = -b - q; out[n + 1] = -b + q
        return n + 2
    t0, t1 = -1e30, 1e30
    if k == BOX:
        for (o, v, h) in ((lx, vx, p[4]), (ly, vy, p[5]), (az, dz, p[6])):
            if abs(v) < 1e-12:
                if abs(o) > h:
                    return n
                continue
            a, b = (-h - o) / v, (h - o) / v
            if a > b:
                a, b = b, a
            t0, t1 = max(t0, a), min(t1, b)
    else:
        A = vx * vx + vy * vy
        if A < 1e-14:
            if lx * lx + ly * ly > p[4] * p[4]:
                return n
        else:
            B = lx * vx + ly * vy
            q = B * B - A * (lx * lx + ly * ly - p[4] * p[4])
            if q <= 0:
                return n
            q = np.sqrt(q)
            t0, t1 = (-B - q) / A, (-B + q) / A
        if abs(dz) > 1e-12:
            a, b = (-p[6] - az) / dz, (p[6] - az) / dz
            if a > b:
                a, b = b, a
            t0, t1 = max(t0, a), min(t1, b)
        elif abs(az) > p[6]:
            return n
    if t0 >= t1:
        return n
    out[n] = t0; out[n + 1] = t1
    return n + 2


@njit(cache=True, fastmath=True)
def _trace(prims, ox, oy, oz, dx, dy, dz, buf):
    """Nearest surface of the CSG solid along the ray, or -1."""
    bs = buf[60:64]                     # bounding sphere of the whole object
    ax, ay, az = bs[0] - ox, bs[1] - oy, bs[2] - oz
    m = ax * dx + ay * dy + az * dz
    if ax * ax + ay * ay + az * az - m * m > bs[3]:
        return -1.0
    n = 0
    for i in range(prims.shape[0]):
        n = _roots(prims[i], ox, oy, oz, dx, dy, dz, buf, n)
    best = 1e30
    e = 1e-4
    for i in range(n):
        t = buf[i]
        if t < 1e-3 or t >= best:
            continue
        a = _inside(prims, ox + dx * (t - e), oy + dy * (t - e), oz + dz * (t - e))
        b = _inside(prims, ox + dx * (t + e), oy + dy * (t + e), oz + dz * (t + e))
        if a != b:
            best = t
    return best if best < 1e29 else -1.0


def _bound(prims):
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for p in prims:
        if p[7] < 0:
            continue
        e = {BOX: (np.hypot(p[4], p[5]),) * 2 + (p[6],), CYL: (p[4], p[4], p[6]), SPH: (p[4],) * 3}[int(p[0])]
        lo, hi = np.minimum(lo, p[1:4] - e), np.maximum(hi, p[1:4] + e)
    c = (lo + hi) / 2
    return np.array([*c, ((hi - lo) ** 2).sum() / 4 + 1e-3])


@njit(cache=True, fastmath=True)
def _normal(prims, x, y, z):
    """Normal from the primitive whose surface is nearest to the point."""
    bd, nx, ny, nz = 1e30, 0.0, 0.0, 1.0
    for i in range(prims.shape[0]):
        p = prims[i]
        c, s = p[8], p[9]
        dx, dy, dz = x - p[1], y - p[2], z - p[3]
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        k = int(p[0])
        a, b, w, d = 0.0, 0.0, 0.0, 1e30
        if k == SPH:
            r = np.sqrt(lx * lx + ly * ly + dz * dz) + 1e-12
            d = abs(r - p[4]); a, b, w = lx / r, ly / r, dz / r
        elif k == BOX:
            ex, ey, ez = abs(lx) - p[4], abs(ly) - p[5], abs(dz) - p[6]
            if max(ex, ey, ez) < 1e-2:
                m = max(ex, ey, ez)
                d = abs(m)
                if m == ex: a = 1.0 if lx > 0 else -1.0
                elif m == ey: b = 1.0 if ly > 0 else -1.0
                else: w = 1.0 if dz > 0 else -1.0
        else:
            r = np.sqrt(lx * lx + ly * ly) + 1e-12
            er, ez = r - p[4], abs(dz) - p[6]
            if max(er, ez) < 1e-2:
                if er > ez: d = abs(er); a, b = lx / r, ly / r
                else: d = abs(ez); w = 1.0 if dz > 0 else -1.0
        if d < bd:
            sg = 1.0 if p[7] > 0 else -1.0
            bd = d
            nx, ny, nz = sg * (c * a - s * b), sg * (s * a + c * b), sg * w
    return nx, ny, nz


@njit(parallel=True, cache=True, fastmath=True)
def _render(H, W, R, t, intr, prims, mat, table, sheet, lift, light, lens_r, focus,
            psf, spp, seed, tex, tex_on, bound):
    img = np.zeros((H, W, 3), np.float32)
    C0 = -(R.T @ t)
    f, cx, cy = intr[0], intr[1], intr[2]
    hw, hh = sheet[0] / 2, sheet[1] / 2
    th, tw = tex.shape
    for v in prange(H):
        np.random.seed(seed * 100003 + v)
        buf = np.empty(64)
        buf[60:64] = bound
        for u in range(W):
            acc0 = acc1 = acc2 = 0.0
            # invert the lens at the pixel centre and step linearly inside the pixel
            x0, y0 = undistort_pt((u - cx) / f, (v - cy) / f,
                                  intr[3], intr[4], intr[5], intr[6], intr[7])
            xa, ya = undistort_pt((u + 1 - cx) / f, (v - cy) / f,
                                  intr[3], intr[4], intr[5], intr[6], intr[7])
            xb, yb = undistort_pt((u - cx) / f, (v + 1 - cy) / f,
                                  intr[3], intr[4], intr[5], intr[6], intr[7])
            for _ in range(spp):
                pu = np.random.normal() * psf
                pv = np.random.normal() * psf
                x = x0 + pu * (xa - x0) + pv * (xb - x0)
                y = y0 + pu * (ya - y0) + pv * (yb - y0)
                # thin lens: pick a point on the aperture, aim at the focal plane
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
                to = _trace(prims, ox, oy, oz, dx, dy, dz, buf)
                a0 = a1 = a2 = 0.0
                nx, ny, nz, spec = 0.0, 0.0, 1.0, 0.0
                px = py = pz = 0.0
                hit = False
                if to > 0:
                    px, py, pz = ox + dx * to, oy + dy * to, oz + dz * to
                    nx, ny, nz = _normal(prims, px, py, pz)
                    n = _fbm(px, py, pz, mat[4], 5) - 0.5
                    m = 1.0 + mat[3] * 2.0 * n
                    a0, a1, a2 = mat[0] * m, mat[1] * m, mat[2] * m
                    spec = mat[5]
                    hit = True
                elif dz < -1e-6:
                    # sheet (corners may curl up by lift[k]) then the table 0.1 mm below
                    tp = -oz / dz
                    for _k in range(3):
                        px, py = ox + dx * tp, oy + dy * tp
                        a = min(max((px + hw) / (2 * hw), 0.0), 1.0)
                        b = min(max((py + hh) / (2 * hh), 0.0), 1.0)
                        zz = 0.0
                        for (w, l) in (((1 - a) * (1 - b), lift[0]), (a * (1 - b), lift[1]),
                                       (a * b, lift[2]), ((1 - a) * b, lift[3])):
                            zz += l * w ** 6
                        tp = (zz - oz) / dz
                    px, py, pz = ox + dx * tp, oy + dy * tp, oz + dz * tp
                    if abs(px) <= hw and abs(py) <= hh:
                        g = 0.84 + 0.02 * (_noise(px * 1.3, py * 1.3, 0.0) - 0.5)
                        if tex_on:
                            iu = int((px + hw) / (2 * hw) * tw)
                            iv = int((hh - py) / (2 * hh) * th)
                            g *= tex[min(max(iv, 0), th - 1), min(max(iu, 0), tw - 1)]
                        a0, a1, a2 = g, g, g * 0.99
                    else:
                        tp = (-0.1 - oz) / dz
                        px, py, pz = ox + dx * tp, oy + dy * tp, -0.1
                        n = _fbm(px * 0.25, py, 0.0, table[4], 5) - 0.5
                        m = max(1.0 + table[3] * 2.0 * n, 0.05)
                        a0, a1, a2 = table[0] * m, table[1] * m, table[2] * m
                    hit = True
                if not hit:
                    acc0 += 0.25; acc1 += 0.26; acc2 += 0.28
                    continue
                # square area light, 5 x 5 jittered cells so soft shadows come out smooth;
                # the corners go first and usually settle it
                nl = lit = 0.0
                hx = hy = hz = 0.0
                cells = 0
                for c in range(29):
                    if c < 4:
                        a, b = float(c & 1), float(c >> 1)
                    else:
                        if c == 4 and (lit == 0.0 or lit == 4.0):
                            break
                        a = (((c - 4) % 5) + np.random.random()) / 5
                        b = (((c - 4) // 5) + np.random.random()) / 5
                    if c == 4:
                        lit, cells = 0.0, 0
                    Lx = light[0] + (a - 0.5) * light[3] - px
                    Ly = light[1] + (b - 0.5) * light[3] - py
                    Lz = light[2] - pz
                    ln = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
                    Lx /= ln; Ly /= ln; Lz /= ln
                    cells += 1
                    if (nx * Lx + ny * Ly + nz * Lz > 0
                            and _trace(prims, px + nx * 0.02, py + ny * 0.02, pz + nz * 0.02, Lx, Ly, Lz, buf) < 0):
                        lit += 1
                vis = lit / cells
                Lx, Ly, Lz = light[0] - px, light[1] - py, light[2] - pz
                ln = np.sqrt(Lx * Lx + Ly * Ly + Lz * Lz)
                Lx /= ln; Ly /= ln; Lz /= ln
                nl = nx * Lx + ny * Ly + nz * Lz
                amb = 0.42 + 0.18 * nz
                sh = amb + 0.62 * max(nl, 0.0) * vis
                sp = 0.0
                if spec > 0 and vis > 0:
                    hx, hy, hz = Lx - dx, Ly - dy, Lz - dz
                    hn = np.sqrt(hx * hx + hy * hy + hz * hz)
                    sp = spec * max((nx * hx + ny * hy + nz * hz) / hn, 0.0) ** 40
                acc0 += a0 * sh + sp; acc1 += a1 * sh + sp; acc2 += a2 * sh + sp
            img[v, u, 0] = acc0 / spp; img[v, u, 1] = acc1 / spp; img[v, u, 2] = acc2 / spp
    return img


# ---------------------------------------------------------------- scenes
def prim(kind, center, size, add=True, yaw=0.0):
    """size: box=(hx,hy,hz) half extents, cylinder=(r,_,hz), sphere=(r,_,_)."""
    a = np.deg2rad(yaw)
    return [kind, *center, *size, 1.0 if add else -1.0, np.cos(a), np.sin(a)]


@dataclass
class Scene:
    name: str
    prims: list
    dims: dict                      # name -> true millimetres
    color: tuple = (0.45, 0.33, 0.25)
    contrast: float = 0.9
    grain: float = 9.0              # size of the coarsest texture blob, mm
    gloss: float = 0.0
    table: tuple = (0.16, 0.10, 0.065, 0.9, 14.0)
    sheet: tuple = (297.0, 210.0)
    lift: tuple = (0.0, 0.0, 0.0, 0.0)
    pattern: bool = False
    height: float = 0.0
    extra: dict = field(default_factory=dict)


def scenes() -> dict[str, Scene]:
    s = {}
    s["block"] = Scene("block", [prim(BOX, (6, -4, 20), (40, 25, 20), yaw=23)],
                       {"length": 80.0, "width": 50.0, "height": 40.0}, height=40)
    s["can"] = Scene("can", [prim(CYL, (0, 0, 45), (30, 0, 45))],
                     {"diameter": 60.0, "height": 90.0}, color=(0.3, 0.42, 0.5), height=90)
    s["bracket"] = Scene(
        "bracket", [prim(BOX, (0, 0, 4), (45, 30, 4), yaw=-15),
                    prim(BOX, (-41 * np.cos(np.deg2rad(-15)), -41 * np.sin(np.deg2rad(-15)), 30), (4, 30, 30), yaw=-15),
                    prim(CYL, (15 * np.cos(np.deg2rad(-15)), 15 * np.sin(np.deg2rad(-15)), 4), (10, 0, 6), add=False)],
        {"length": 90.0, "width": 60.0, "height": 60.0}, color=(0.42, 0.42, 0.45), height=60)
    s["small"] = Scene("small", [prim(BOX, (0, 0, 6), (12.5, 7.5, 6), yaw=40)],
                       {"length": 25.0, "width": 15.0, "height": 12.0}, grain=4.0, height=12)
    s["faint"] = Scene("faint", [prim(BOX, (6, -4, 20), (40, 25, 20), yaw=23)],
                       {"length": 80.0, "width": 50.0, "height": 40.0}, contrast=0.12,
                       color=(0.5, 0.5, 0.52), height=40)
    from .synth_board import make_boards
    for name, (b, parts) in make_boards().items():
        s[name] = Scene(name, parts, {"length": b.w, "width": b.h, "thickness": b.t}, color=(0.16, 0.16, 0.17), contrast=0.7,
                        grain=3.0, height=b.t, extra={"make": b})
    s["ball"] = Scene("ball", [prim(SPH, (0, 0, 35), (35, 0, 0))],
                      {"diameter": 70.0}, color=(0.5, 0.3, 0.2), height=70)
    return s


@dataclass
class Phone:
    width: int = 2560
    height: int = 1440
    f_rel: float = 0.80             # focal length / image width
    k: tuple = (0.045, -0.11, 0.05, 0.0004, -0.0003)
    aperture_mm: float = 1.6        # lens radius
    breathing: float = 0.003        # 1-sigma focal change from refocusing
    ois_px: float = 6.0             # 1-sigma principal point wander
    noise: float = 0.008
    sharpen: float = 0.5
    psf: float = 0.55
    jpeg: int = 93


def capture_path(n, seed=0, dist=430.0, target_z=20.0):
    """A person circling the object three times at different heights."""
    rng = np.random.default_rng(seed)
    out = []
    rings = [(28, 0.40), (48, 0.36), (70, 0.24)]
    for el, share in rings:
        m = max(int(round(n * share)), 4)
        off = rng.uniform(0, 2 * np.pi)
        for i in range(m):
            az = off + 2 * np.pi * i / m + rng.normal(0, 0.05)
            e = np.deg2rad(el + rng.normal(0, 3))
            d = dist * rng.uniform(0.92, 1.1)
            eye = d * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
            tgt = np.array([rng.normal(0, 8), rng.normal(0, 8), target_z * 0.6])
            out.append(look_at(eye, tgt, roll=rng.normal(0, 0.06)))
    return out


@njit(parallel=True, cache=True, fastmath=True)
def _tone(lin, gain, noise, seed):
    H, W, _ = lin.shape
    out = np.empty_like(lin)
    for v in prange(H):
        np.random.seed(seed * 7919 + v)
        for u in range(W):
            for c in range(3):
                a = lin[v, u, c] * gain
                a += np.random.normal() * noise * np.sqrt(min(max(a, 0.01), 1.0))
                a = min(max(a, 0.0), 1.0)
                s = a * 12.92 if a <= 0.0031308 else 1.055 * a ** (1 / 2.4) - 0.055
                out[v, u, c] = s + 0.03 * np.sin(2 * np.pi * (s - 0.5))    # mild S-curve
    return out


def develop(lin, ph: Phone, rng):
    """Linear light -> what a phone would write to a JPEG."""
    s = _tone(lin, rng.uniform(0.92, 1.03), ph.noise, int(rng.integers(1 << 30)))
    if ph.sharpen:
        s = cv2.addWeighted(s, 1 + ph.sharpen, cv2.GaussianBlur(s, (0, 0), 1.2), -ph.sharpen, 0)
    return cv2.convertScaleAbs(np.clip(s, 0, 1), alpha=255)


def render_dataset(scene: Scene, out: Path, n=40, ph: Phone | None = None, seed=1, spp=8,
                   dist=430.0, poses=None, quiet=False):
    ph = ph or Phone()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    prims = np.array(scene.prims, float)
    if "make" in scene.extra:
        scene.extra.update(board=scene.extra["make"].packed(), truth=scene.extra["make"].truth())
    base = np.array([ph.f_rel * ph.width, ph.width / 2 - 0.5 + 9, ph.height / 2 - 0.5 - 7, *ph.k])
    tex = np.ones((1, 1), np.float32)
    if scene.pattern:
        from .sheet import sheet_image
        tex = (sheet_image(12) / 255.0).astype(np.float32) * 0.96 + 0.04
    poses = poses or capture_path(n, seed, dist, scene.height)
    meta = []
    for i, (R, t) in enumerate(poses):
        intr = base.copy()
        intr[0] *= 1 + rng.normal(0, ph.breathing)
        intr[1:3] += rng.normal(0, ph.ois_px, 2)
        focus = float((R @ np.array([0, 0, scene.height * 0.7]) + t)[2])
        if "board" in scene.extra:
            from . import synth_board
            b = scene.extra["board"]
            lin = synth_board.render(ph.height, ph.width, R, t, intr, b["cls"], b["pose"], b["holes"], b["rim"], b["col"],
                                     b["gloss"], prims.reshape(-1, 10), np.array([*scene.color, scene.contrast, scene.grain, 0.0]),
                                     np.array(scene.table, float), np.array(scene.sheet, float),
                                     np.array([-350.0, 260.0, 900.0, 260.0]), ph.aperture_mm, focus, ph.psf, spp,
                                     seed * 1000 + i, _bound(prims) if len(prims) else np.zeros(4))
        else:
            lin = _render(ph.height, ph.width, R, t, intr, prims,
                          np.array([*scene.color, scene.contrast, scene.grain, scene.gloss]),
                          np.array(scene.table, float), np.array(scene.sheet, float),
                          np.array(scene.lift, float), np.array([-350.0, 260.0, 900.0, 260.0]),
                          ph.aperture_mm, focus, ph.psf, spp, seed * 1000 + i, tex, scene.pattern, _bound(prims))
        img = develop(lin, ph, rng)
        cv2.imwrite(str(out / f"img_{i:03d}.jpg"), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, ph.jpeg])
        meta.append({"R": R.tolist(), "t": t.tolist(), "intr": intr.tolist()})
        if not quiet:
            print(f"\r{scene.name}: {i + 1}/{len(poses)}", end="", flush=True)
    if not quiet:
        print()
    (out / "truth.json").write_text(json.dumps(
        {"scene": scene.name, "dims": scene.dims, "sheet": scene.sheet, "prims": scene.prims,
         "cams": meta, **({"board": scene.extra["truth"]} if "truth" in scene.extra else {})}))
    return meta


@njit(parallel=True, cache=True)
def surface_distance(prims, P):
    """Unsigned distance from points to the true surface, by dense local search along
    the analytic primitives (valid where primitives do not blend)."""
    n = P.shape[0]
    out = np.empty(n)
    for i in prange(n):
        best = 1e30
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        for j in range(prims.shape[0]):
            p = prims[j]
            c, s = p[8], p[9]
            dx, dy, dz = x - p[1], y - p[2], z - p[3]
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            k = int(p[0])
            if k == SPH:
                d = abs(np.sqrt(lx * lx + ly * ly + dz * dz) - p[4])
            else:
                if k == BOX:
                    ex, ey = abs(lx) - p[4], abs(ly) - p[5]
                else:
                    ex, ey = np.sqrt(lx * lx + ly * ly) - p[4], -1e30
                ez = abs(dz) - p[6]
                m = max(ex, ey, ez)
                if m <= 0:
                    d = -m
                else:
                    d = np.sqrt(max(ex, 0.0) ** 2 + max(ey, 0.0) ** 2 + max(ez, 0.0) ** 2)
            best = min(best, d)
        out[i] = best
    return out
