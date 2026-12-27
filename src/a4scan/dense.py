"""Dense surface measurement on the CPU.

1. masks():     separate object from sheet/table (both are planes, so their picture can
                be predicted in every photo) and carve a rough hull to know where to look
2. depth_map(): PatchMatch stereo per photo, inside that region only
3. fuse():      keep only surface that several photos agree on
4. refine():    re-measure every surviving point on the original full-size photos through
                the full lens model, giving each point its own uncertainty
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit, prange

from .geometry import SRGB_LUT, camera_center, project_points, undistort_pt
from .paper import project1


@dataclass
class View:
    """Photo resampled to an ideal pinhole camera at working resolution."""
    img: np.ndarray       # float32
    K: np.ndarray         # f, cx, cy
    R: np.ndarray
    t: np.ndarray
    mask: np.ndarray | None = None      # 1 object, 0 bare plane, 2 unknown; holes filled
    raw: np.ndarray | None = None       # same before filling holes


@njit(cache=True, parallel=True, fastmath=True)
def _undistort_map(h, w, k, intr):
    mx, my = np.empty((h, w), np.float32), np.empty((h, w), np.float32)
    from_f, cx, cy = k[0], k[1], k[2]
    for v in prange(h):
        for u in range(w):
            x, y = (u - cx) / from_f, (v - cy) / from_f
            r2 = x * x + y * y
            rad = 1 + r2 * (intr[3] + r2 * (intr[4] + r2 * intr[5]))
            xd = x * rad + 2 * intr[6] * x * y + intr[7] * (r2 + 2 * x * x)
            yd = y * rad + intr[6] * (r2 + 2 * y * y) + 2 * intr[7] * x * y
            mx[v, u] = intr[0] * xd + intr[1]
            my[v, u] = intr[0] * yd + intr[2]
    return mx, my


def make_views(sol, scale):
    out = []
    for i, p in enumerate(sol.photos):
        it = sol.intr(i)
        R, t = sol.pose(i)
        h, w = p.green.shape
        g = p.green
        if scale < 0.75:
            g = cv2.GaussianBlur(g, (0, 0), 0.45 / scale)
        hs, ws = int(h * scale), int(w * scale)
        k = np.array([it[0] * scale, (it[1] + 0.5) * scale - 0.5, (it[2] + 0.5) * scale - 0.5])
        mx, my = _undistort_map(hs, ws, k, it)
        im = cv2.remap(g, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out.append(View(im.astype(np.float32), k, R, t))
    return out


# ---------------------------------------------------------------- masks and hull
@njit(cache=True, fastmath=True)
def _bil(im, x, y):
    ix, iy = int(np.floor(x)), int(np.floor(y))
    if ix < 0 or iy < 0 or ix >= im.shape[1] - 1 or iy >= im.shape[0] - 1:
        return -1.0
    fx, fy = x - ix, y - iy
    return ((im[iy, ix] * (1 - fx) + im[iy, ix + 1] * fx) * (1 - fy)
            + (im[iy + 1, ix] * (1 - fx) + im[iy + 1, ix + 1] * fx) * fy)


@njit(cache=True, parallel=True, fastmath=True)
def _plane_mosaic(vals, bw):
    """Most common value over the views at each plane cell (the object covers different
    cells from different sides, the plane itself always looks the same)."""
    n, h, w = vals.shape
    out = np.full((h, w), -1.0, np.float32)
    share = np.zeros((h, w), np.float32)
    for y in prange(h):
        v = np.empty(n)
        for x in range(w):
            m = 0
            for k in range(n):
                if vals[k, y, x] >= 0:
                    v[m] = vals[k, y, x]
                    m += 1
            if m < 4:
                continue
            best, bv = -1.0, 0.0
            for a in range(m):
                s = sv = 0.0
                for b in range(m):
                    d = (v[a] - v[b]) / bw
                    if d * d < 4:
                        g = 1 - d * d / 4
                        s += g
                        sv += g * v[b]
                if s > best:
                    best, bv = s, sv / s
            out[y, x] = bv
            share[y, x] = best / m
    return out, share


@njit(cache=True, parallel=True, fastmath=True)
def _sample_plane(im, K, R, t, xs, ys, z):
    out = np.empty((len(ys), len(xs)), np.float32)
    for j in prange(len(ys)):
        for i in range(len(xs)):
            X, Y = xs[i], ys[j]
            c = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * z + t[2]
            u = K[0] * (R[0, 0] * X + R[0, 1] * Y + R[0, 2] * z + t[0]) / c + K[1]
            v = K[0] * (R[1, 0] * X + R[1, 1] * Y + R[1, 2] * z + t[1]) / c + K[2]
            out[j, i] = _bil(im, u, v)
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _predict_plane(h, w, K, R, t, ref, lo, hi, x0, y0, cell, gain):
    """What the bare sheet and table would look like in this photo: value, and the range
    allowed by small position errors. -1 where the plane is unknown."""
    P = np.full((3, h, w), -1.0, np.float32)
    C = -(R.T @ t)
    gh, gw = ref.shape
    for v in prange(h):
        for u in range(w):
            a, b = (u - K[1]) / K[0], (v - K[2]) / K[0]
            dz = R[0, 2] * a + R[1, 2] * b + R[2, 2]
            if dz > -1e-3:
                continue
            s = -C[2] / dz
            X = C[0] + s * (R[0, 0] * a + R[1, 0] * b + R[2, 0])
            Y = C[1] + s * (R[0, 1] * a + R[1, 1] * b + R[2, 1])
            x, y = (X - x0) / cell, (Y - y0) / cell
            i, j = int(x + 0.5), int(y + 0.5)
            if x < 0 or y < 0 or i >= gw - 1 or j >= gh - 1 or lo[j, i] < 0:
                continue
            P[0, v, u] = _bil(ref, x, y) / gain
            P[1, v, u], P[2, v, u] = lo[j, i] / gain, hi[j, i] / gain
    return P


def _classify(im, P, s):
    """1 = clearly not bare plane, 0 = positively recognised as bare plane, 2 = cannot tell.

    Similar brightness alone is not proof of background: a shaded side of the object can be
    as dark as the table. The surface pattern has to match as well."""
    p, lo, hi = P
    known = p >= 0
    diff = np.maximum(np.maximum(lo - im, im - hi), 0)
    tol = 6 + 0.05 * np.maximum(im, 0)
    fg = known & (diff > tol)
    r = max(2, int(round(3 * s)))
    k = (2 * r + 1, 2 * r + 1)
    box = lambda a: cv2.boxFilter(a.astype(np.float32), -1, k)
    kn = box(known) > 0.999
    mi, mp = box(im), box(p)
    vi, vp = np.maximum(box(im * im) - mi * mi, 0), np.maximum(box(p * p) - mp * mp, 0)
    ncc = (box(im * p) - mi * mp) / np.sqrt(vi * vp + 1e-3)
    near = np.abs(mi - mp) < 4 + 0.06 * mp
    textured = (vp > 9) & (ncc > 0.75)
    plain = (vp < 9) & (vi < 12) & (mp > 90)              # smooth bright paper
    sure = kn & near & (textured | plain) & ~fg
    # grow back to the outline, pixel by pixel, where the match still holds
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    match = known & (diff <= 0.6 * tol)
    match = cv2.morphologyEx(match.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    bg = (cv2.dilate(sure.astype(np.uint8), el) > 0) & match
    return fg, bg


@njit(cache=True, parallel=True, fastmath=True)
def _vote(nx, ny, nz, org, vox, masks, Ks, Rs, ts):
    """Per voxel: views that see it, and views in which it falls on the object."""
    seen = np.zeros((nz, ny, nx), np.int16)
    hit = np.zeros((nz, ny, nx), np.int16)
    n, h, w = masks.shape
    for k in prange(nz):
        for j in range(ny):
            for i in range(nx):
                X, Y, Z = org[0] + i * vox, org[1] + j * vox, org[2] + k * vox
                for q in range(n):
                    R, t, K = Rs[q], ts[q], Ks[q]
                    c = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
                    if c < 1:
                        continue
                    u = K[0] * (R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + t[0]) / c + K[1]
                    v = K[0] * (R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + t[1]) / c + K[2]
                    iu, iv = int(u + 0.5), int(v + 0.5)
                    if 0 <= iu < w and 0 <= iv < h:
                        m = masks[q, iv, iu]
                        if m != 2:
                            seen[k, j, i] += 1
                            hit[k, j, i] += m == 1
    return seen, hit


@dataclass
class Region:
    lo: np.ndarray
    hi: np.ndarray
    hull: np.ndarray          # bool voxels
    org: np.ndarray
    vox: float
    seen: np.ndarray
    hit: np.ndarray
    ground: dict | None = None      # learned picture of the bare sheet and table
    covered: np.ndarray | None = None


def _silhouettes(views, gr):
    for k, v in enumerate(views):
        hh, ww = v.img.shape
        s = max(hh, ww) / 1600
        pred = _predict_plane(hh, ww, v.K, v.R, v.t, gr["ref"], gr["lo"], gr["hi"], gr["x0"], gr["y0"], gr["cell"],
                              gr["gains"][k])
        fg, bg = _classify(v.img, pred, s)
        r1, r2 = max(1, int(round(1.5 * s))), max(2, int(round(5 * s)))
        el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, el(r1))
        cl = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, el(r2)) & ~bg.astype(np.uint8) & 1
        cnt, _ = cv2.findContours(cl, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fill = np.zeros_like(cl)
        cv2.drawContours(fill, [c for c in cnt if cv2.contourArea(c) > 60 * s * s], -1, 1, -1)
        v.mask = np.where(fill > 0, 1, np.where(bg, 0, 2)).astype(np.uint8)
        v.raw = np.where(bg, 0, np.where(cl > 0, 1, 2)).astype(np.uint8)


def forget_ground_under(views, region, P):
    """Second look at the silhouettes once the rough shape is known.

    Right at the base the object's own walls look like part of the table (they barely move
    between photos), so ground directly beneath the object must not count as background."""
    gr = region.ground
    h, w = gr["ref"].shape
    cov = np.zeros((h, w), np.uint8)
    hi = P[P[:, 2] > 0.8]
    i = np.round((hi[:, 0] - gr["x0"]) / gr["cell"]).astype(int)
    j = np.round((hi[:, 1] - gr["y0"]) / gr["cell"]).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < w) & (j < h)
    cov[j[ok], i[ok]] = 1
    r = int(np.ceil(1.5 / gr["cell"]))
    cov = cv2.morphologyEx(cov, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    region.covered = cov > 0
    out = cv2.dilate(cov, np.ones((3, 3), np.uint8)) > 0
    g2 = dict(gr, lo=np.where(out, -1, gr["lo"]).astype(np.float32))
    _silhouettes(views, g2)


def masks(views, sheet, sparse, log=print, zmax=260.0, margin=45.0):
    """Silhouettes and a rough hull. `sparse` are tracked 3D points from the solve."""
    cell = 0.7
    w, h = sheet
    xs = np.arange(-w / 2 - margin, w / 2 + margin, cell)
    ys = np.arange(-h / 2 - margin, h / 2 + margin, cell)
    X, Y = np.meshgrid(xs, ys)
    on_sheet = (np.abs(X) < w / 2 - 1.5) & (np.abs(Y) < h / 2 - 1.5)
    vals = np.stack([_sample_plane(cv2.GaussianBlur(v.img, (0, 0), 0.8), v.K, v.R, v.t, xs, ys, 0.0) for v in views])
    # equalise exposure on the paper itself
    gains = np.ones(len(views))
    for _ in range(2):
        ref, share = _plane_mosaic(np.where(vals < 0, -1, vals * gains[:, None, None]).astype(np.float32), 7.0)
        for k in range(len(views)):
            ok = on_sheet & (vals[k] > 25) & (ref > 25) & (share > 0.5)
            if ok.sum() > 500:
                gains[k] = np.median(ref[ok] / vals[k][ok])
    ref, share = _plane_mosaic(np.where(vals < 0, -1, vals * gains[:, None, None]).astype(np.float32), 7.0)
    good = (ref >= 0) & (share > 0.22)
    f32 = np.where(good, ref, 0).astype(np.float32)
    ker = np.ones((3, 3), np.uint8)
    lo = cv2.erode(np.where(good, f32, 999).astype(np.float32), ker)
    hi = cv2.dilate(np.where(good, f32, -1).astype(np.float32), ker)
    lo = np.where(good, lo, -1.0).astype(np.float32)     # -1: unknown
    hi = np.where(good, hi, -1.0).astype(np.float32)
    ground = dict(ref=f32, lo=lo, hi=hi, x0=xs[0], y0=ys[0], cell=cell, gains=gains)
    _silhouettes(views, ground)
    ms = [v.mask for v in views]
    vox = 2.5
    org = np.array([-w / 2 - 20, -h / 2 - 20, 0.5])
    nx, ny, nz = int((w + 40) / vox), int((h + 40) / vox), int(zmax / vox)
    Ks, Rs, ts = np.stack([v.K for v in views]), np.stack([v.R for v in views]), np.stack([v.t for v in views])
    M = np.stack(ms)
    seen, hit = _vote(nx, ny, nz, org, vox, M, Ks, Rs, ts)
    hull = (seen >= max(4, 0.25 * len(views))) & (hit >= 0.86 * seen)
    # sparse points on the object count as evidence too (covers mask failures)
    sp = sparse[(sparse[:, 2] > 2.0) & (np.abs(sparse[:, 0]) < w / 2) & (np.abs(sparse[:, 1]) < h / 2)
                & (sparse[:, 2] < zmax)] if len(sparse) else np.zeros((0, 3))
    from scipy import ndimage as ndi
    lab, n = ndi.label(hull, np.ones((3, 3, 3)))
    if n:
        # the object: largest connected body that reaches down to the sheet
        sizes = ndi.sum(hull, lab, range(1, n + 1))
        base = np.array([(lab[:3] == k + 1).any() for k in range(n)])
        k = int(np.argmax(sizes * np.where(base, 1.0, 0.05))) + 1
        hull = lab == k
    if hull.sum() * vox ** 3 < 60 and len(sp) < 30:
        from .solve import ScanError
        raise ScanError("No object could be told apart from the sheet. If it is white, transparent or mirror-like, "
                        "dust it with dry shampoo or scan spray, or put it on the printed marker sheet.")
    pts = [np.argwhere(hull)[:, ::-1] * vox + org] if hull.any() else []
    # The hull often misses low parts (their picture barely differs from the sheet's), so
    # follow the tracked points outwards from it. Cutting the region short here would
    # silently shorten the object.
    if len(sp) >= 30:
        from scipy.spatial import cKDTree
        tree = cKDTree(sp)
        dense_enough = tree.query(sp, k=5)[0][:, -1] < 8.0
        sp = sp[dense_enough]
    if len(sp) >= 30:
        tree = cKDTree(sp)
        if hull.any():
            grown = cKDTree(pts[0]).query(sp)[0] < 6.0
        else:
            grown = np.zeros(len(sp), bool)
            grown[tree.query(np.median(sp, 0))[1]] = True
        while True:
            more = np.zeros(len(sp), bool)
            for i in tree.query_ball_point(sp[grown], 8.0):
                more[i] = True
            if (more | grown).sum() == grown.sum():
                break
            grown |= more
        if grown.sum() >= 30:
            pts.append(sp[grown])
    p = np.concatenate(pts)
    lo3, hi3 = p.min(0) - 8, p.max(0) + 8
    lo3[2] = -1.0
    return Region(lo3, hi3, hull, org, vox, seen, hit, ground)


# ---------------------------------------------------------------- PatchMatch stereo
@njit(cache=True, fastmath=True)
def _cost(ref_v, ref_w, ref_m, ref_s, dx, dy, ns, src, H, u, v):
    """1 - weighted NCC between the reference patch and one source photo."""
    h, w = src.shape
    s1 = s2 = s12 = 0.0
    for i in range(ns):
        x, y = u + dx[i], v + dy[i]
        c = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        if c <= 1e-9:
            return 2.0
        c = 1.0 / c
        a = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) * c
        b = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) * c
        if not (0 <= a < w - 1 and 0 <= b < h - 1):
            return 2.0
        ix, iy = int(a), int(b)
        fx, fy = a - ix, b - iy
        q = ((src[iy, ix] * (1 - fx) + src[iy, ix + 1] * fx) * (1 - fy)
             + (src[iy + 1, ix] * (1 - fx) + src[iy + 1, ix + 1] * fx) * fy)
        wq = ref_w[i] * q
        s1 += wq
        s2 += wq * q
        s12 += wq * ref_v[i]
    var = s2 - s1 * s1
    if var < 0.35 or ref_s < 0.35:             # flat patches carry no position information
        return 1.2
    return 1.0 - (s12 - s1 * ref_m) / np.sqrt(var * ref_s)


@njit(cache=True, parallel=True, fastmath=True)
def _patchmatch(ref, K, srcs, Ks, Rr, tr, x0, y0, roi, dmin, dmax, depth, normal, cost,
                iters, seed, topk, radius, step):
    """Red-black PatchMatch over the region of interest.
    depth/normal/cost are updated in place; Rr,tr map reference to source camera frames."""
    H, W = roi.shape
    n = len(Ks)
    f, cx, cy = K[0], K[1], K[2]
    ndx = np.array([-1, 1, 0, 0, -5, 5, 0, 0, -3, 3])
    ndy = np.array([0, 0, -1, 1, 0, 0, -5, 5, 3, -3])
    side = 2 * (radius // step) + 1
    ns = side * side
    ih, iw = ref.shape
    for it in range(-1, iters * 2):
        span = 0.5 ** (max(it, 0) // 2 + 1)
        for y in prange(H):
            np.random.seed(seed + (it + 1) * 7001 + y)
            rv, rw = np.empty(ns), np.empty(ns)
            dx, dy = np.empty(ns), np.empty(ns)
            k = 0
            for a in range(-(radius // step), radius // step + 1):
                for b in range(-(radius // step), radius // step + 1):
                    dy[k], dx[k] = a * step, b * step
                    k += 1
            cs = np.empty(n)
            Hm = np.empty((3, 3))
            for x in range(W):
                if not roi[y, x] or (it >= 0 and (x + y + it) % 2):
                    continue
                u, v = x + x0, y + y0
                if u < radius or v < radius or u >= iw - radius or v >= ih - radius:
                    continue
                c0 = ref[v, u]
                sw = sm = ss = 0.0
                for i in range(ns):
                    q = ref[v + int(dy[i]), u + int(dx[i])]
                    d = (q - c0) / 40.0
                    g = (dx[i] * dx[i] + dy[i] * dy[i]) / (2.0 * radius * radius)
                    e = np.exp(-0.5 * d * d - g)
                    rv[i], rw[i] = q, e
                    sw += e
                for i in range(ns):
                    rw[i] /= sw
                    sm += rw[i] * rv[i]
                    ss += rw[i] * rv[i] * rv[i]
                ss -= sm * sm
                rx, ry = (u - cx) / f, (v - cy) / f
                rl = np.sqrt(rx * rx + ry * ry + 1)
                nh = 1 if it < 0 else 14
                for h in range(nh):
                    if it < 0:
                        d, n0, n1, n2 = depth[y, x], normal[y, x, 0], normal[y, x, 1], normal[y, x, 2]
                    elif h < 10:
                        xx, yy = x + ndx[h], y + ndy[h]
                        if xx < 0 or yy < 0 or xx >= W or yy >= H or not roi[yy, xx]:
                            continue
                        n0, n1, n2 = normal[yy, xx, 0], normal[yy, xx, 1], normal[yy, xx, 2]
                        qx, qy = (xx + x0 - cx) / f, (yy + y0 - cy) / f
                        den = n0 * rx + n1 * ry + n2
                        if abs(den) < 1e-6:
                            continue
                        d = depth[yy, xx] * (n0 * qx + n1 * qy + n2) / den
                    else:
                        d, n0, n1, n2 = depth[y, x], normal[y, x, 0], normal[y, x, 1], normal[y, x, 2]
                        if h != 11:
                            if h == 13:
                                d = dmin + np.random.random() * (dmax - dmin)
                            else:
                                d += (np.random.random() * 2 - 1) * span * 0.12 * (dmax - dmin)
                        if h != 10:
                            a = 1.0 if h == 13 else span
                            n0 += np.random.normal() * a
                            n1 += np.random.normal() * a
                            n2 += np.random.normal() * a
                            l = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-12
                            n0 /= l; n1 /= l; n2 /= l
                    if d < dmin or d > dmax:
                        continue
                    fr = (n0 * rx + n1 * ry + n2) / rl
                    if fr > -0.12:                     # must face the camera
                        continue
                    pd = d * (n0 * rx + n1 * ry + n2)      # plane: n.X = pd
                    for s in range(n):
                        # homography K_s (R + t n^T / pd) K_r^-1
                        ks = Ks[s]
                        for r in range(3):
                            tt = tr[s, r] / pd
                            m0 = Rr[s, r, 0] + tt * n0
                            m1 = Rr[s, r, 1] + tt * n1
                            m2 = Rr[s, r, 2] + tt * n2
                            Hm[r, 0], Hm[r, 1] = m0 / f, m1 / f
                            Hm[r, 2] = m2 - m0 * cx / f - m1 * cy / f
                        for r in range(3):
                            Hm[0, r] = ks[0] * Hm[0, r] + ks[1] * Hm[2, r]
                            Hm[1, r] = ks[0] * Hm[1, r] + ks[2] * Hm[2, r]
                        cs[s] = _cost(rv, rw, sm, ss, dx, dy, ns, srcs[s], Hm, u, v)
                    # average of the best few photos: the others may be blocked
                    tot = 0.0
                    for a in range(topk):
                        bi = a
                        for b in range(a + 1, n):
                            if cs[b] < cs[bi]:
                                bi = b
                        cs[a], cs[bi] = cs[bi], cs[a]
                        tot += cs[a]
                    tot /= topk
                    if it < 0 or tot < cost[y, x]:
                        cost[y, x] = tot
                        depth[y, x] = d
                        normal[y, x, 0], normal[y, x, 1], normal[y, x, 2] = n0, n1, n2


def pick_sources(views, i, center, count=6):
    a = camera_center(views[i].R, views[i].t) - center
    a /= np.linalg.norm(a)
    sc = []
    for j, v in enumerate(views):
        if j == i:
            continue
        b = camera_center(v.R, v.t) - center
        b /= np.linalg.norm(b)
        th = np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
        if 3 < th < 50:
            s = np.exp(-((th - 16) / (8 if th < 16 else 13)) ** 2)
            sc.append((s, j, b))
    sc.sort(key=lambda s: -s[0])
    # prefer sources spread around the reference rather than all on one side
    out, dirs = [], []
    while sc and len(out) < count:
        best = max(range(len(sc)), key=lambda k: sc[k][0] * (1 - 0.5 * max(
            [max(0.0, float((sc[k][2] - a) @ (d - a) / (np.linalg.norm(sc[k][2] - a) * np.linalg.norm(d - a) + 1e-9)))
             for d in dirs], default=0.0)))
        s, j, b = sc.pop(best)
        out.append(j)
        dirs.append(b)
    return out


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def roi_of(view, region, use_mask=True):
    """Pixels worth measuring in this view."""
    h, w = view.img.shape
    P = _corners(region.lo, region.hi)
    Xc = P @ view.R.T + view.t
    uv = Xc[:, :2] / Xc[:, 2:] * view.K[0] + view.K[1:]
    hullpts = cv2.convexHull(uv.astype(np.float32))
    m = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(m, np.round(hullpts).astype(np.int32), 1)
    if use_mask and view.mask is not None:
        r = max(3, int(max(h, w) / 250))
        want = (view.mask == 1).astype(np.uint8)
        if region.hull.any():
            # undecided pixels are worth a look only where the rough hull says the object is
            V = np.argwhere(region.hull)[:, ::-1] * region.vox + region.org
            Xv = V @ view.R.T + view.t
            q = np.round(Xv[:, :2] / Xv[:, 2:] * view.K[0] + view.K[1:]).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)
            near = np.zeros((h, w), np.uint8)
            near[q[ok, 1], q[ok, 0]] = 1
            k = 2 * int(2.0 * region.vox * view.K[0] / np.median(Xv[:, 2])) + 3
            want |= cv2.dilate(near, np.ones((k, k), np.uint8)) & (view.mask != 0)
        m &= cv2.dilate(want, np.ones((2 * r + 1,) * 2, np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return x0, y0, m[y0:y1, x0:x1].astype(np.bool_), max(Xc[:, 2].min(), 20.0), Xc[:, 2].max()


def _downsample(v: View):
    im = cv2.resize(cv2.GaussianBlur(v.img, (0, 0), 0.9), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)
    k = np.array([v.K[0] * 0.5, (v.K[1] + 0.5) * 0.5 - 0.5, (v.K[2] + 0.5) * 0.5 - 0.5])
    return View(im, k, v.R, v.t, None if v.mask is None else v.mask[::2, ::2][:im.shape[0], :im.shape[1]])


def depth_maps(views, region, log=print, progress=None):
    """PatchMatch for every view, coarse then fine. Returns per-view (depth, normal_cam, cost) crops."""
    center = (region.lo + region.hi) / 2
    small = [_downsample(v) for v in views]
    out = []
    for i in range(len(views)):
        src = pick_sources(views, i, center)
        if len(src) < 2:
            out.append(None)
            continue
        prev = None
        for lvl, vs in enumerate((small, views)):
            v = vs[i]
            roi = roi_of(v, region)
            if roi is None:
                prev = None
                break
            x0, y0, m, dn, df = roi
            H, W = m.shape
            rng = np.random.default_rng(i * 10 + lvl)
            if prev is None:
                D = rng.uniform(dn, df, (H, W))
                N = rng.normal(size=(H, W, 3)) * 0.6
                N[..., 2] = -np.abs(N[..., 2]) - 0.6
                N /= np.linalg.norm(N, axis=2, keepdims=True)
            else:
                pd, pn, px, py = prev
                yy, xx = np.mgrid[0:H, 0:W]
                a = np.clip(((xx + x0 + 0.5) / 2 - 0.5 - px + 0.5).astype(int), 0, pd.shape[1] - 1)
                b = np.clip(((yy + y0 + 0.5) / 2 - 0.5 - py + 0.5).astype(int), 0, pd.shape[0] - 1)
                D, N = pd[b, a].copy(), pn[b, a].copy()
            C = np.full((H, W), 2.0)
            srcs = np.stack([vs[j].img for j in src])
            Ks = np.stack([vs[j].K for j in src])
            Rr = np.stack([vs[j].R @ v.R.T for j in src])
            tr = np.stack([vs[j].t - vs[j].R @ v.R.T @ v.t for j in src])
            _patchmatch(v.img, v.K, srcs, Ks, Rr, tr, x0, y0, m, dn, df, D, N, C,
                        4 if lvl == 0 else 3, i * 131 + lvl, min(3, len(src)), 5, 2)
            D[~m] = 0
            prev = (D, N, x0, y0)
        if prev is None:
            out.append(None)
            continue
        out.append(dict(depth=D.astype(np.float32), normal=N.astype(np.float32), cost=C.astype(np.float32),
                        x0=int(x0), y0=int(y0), src=src))
        if progress:
            progress((i + 1) / len(views))
    return out


# ---------------------------------------------------------------- fusion
def _full(dm, shape):
    D = np.zeros(shape, np.float32)
    N = np.zeros((*shape, 3), np.float32)
    if dm is not None:
        h, w = dm["depth"].shape
        ok = dm["cost"] < 0.55
        D[dm["y0"]:dm["y0"] + h, dm["x0"]:dm["x0"] + w] = np.where(ok, dm["depth"], 0)
        N[dm["y0"]:dm["y0"] + h, dm["x0"]:dm["x0"] + w] = dm["normal"]
    return D, N


@njit(cache=True, parallel=True, fastmath=True)
def _fuse_view(i, D, N, Ks, Rs, ts, cand, used, px_tol, rel_tol, cos_tol, min_views):
    _, H, W = D.shape
    P = np.zeros((H, W, 7), np.float32)           # x y z nx ny nz count
    R, t, K = Rs[i], ts[i], Ks[i]
    for v in prange(H):
        for u in range(W):
            d = D[i, v, u]
            if d <= 0 or used[i, v, u]:
                continue
            a, b = (u - K[1]) / K[0] * d - t[0], (v - K[2]) / K[0] * d - t[1]
            c = d - t[2]
            X = R[0, 0] * a + R[1, 0] * b + R[2, 0] * c
            Y = R[0, 1] * a + R[1, 1] * b + R[2, 1] * c
            Z = R[0, 2] * a + R[1, 2] * b + R[2, 2] * c
            q0, q1, q2 = N[i, v, u, 0], N[i, v, u, 1], N[i, v, u, 2]
            n0 = R[0, 0] * q0 + R[1, 0] * q1 + R[2, 0] * q2
            n1 = R[0, 1] * q0 + R[1, 1] * q1 + R[2, 1] * q2
            n2 = R[0, 2] * q0 + R[1, 2] * q1 + R[2, 2] * q2
            sx, sy, sz, s0, s1, s2, cnt = X, Y, Z, n0, n1, n2, 1
            for j in cand:
                Rj, tj, Kj = Rs[j], ts[j], Ks[j]
                zc = Rj[2, 0] * X + Rj[2, 1] * Y + Rj[2, 2] * Z + tj[2]
                if zc <= 1:
                    continue
                uj = Kj[0] * (Rj[0, 0] * X + Rj[0, 1] * Y + Rj[0, 2] * Z + tj[0]) / zc + Kj[1]
                vj = Kj[0] * (Rj[1, 0] * X + Rj[1, 1] * Y + Rj[1, 2] * Z + tj[1]) / zc + Kj[2]
                iu, iv = int(uj + 0.5), int(vj + 0.5)
                if iu < 0 or iv < 0 or iu >= W or iv >= H:
                    continue
                dj = D[j, iv, iu]
                if dj <= 0 or abs(dj - zc) > rel_tol * zc:
                    continue
                a, b, c = (iu - Kj[1]) / Kj[0] * dj - tj[0], (iv - Kj[2]) / Kj[0] * dj - tj[1], dj - tj[2]
                Xj = Rj[0, 0] * a + Rj[1, 0] * b + Rj[2, 0] * c
                Yj = Rj[0, 1] * a + Rj[1, 1] * b + Rj[2, 1] * c
                Zj = Rj[0, 2] * a + Rj[1, 2] * b + Rj[2, 2] * c
                zb = R[2, 0] * Xj + R[2, 1] * Yj + R[2, 2] * Zj + t[2]
                ub = K[0] * (R[0, 0] * Xj + R[0, 1] * Yj + R[0, 2] * Zj + t[0]) / zb + K[1]
                vb = K[0] * (R[1, 0] * Xj + R[1, 1] * Yj + R[1, 2] * Zj + t[1]) / zb + K[2]
                if (ub - u) ** 2 + (vb - v) ** 2 > px_tol * px_tol:
                    continue
                q0, q1, q2 = N[j, iv, iu, 0], N[j, iv, iu, 1], N[j, iv, iu, 2]
                m0 = Rj[0, 0] * q0 + Rj[1, 0] * q1 + Rj[2, 0] * q2
                m1 = Rj[0, 1] * q0 + Rj[1, 1] * q1 + Rj[2, 1] * q2
                m2 = Rj[0, 2] * q0 + Rj[1, 2] * q1 + Rj[2, 2] * q2
                if m0 * n0 + m1 * n1 + m2 * n2 < cos_tol:
                    continue
                sx += Xj; sy += Yj; sz += Zj; s0 += m0; s1 += m1; s2 += m2
                cnt += 1
                used[j, iv, iu] = True
            if cnt >= min_views:
                l = np.sqrt(s0 * s0 + s1 * s1 + s2 * s2) + 1e-12
                P[v, u, 0], P[v, u, 1], P[v, u, 2] = sx / cnt, sy / cnt, sz / cnt
                P[v, u, 3], P[v, u, 4], P[v, u, 5], P[v, u, 6] = s0 / l, s1 / l, s2 / l, cnt
    return P


def fuse(views, maps, region, min_views=3):
    shape = views[0].img.shape
    hmax, wmax = max(v.img.shape[0] for v in views), max(v.img.shape[1] for v in views)
    n = len(views)
    D = np.zeros((n, hmax, wmax), np.float32)
    N = np.zeros((n, hmax, wmax, 3), np.float32)
    for i, (v, m) in enumerate(zip(views, maps)):
        h, w = v.img.shape
        D[i, :h, :w], N[i, :h, :w] = _full(m, (h, w))
    Ks, Rs, ts = np.stack([v.K for v in views]), np.stack([v.R for v in views]), np.stack([v.t for v in views])
    used = np.zeros(D.shape, np.bool_)
    center = (region.lo + region.hi) / 2
    dirs = np.array([camera_center(v.R, v.t) - center for v in views])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out = []
    for i in range(n):
        if maps[i] is None:
            continue
        ang = np.degrees(np.arccos(np.clip(dirs @ dirs[i], -1, 1)))
        cand = np.array([j for j in np.argsort(ang) if j != i and ang[j] < 55 and maps[j] is not None][:14], np.int64)
        if len(cand) < min_views - 1:
            continue
        P = _fuse_view(i, D, N, Ks, Rs, ts, cand, used, 1.2, 0.006, 0.8, min_views)
        P = P[P[..., 6] > 0]
        out.append(P)
    P = np.concatenate(out) if out else np.zeros((0, 7), np.float32)
    ok = ((P[:, :3] > region.lo) & (P[:, :3] < region.hi)).all(1)
    return P[ok].astype(np.float64), D


@njit(cache=True, parallel=True)
def _outside(P, masks, Ks, Rs, ts):
    """Per point: in how many photos it is seen, and in how many it lands on bare background."""
    out = np.zeros((len(P), 2), np.int32)
    n, h, w = masks.shape
    for i in prange(len(P)):
        for q in range(n):
            R, t, K = Rs[q], ts[q], Ks[q]
            c = R[2, 0] * P[i, 0] + R[2, 1] * P[i, 1] + R[2, 2] * P[i, 2] + t[2]
            if c < 1:
                continue
            u = K[0] * (R[0, 0] * P[i, 0] + R[0, 1] * P[i, 1] + R[0, 2] * P[i, 2] + t[0]) / c + K[1]
            v = K[0] * (R[1, 0] * P[i, 0] + R[1, 1] * P[i, 1] + R[1, 2] * P[i, 2] + t[1]) / c + K[2]
            iu, iv = int(u + 0.5), int(v + 0.5)
            if 0 <= iu < w and 0 <= iv < h and masks[q, iv, iu] != 2:
                out[i, 0] += 1
                out[i, 1] += masks[q, iv, iu] == 0
    return out


def carve(P, views):
    """Remove points that would stick out past the object's outline in several photos.

    Stereo matching smears surfaces a little beyond their edges, and that would make
    every overall dimension too large. Nothing real can appear in front of bare sheet."""
    M = np.stack([v.raw for v in views])
    k = _outside(P[:, :3], M, np.stack([v.K for v in views]), np.stack([v.R for v in views]),
                 np.stack([v.t for v in views]))
    return k[:, 1] < np.maximum(3, 0.08 * len(views))


def thin(P, cell):
    """One point per cell: the one confirmed by most photos."""
    k = np.floor(P[:, :3] / cell).astype(np.int64)
    order = np.lexsort((-P[:, 6], k[:, 2], k[:, 1], k[:, 0]))
    k = k[order]
    first = np.ones(len(k), bool)
    first[1:] = (np.diff(k, axis=0) != 0).any(1)
    return P[order[first]]


# ---------------------------------------------------------------- full-resolution refinement
@njit(cache=True, fastmath=True)
def _cubic(im, lut, x, y):
    ix, iy = int(x), int(y)
    if ix < 1 or iy < 1 or ix >= im.shape[1] - 2 or iy >= im.shape[0] - 2:
        return -1.0
    fx, fy = x - ix, y - iy
    r = 0.0
    wx0 = ((-0.5 * fx + 1.0) * fx - 0.5) * fx
    wx1 = (1.5 * fx - 2.5) * fx * fx + 1
    wx2 = ((-1.5 * fx + 2.0) * fx + 0.5) * fx
    wx3 = (0.5 * fx - 0.5) * fx * fx
    for j in range(4):
        if j == 0: wy = ((-0.5 * fy + 1.0) * fy - 0.5) * fy
        elif j == 1: wy = (1.5 * fy - 2.5) * fy * fy + 1
        elif j == 2: wy = ((-1.5 * fy + 2.0) * fy + 0.5) * fy
        else: wy = (0.5 * fy - 0.5) * fy * fy
        q = iy - 1 + j
        r += wy * (wx0 * im[q, ix - 1] + wx1 * im[q, ix] + wx2 * im[q, ix + 1] + wx3 * im[q, ix + 2])
    return r


@njit(cache=True, fastmath=True)
def _patch(im, lut, R, t, it, X, u, v, n, th, kv, half, sp, out):
    """Normalised patch of one photo on the tilted surface element; False if off the picture."""
    k = 0
    m = s = 0.0
    for a in range(-half, half + 1):
        for b in range(-half, half + 1):
            A, B = a * sp, b * sp
            h = th[0] + th[1] * A + th[2] * B + 0.5 * (kv[0] * A * A + 2 * kv[1] * A * B + kv[2] * B * B)
            x, y = project1(R, t, it, X[0] + A * u[0] + B * v[0] + h * n[0],
                            X[1] + A * u[1] + B * v[1] + h * n[1], X[2] + A * u[2] + B * v[2] + h * n[2])
            q = _cubic(im, lut, x, y)
            if q < 0:
                return 0.0
            out[k] = q
            m += q
            s += q * q
            k += 1
    m /= k
    s = np.sqrt(max(s / k - m * m, 0.0))
    if s < 0.6:
        return 0.0
    for i in range(k):
        out[i] = (out[i] - m) / s
    return s


@njit(cache=True, fastmath=True)
def _frame(n, u, v):
    """Two directions along the surface, at right angles to n and to each other."""
    if abs(n[0]) < 0.7:
        u[0], u[1], u[2] = 0.0, n[2], -n[1]             # n x (1, 0, 0)
    else:
        u[0], u[1], u[2] = -n[2], 0.0, n[0]             # n x (0, 1, 0)
    l = np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
    u[0] /= l; u[1] /= l; u[2] /= l
    v[0], v[1], v[2] = n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]


@njit(cache=True, parallel=True, fastmath=True)
def _refine(P, curv, imgs, shapes, lut, Rs, ts, its, Cs, D, Ks, Rv, tv, half, sp, max_views, iters, sigma_noise, min_cos):
    """Move each point along its normal (and tilt it) until all photos agree best."""
    M, nv = len(P), len(Rs)
    out = np.zeros((M, 10))         # x y z nx ny nz sigma score views centre-misfit
    np_ = (2 * half + 1) ** 2
    for p in prange(M):
        X = P[p, :3].copy()
        n = P[p, 3:6].copy()
        n /= np.sqrt((n * n).sum()) + 1e-12
        # photos that see this spot, picked all the way round it: photos taken from similar
        # directions agree with each other even when the depth is slightly off
        sc = np.zeros(nv)
        az = np.zeros(nv)
        u, v = np.empty(3), np.empty(3)
        _frame(n, u, v)
        for j in range(nv):
            d = Cs[j] - X
            l = np.sqrt((d * d).sum())
            c = (d * n).sum() / l
            if c < min_cos:
                continue
            az[j] = np.arctan2((d * v).sum(), (d * u).sum())
            K = Ks[j]
            zc = Rv[j, 2, 0] * X[0] + Rv[j, 2, 1] * X[1] + Rv[j, 2, 2] * X[2] + tv[j, 2]
            uu = K[0] * (Rv[j, 0, 0] * X[0] + Rv[j, 0, 1] * X[1] + Rv[j, 0, 2] * X[2] + tv[j, 0]) / zc + K[1]
            vv = K[0] * (Rv[j, 1, 0] * X[0] + Rv[j, 1, 1] * X[1] + Rv[j, 1, 2] * X[2] + tv[j, 1]) / zc + K[2]
            iu, iv = int(uu + 0.5), int(vv + 0.5)
            if iu < 0 or iv < 0 or iu >= D.shape[2] or iv >= D.shape[1]:
                continue
            dj = D[j, iv, iu]
            if dj > 0 and abs(dj - zc) < 0.006 * zc:
                sc[j] = c
        elig = np.nonzero(sc > 0)[0]
        if len(elig) < 3:
            continue
        elig = elig[np.argsort(az[elig])]
        m = min(len(elig), max_views)
        idx = np.empty(m, np.int64)
        for q in range(m):
            idx[q] = elig[int((q + 0.5) * len(elig) / m)]
        th = np.zeros(3)
        patches = np.empty((m, np_)); grads = np.empty((m, 3, np_))
        tmp1, tmp0 = np.empty(np_), np.empty(np_)
        steps = np.empty(3)
        steps[0], steps[1], steps[2] = 0.25 * sp, 0.06, 0.06
        good = np.ones(m, np.bool_)
        A = np.zeros((3, 3))
        sse, cnt, ok, contrast = 0.0, 0, False, 0.0
        for it in range(iters):
            contrast = 0.0
            for q in range(m):
                if not good[q]:
                    continue
                j = idx[q]
                im = imgs[j][:shapes[j, 0], :shapes[j, 1]]
                s = _patch(im, lut, Rs[j], ts[j], its[j], X, u, v, n, th, curv[p], half, sp, patches[q])
                if s == 0:
                    good[q] = False
                    continue
                contrast += s
                for c in range(3):
                    o = th[c]
                    th[c] = o + steps[c]
                    s1 = _patch(im, lut, Rs[j], ts[j], its[j], X, u, v, n, th, curv[p], half, sp, tmp1)
                    th[c] = o - steps[c]
                    s0 = _patch(im, lut, Rs[j], ts[j], its[j], X, u, v, n, th, curv[p], half, sp, tmp0)
                    th[c] = o
                    if s1 == 0 or s0 == 0:
                        good[q] = False
                        break
                    for i in range(np_):
                        grads[q, c, i] = (tmp1[i] - tmp0[i]) / (2 * steps[c])
            g = good.sum()
            if g < 3:
                break
            contrast /= g
            A[:] = 0
            b = np.zeros(3)
            sse, cnt = 0.0, 0
            for i in range(np_):
                mu = 0.0
                mg = np.zeros(3)
                for q in range(m):
                    if good[q]:
                        mu += patches[q, i]
                        for c in range(3):
                            mg[c] += grads[q, c, i]
                mu /= g
                mg /= g
                for q in range(m):
                    if not good[q]:
                        continue
                    r = patches[q, i] - mu
                    w = 1 / (1 + (r / 0.7) ** 2)
                    sse += w * r * r
                    cnt += 1
                    for c in range(3):
                        gc = grads[q, c, i] - mg[c]
                        b[c] += w * gc * r
                        for d in range(3):
                            A[c, d] += w * gc * (grads[q, d, i] - mg[d])
            A[0, 0] += 1e-6
            # weak prior against tilting on texture that cannot support it
            A[1, 1] += 25.0; A[2, 2] += 25.0
            b[1] += 25.0 * th[1]; b[2] += 25.0 * th[2]
            d = -np.linalg.solve(A, b)
            if it == 0:                       # a photo that disagrees with the rest is dropped once
                for q in range(m):
                    if good[q]:
                        e = 0.0
                        for i in range(np_):
                            mu = 0.0
                            for q2 in range(m):
                                if good[q2] and q2 != q:
                                    mu += patches[q2, i]
                            mu /= max(g - 1, 1)
                            e += patches[q, i] * mu
                        if e / np_ < 0.35 and g > 3:
                            good[q] = False
                            g -= 1
            lim = 1.5 * sp
            th[0] += min(max(d[0], -lim), lim)
            th[1] += min(max(d[1], -0.2), 0.2)
            th[2] += min(max(d[2], -0.2), 0.2)
            if abs(th[0]) > 8 * sp:
                break
            ok = True
            if abs(d[0]) < 0.012 * sp and it > 0:
                break
        g = good.sum()
        if not ok or g < 3 or abs(th[0]) > 8 * sp:
            continue
        # the middle of the patch must agree on its own: at a silhouette the rim of the patch
        # can match perfectly while the point itself hangs in the air
        ce, cn = 0.0, 0
        for a in range(half - 1, half + 2):
            for b2 in range(half - 1, half + 2):
                i = a * (2 * half + 1) + b2
                mu = 0.0
                for q in range(m):
                    if good[q]:
                        mu += patches[q, i]
                mu /= g
                for q in range(m):
                    if good[q]:
                        ce += (patches[q, i] - mu) ** 2
                        cn += 1
        ce = np.sqrt(ce / max(cn - 9, 1))
        var = sse / max(cnt - 3 - np_, 1)
        Ai = np.linalg.inv(A)
        sig = np.sqrt(max(var, (sigma_noise / contrast) ** 2) * max(Ai[0, 0], 0.0))
        score = 1 - 0.5 * sse / max(cnt, 1) * g / max(g - 1, 1)
        nn = n - th[1] * u - th[2] * v
        nn /= np.sqrt((nn * nn).sum())
        out[p, :3] = X + th[0] * n
        out[p, 3:6] = nn
        out[p, 6], out[p, 7], out[p, 8], out[p, 9] = sig, score, g, ce
    return out


def curvature(P, radius, k=96):
    """Local bending of the surface at each point, in the same (u, v) frame _refine uses.

    A flat patch laid on a round surface settles slightly inside it (0.04 mm on a 60 mm
    can). Bending the patch to match removes that error."""
    from scipy.spatial import cKDTree
    X, n = P[:, :3], P[:, 3:6] / (np.linalg.norm(P[:, 3:6], axis=1, keepdims=True) + 1e-12)
    a = np.where(np.abs(n[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = np.cross(n, a)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    out = np.zeros((len(P), 3))
    if len(P) < k + 1:
        return out
    tree = cKDTree(X)
    for s in range(0, len(P), 20000):
        i = slice(s, s + 20000)
        d, j = tree.query(X[i], k=k, workers=-1)
        D = X[j] - X[i, None]
        x, y, z = ((D * f[i, None]).sum(2) / radius for f in (u, v, n))
        w = np.exp(-2 * (d / radius) ** 2) * np.clip(((n[j] * n[i, None]).sum(2) - 0.8) / 0.2, 0, 1) * (np.abs(z) < 0.35)
        A = np.stack([np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y], 2)
        M = np.einsum("nki,nk,nkj->nij", A, w, A)
        M[:, range(6), range(6)] += np.array([1e-3, 1e-3, 1e-3, 0.004, 0.004, 0.004])
        c = np.linalg.solve(M, np.einsum("nki,nk,nk->ni", A, w, z)[..., None])[..., 0]
        c = c[:, 3:] / radius
        big = np.abs(c).max(1)
        out[i] = np.where((big < 0.25)[:, None], c, 0)      # tighter than 4 mm radius: an edge, not a curve
    return out


def _stack(sol):
    ph = sol.photos
    hm, wm = max(p.green.shape[0] for p in ph), max(p.green.shape[1] for p in ph)
    imgs = np.zeros((len(ph), hm, wm), np.uint8)
    shapes = np.array([p.green.shape for p in ph])
    for i, p in enumerate(ph):
        imgs[i, :shapes[i, 0], :shapes[i, 1]] = p.green
    pose = [sol.pose(i) for i in range(len(ph))]
    Rs, ts = np.stack([p[0] for p in pose]), np.stack([p[1] for p in pose])
    return imgs, shapes, Rs, ts, np.stack([sol.intr(i) for i in range(len(ph))]), np.stack([camera_center(R, t) for R, t in pose])


def refine(P, sol, views, D, gsd, max_views=16, half=6, min_cos=0.3, curved=False):
    """Returns points with columns x y z nx ny nz sigma score views, failures removed.

    `views` and `D` only decide which photos see a point; the measuring itself uses `sol`.
    Set `curved` once P is good enough to tell how the surface bends."""
    imgs, shapes, Rs, ts, its, Cs = _stack(sol)
    Ks, Rv, tv = (np.stack([getattr(v, k) for v in views]) for k in ("K", "R", "t"))
    sp = 1.15 * gsd
    curv = curvature(P, half * sp * 1.4) if curved else np.zeros((len(P), 3))
    Q = _refine(P, curv, imgs, shapes, SRGB_LUT, Rs, ts, its, Cs, D, Ks, Rv, tv, half, sp, max_views, 8, 2.0, min_cos)
    return Q[(Q[:, 8] >= 3) & (Q[:, 7] > 0.5)]


@njit(cache=True, fastmath=True)
def _patch_at(im, lut, R, t, it, X, u, v, n, kv, half, sp, du, dv, out):
    """Like _patch, but shifted by (du, dv) pixels in the photo."""
    k = 0
    m = s = 0.0
    for a in range(-half, half + 1):
        for b in range(-half, half + 1):
            A, B = a * sp, b * sp
            h = 0.5 * (kv[0] * A * A + 2 * kv[1] * A * B + kv[2] * B * B)
            x, y = project1(R, t, it, X[0] + A * u[0] + B * v[0] + h * n[0],
                            X[1] + A * u[1] + B * v[1] + h * n[1], X[2] + A * u[2] + B * v[2] + h * n[2])
            q = _cubic(im, lut, x + du, y + dv)
            if q < 0:
                return 0.0
            out[k] = q
            m += q
            s += q * q
            k += 1
    m /= k
    s = np.sqrt(max(s / k - m * m, 0.0))
    if s < 1.5:
        return 0.0
    for i in range(k):
        out[i] = (out[i] - m) / s
    return s


@njit(cache=True, parallel=True, fastmath=True)
def _align(P, curv, onobj, imgs, shapes, lut, Rs, ts, its, Cs, D, Ks, Rv, tv, half, sp, min_cos, iters):
    """For each surface patch and photo: where in the photo the patch really is.
    Returns u, v, accuracy in pixels (0 = not seen)."""
    M, nv = len(P), len(Rs)
    out = np.zeros((M, nv, 3))
    npx = (2 * half + 1) ** 2
    for p in prange(M):
        X = P[p, :3].copy()
        n = P[p, 3:6] / np.sqrt((P[p, 3:6] ** 2).sum())
        u, v = np.empty(3), np.empty(3)
        _frame(n, u, v)
        idx = np.empty(nv, np.int64)
        m = 0
        for j in range(nv):
            d = Cs[j] - X
            if (d * n).sum() / np.sqrt((d * d).sum()) < min_cos:
                continue
            K = Ks[j]
            zc = Rv[j, 2, 0] * X[0] + Rv[j, 2, 1] * X[1] + Rv[j, 2, 2] * X[2] + tv[j, 2]
            iu = int(K[0] * (Rv[j, 0, 0] * X[0] + Rv[j, 0, 1] * X[1] + Rv[j, 0, 2] * X[2] + tv[j, 0]) / zc + K[1] + 0.5)
            iv = int(K[0] * (Rv[j, 1, 0] * X[0] + Rv[j, 1, 1] * X[1] + Rv[j, 1, 2] * X[2] + tv[j, 1]) / zc + K[2] + 0.5)
            if iu < 0 or iv < 0 or iu >= D.shape[2] or iv >= D.shape[1]:
                continue
            dj = D[j, iv, iu]
            if onobj[p] and not (dj > 0 and abs(dj - zc) < 0.006 * zc):
                continue
            if not onobj[p] and dj > 0 and dj < zc * 0.994:      # hidden behind the object
                continue
            idx[m] = j
            m += 1
        if m < 4:
            continue
        S = np.zeros((m, 2))
        T = np.empty((m, npx))
        Gx, Gy = np.empty(npx), np.empty(npx)
        t1, t0 = np.empty(npx), np.empty(npx)
        good = np.ones(m, np.bool_)
        acc = np.zeros(m)
        h = 0.4
        for it in range(iters):
            mu = np.zeros(npx)
            g = 0
            for q in range(m):
                if good[q]:
                    j = idx[q]
                    im = imgs[j][:shapes[j, 0], :shapes[j, 1]]
                    if _patch_at(im, lut, Rs[j], ts[j], its[j], X, u, v, n, curv[p], half, sp, S[q, 0], S[q, 1], T[q]) == 0:
                        good[q] = False
                        continue
                    mu += T[q]
                    g += 1
            if g < 4:
                break
            for q in range(m):
                if not good[q]:
                    continue
                j = idx[q]
                im = imgs[j][:shapes[j, 0], :shapes[j, 1]]
                f = True
                for c in range(2):
                    dx, dy = (h, 0.0) if c == 0 else (0.0, h)
                    s1 = _patch_at(im, lut, Rs[j], ts[j], its[j], X, u, v, n, curv[p], half, sp, S[q, 0] + dx, S[q, 1] + dy, t1)
                    s0 = _patch_at(im, lut, Rs[j], ts[j], its[j], X, u, v, n, curv[p], half, sp, S[q, 0] - dx, S[q, 1] - dy, t0)
                    if s1 == 0 or s0 == 0:
                        f = False
                        break
                    for i in range(npx):
                        if c == 0:
                            Gx[i] = (t1[i] - t0[i]) / (2 * h)
                        else:
                            Gy[i] = (t1[i] - t0[i]) / (2 * h)
                if not f:
                    good[q] = False
                    continue
                a00 = a01 = a11 = b0 = b1 = se = cc = 0.0
                for i in range(npx):
                    ref = (mu[i] - T[q, i]) / (g - 1)              # the other photos' average
                    r = T[q, i] - ref
                    w = 1 / (1 + (r / 0.7) ** 2)
                    a00 += w * Gx[i] * Gx[i]; a01 += w * Gx[i] * Gy[i]; a11 += w * Gy[i] * Gy[i]
                    b0 += w * Gx[i] * r; b1 += w * Gy[i] * r
                    se += w * r * r
                    cc += T[q, i] * ref
                det = a00 * a11 - a01 * a01
                tr = a00 + a11
                if det < 1e-9 or det / (tr * tr) < 0.02:           # stripes: position along them is unknown
                    good[q] = False
                    continue
                dx, dy = -(a11 * b0 - a01 * b1) / det, -(a00 * b1 - a01 * b0) / det
                S[q, 0] += min(max(dx, -1.0), 1.0)
                S[q, 1] += min(max(dy, -1.0), 1.0)
                acc[q] = np.sqrt(se / (npx - 2) * tr / det / 2)
                if S[q, 0] ** 2 + S[q, 1] ** 2 > 16 or (it == iters - 1 and cc / npx < 0.75):
                    good[q] = False
        if good.sum() < 4:
            continue
        for q in range(m):
            if good[q]:
                j = idx[q]
                x, y = project1(Rs[j], ts[j], its[j], X[0], X[1], X[2])
                out[p, j, 0], out[p, j, 1], out[p, j, 2] = x + S[q, 0], y + S[q, 1], max(acc[q], 0.03)
    return out


def ties(Q, sol, views, D, gsd, count=3500):
    """Finely aligned patches on the object and on the flat surroundings, for solve.polish."""
    rng = np.random.default_rng(0)
    pick = lambda n, k: rng.permutation(n)[:k]
    half = 7
    sp = 1.15 * gsd
    obj = Q[Q[:, 2] > 3 * sp * half * 0.3]
    # spread over the surface instead of following point density
    obj = thin(np.column_stack([obj[:, :6], obj[:, 8]]), 1.6 * half * sp)
    obj = obj[pick(len(obj), count // 2)][:, :6]
    X = sol.problem.X
    # not across the paper's edge: a curled edge is not level with what lies beside it
    w, h = sol.problem.sheet[:2]
    off = np.maximum(np.abs(X[:, 0]) - w / 2, np.abs(X[:, 1]) - h / 2)
    flat = X[(np.abs(X[:, 2]) < 0.8) & (np.abs(X[:, :2]).max(1) < 450) & (np.abs(off) > half * sp * 1.5 + 8)]
    if len(flat):
        flat = np.column_stack([flat, np.tile([0, 0, 1.0], (len(flat), 1)), np.zeros(len(flat))])
        flat = thin(flat, 1.6 * half * sp)
        flat = flat[pick(len(flat), count - len(obj))][:, :6]
    else:
        flat = np.zeros((0, 6))
    P = np.concatenate([obj, flat])
    near = curvature(Q, half * sp * 1.4)
    from scipy.spatial import cKDTree
    curv = np.zeros((len(P), 3))
    if len(obj):
        curv[:len(obj)] = near[cKDTree(Q[:, :3]).query(obj[:, :3])[1]]
    imgs, shapes, Rs, ts, its, Cs = _stack(sol)
    Ks, Rv, tv = (np.stack([getattr(v, k) for v in views]) for k in ("K", "R", "t"))
    on = np.arange(len(P)) < len(obj)
    T = _align(P, curv, on, imgs, shapes, SRGB_LUT, Rs, ts, its, Cs, D, Ks, Rv, tv, half, sp, 0.25, 5)
    ok = (T[:, :, 2] > 0) & (T[:, :, 2] < 0.35)
    keep = ok.sum(1) >= 4
    op, oc = np.nonzero(ok[keep])
    t = T[keep][op, oc]
    return P[keep, :3], oc.astype(np.int64), op.astype(np.int64), t[:, :2].copy(), t[:, 2].copy()
