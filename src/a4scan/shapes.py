"""Exact sizes of flat shapes and drilled holes, straight from the photo pixels.

A solder pad or hole is only a few pixels wide, so its size is not read off an edge. Each
shape is instead drawn the way every photo would show it (perspective, lens, blur, for holes
also the wall and what lies behind the far rim), and its outline is adjusted until all photos
agree with the drawing. Brightness is free in each photo, so gloss and shadows do not matter.

Everything here is in the board frame: the top face is z = 0, z points up, millimetres.
A shape is (x, y, a, b, r, angle): half length, half width, corner radius. A circle has
a = b = r, a slot has r = b.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import erf

import cv2
import numpy as np
from numba import njit, prange

from .geometry import distort, undistort_pt

PAD, HOLE = 0, 1
CIRCLE, SLOT, RECT, ROUNDED = 0, 1, 2, 3
NPAR = (3, 5, 5, 6)
M = 13                  # brightness terms per photo, see _shade and _fit



def _nodes(n, share):
    """Points and weights that stand for a Gaussian spot of size 1; the last column is the size of the
    small spot left at each point, so that points and small spots together give the whole."""
    g, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    N = np.array([[a * share, b * share, u * v, np.sqrt(1 - share ** 2)] for a, u in zip(g, w) for b, v in zip(g, w) if u * v > 3e-4])
    N[:, 2] /= N[:, 2].sum()
    return N


COARSE, FINE = _nodes(3, 0.7071), _nodes(5, 0.9)
NODES = np.vstack([COARSE, FINE])
NC = len(COARSE)


@njit(cache=True, fastmath=True)
def _sdf(x, y, a, b, r, c, s):
    """Distance to the outline (negative inside) and its direction."""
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
def _phi(t):
    if t > 4:
        return 1.0
    if t < -4:
        return 0.0
    return 0.5 + 0.5 * erf(t * 0.7071067811865476)


@njit(cache=True, fastmath=True)
def _soft(x, y, S, c, s, J, sb):
    """Share of a small Gaussian spot of sb pixels that falls inside the shape."""
    dx, dy = x - S[0], y - S[1]
    u, v = abs(c * dx + s * dy), abs(-s * dx + c * dy)
    a, b, r = S[2], S[3], S[4]
    d, gx, gy = _sdf(dx, dy, a, b, r, c, s)
    w = sb * np.sqrt((J[0] * gx + J[2] * gy) ** 2 + (J[1] * gx + J[3] * gy) ** 2)
    if d > 5 * w:
        return 0.0
    qx, qy = u - (a - r), v - (b - r)
    corner = r > 0 and qx > 0 and qy > 0
    k = 0.0
    if corner:
        # a curved edge covers less than a straight one at the same distance
        g = (_phi(qx / w) if a > r else 1.0) * (_phi(qy / w) if b > r else 1.0)
        f = _phi(-(d + 0.5 * g * min(w / r, 1.2) * w) / w)
        k = min(r / (1.2 * w), 1.0)
        if k >= 1:
            return f
    wu = sb * np.sqrt((J[0] * c + J[2] * s) ** 2 + (J[1] * c + J[3] * s) ** 2)
    wv = sb * np.sqrt((-J[0] * s + J[2] * c) ** 2 + (-J[1] * s + J[3] * c) ** 2)
    if a == r and b == r:
        p = 0.0
    else:
        p = (_phi((a - u) / wu) + _phi((a + u) / wu) - 1) * (_phi((b - v) / wv) + _phi((b + v) / wv) - 1)
    return k * f + (1 - k) * p if corner else p if not (a == r and b == r) else 1.0


@njit(cache=True, fastmath=True)
def _cover(x, y, sx, sy, th, hole, S, J, psf, blur, nodes, scale):
    """Blurred coverage at one pixel: (inside the outline, far rim visible behind it)."""
    c, s = np.cos(S[5]), np.sin(S[5])
    d = _sdf(x - S[0], y - S[1], S[2], S[3], S[4], c, s)[0]
    sg = np.sqrt(max(psf ** 2 + blur, 0.04))
    if d > 4.5 * sg * scale + 1e-9:
        return 0.0, 0.0
    if not hole and d < -4.5 * sg * scale:
        return 1.0, 0.0
    t = l = 0.0
    # small shapes need finer steps
    q0, q1 = (NC, nodes.shape[0]) if min(S[2], S[3]) < 2.6 * sg * scale else (0, NC)
    for q in range(q0, q1):
        ox, oy, sb = sg * nodes[q, 0], sg * nodes[q, 1], sg * nodes[q, 3]
        px, py = x + J[0] * ox + J[1] * oy, y + J[2] * ox + J[3] * oy
        f = _soft(px, py, S, c, s, J, sb)
        t += nodes[q, 2] * f
        if hole and f > 1e-6:
            l += nodes[q, 2] * f * _soft(px + sx * th, py + sy * th, S, c, s, J, sb)
    return t, l


@njit(cache=True, fastmath=True)
def _shade(x, y, sx, sy, th, S, t, l, B):
    """Light inside a hole is uneven: the wall is brighter on one side and near the top, and the rim
    throws a shadow on what lies below. Fills terms 9 to 12."""
    vl = np.sqrt(sx * sx + sy * sy) + 1e-9
    e = max(S[2], S[3])
    c, s = np.cos(S[5]), np.sin(S[5])
    dx, dy = x - S[0], y - S[1]
    d0 = _sdf(dx, dy, S[2], S[3], S[4], c, s)[0]
    d1 = _sdf(dx + sx * th, dy + sy * th, S[2], S[3], S[4], c, s)[0]
    deep = min(max(-d0 / max(d1 - d0, 1e-6), 0.0), 1.0)         # 0 at the top of the wall, 1 at its foot
    B[9] = (t - l) * (dy * sx - dx * sy) / vl / e
    B[10] = (t - l) * (deep - 0.5)
    B[11] = l * (dx + sx * th) / e
    B[12] = l * (dy + sy * th) / e


@njit(cache=True, fastmath=True)
def _unpack(p, form, S):
    S[0], S[1] = p[0], p[1]
    if form == CIRCLE:
        S[2] = S[3] = S[4] = abs(p[2]); S[5] = 0.0
    else:
        S[2], S[3], S[5] = abs(p[2]), abs(p[3]), p[4]
        S[4] = 0.0 if form == RECT else min(S[2], S[3]) if form == SLOT else min(max(p[5], 0.0), min(S[2], S[3]))


@njit(cache=True, fastmath=True)
def _solve(A, b, n):
    """Small symmetric positive system, in place."""
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= A[i, k] * A[j, k]
            if i == j:
                A[i, i] = np.sqrt(max(s, 1e-12))
            else:
                A[i, j] = s / A[j, j]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= A[i, k] * b[k]
        b[i] = s / A[i, i]
    for i in range(n - 1, -1, -1):
        s = b[i]
        for k in range(i + 1, n):
            s -= A[k, i] * b[k]
        b[i] = s / A[i, i]


@njit(cache=True, fastmath=True)
def _to_pixel(R, t, it, x, y):
    X, Y, Z = R[0, 0] * x + R[0, 1] * y + t[0], R[1, 0] * x + R[1, 1] * y + t[1], R[2, 0] * x + R[2, 1] * y + t[2]
    X /= Z; Y /= Z
    r2 = X * X + Y * Y
    g = 1.0 + r2 * (it[3] + r2 * (it[4] + r2 * it[5]))
    return (it[0] * (X * g + 2 * it[6] * X * Y + it[7] * (r2 + 2 * X * X)) + it[1],
            it[0] * (Y * g + it[6] * (r2 + 2 * Y * Y) + 2 * it[7] * X * Y) + it[2])


@njit(cache=True, fastmath=True)
def _defocus(R, t, x, y, psf):
    """Extra blur (variance, pixels) of places nearer or farther than the middle, where the phone focuses."""
    return psf[1] * ((R[2, 0] * x + R[2, 1] * y) / t[2]) ** 2


@njit(cache=True, fastmath=True)
def _to_plane(R, C, it, u, v):
    """Where the ray of a pixel meets the top face, and how far it moves sideways per mm further down."""
    x, y = undistort_pt((u - it[1]) / it[0], (v - it[2]) / it[0], it[3], it[4], it[5], it[6], it[7])
    dx = R[0, 0] * x + R[1, 0] * y + R[2, 0]
    dy = R[0, 1] * x + R[1, 1] * y + R[2, 1]
    dz = R[0, 2] * x + R[1, 2] * y + R[2, 2]
    q = -C[2] / dz
    return C[0] + q * dx, C[1] + q * dy, -dx / dz, -dy / dz


@njit(cache=True, fastmath=True)
def _value(v):
    """Brightness, and whether the photo was at its limit there (see Photos.develop)."""
    if v > 50:
        return v - 100, 1
    if v < -50:
        return v + 100, -1
    return v, 0


@njit(cache=True, fastmath=True)
def _fit(f, S, kind, form, inside, vis, imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, nodes, prior,
         start, hold, iters, margin, want):
    """Adjust shape f. Returns its parameters, their covariance, and how well the drawing matches."""
    nv, ns = len(Rs), len(S)
    s0 = S[f]
    up = lift[0] + lift[1] * s0[0] + lift[2] * s0[1]        # the top face is not exactly where it was thought to be
    th = th + up
    ext = np.sqrt(s0[2] ** 2 + s0[3] ** 2) if form != CIRCLE else s0[2]
    # which neighbours can matter
    near = np.zeros(ns, np.bool_)
    gsd = 0.0
    for i in range(nv):
        gsd += np.sqrt(Cs[i, 0] ** 2 + Cs[i, 1] ** 2 + Cs[i, 2] ** 2) / its[i, 0] / nv
    for j in range(ns):
        e = np.sqrt(S[j, 2] ** 2 + S[j, 3] ** 2)
        near[j] = j != f and np.sqrt((S[j, 0] - s0[0]) ** 2 + (S[j, 1] - s0[1]) ** 2) < e + ext + 2.2 * margin * gsd
    J = np.zeros((nv, 4))
    bl = np.zeros(nv)
    ptr = np.zeros(nv + 1, np.int64)
    hw = np.zeros(nv)
    cen = np.zeros((nv, 2))
    for i in range(nv):
        ptr[i + 1] = ptr[i]
        if not vis[i]:
            continue
        u, v = _to_pixel(Rs[i], ts[i], its[i], s0[0], s0[1])
        bl[i] = blur[i] + _defocus(Rs[i], ts[i], s0[0], s0[1], psf)
        u1, v1 = _to_pixel(Rs[i], ts[i], its[i], s0[0] + 0.1, s0[1])
        u2, v2 = _to_pixel(Rs[i], ts[i], its[i], s0[0], s0[1] + 0.1)
        a, c, b, d = (u1 - u) * 10, (v1 - v) * 10, (u2 - u) * 10, (v2 - v) * 10
        det = a * d - b * c
        J[i, 0], J[i, 1], J[i, 2], J[i, 3] = d / det, -b / det, -c / det, a / det
        r = ext * max(np.sqrt(a * a + c * c), np.sqrt(b * b + d * d)) + margin + 1
        if u - r < 3 or v - r < 3 or u + r > shapes[i, 1] - 4 or v + r > shapes[i, 0] - 4:
            continue
        hw[i], cen[i, 0], cen[i, 1] = np.ceil(r), np.round(u), np.round(v)
        ptr[i + 1] += int((2 * hw[i] + 1) ** 2)
    n = ptr[nv]
    X = np.empty((n, 5))                # x, y, sideways shift per mm, brightness
    over = np.zeros(n, np.int8)         # 1: at least this bright, -1: at most
    pid = np.empty(n, np.int64)
    k = 0
    use = np.zeros(nv, np.bool_)
    cs, sn = np.cos(s0[5]), np.sin(s0[5])
    for i in range(nv):
        a0 = k
        if hw[i] > 0:
            sc = np.sqrt(abs(J[i, 0] * J[i, 3] - J[i, 1] * J[i, 2]))
            for v in range(int(cen[i, 1] - hw[i]), int(cen[i, 1] + hw[i]) + 1):
                for u in range(int(cen[i, 0] - hw[i]), int(cen[i, 0] + hw[i]) + 1):
                    x, y, sx, sy = _to_plane(Rs[i], Cs[i], its[i], u, v)
                    d0 = _sdf(x - s0[0], y - s0[1], s0[2], s0[3], s0[4], cs, sn)[0]
                    if d0 > margin * sc:
                        continue
                    if d0 < -1.6 * margin * sc and (u + 2 * v) % 5:
                        d1 = _sdf(x + sx * th - s0[0], y + sy * th - s0[1], s0[2], s0[3], s0[4], cs, sn)[0]
                        if kind[f] == PAD or d1 < -1.6 * margin * sc and (u + 2 * v) % 25:
                            continue        # the middle of a large shape says nothing about its edge
                    X[k, 0], X[k, 1], X[k, 2], X[k, 3] = x - sx * up, y - sy * up, sx, sy
                    X[k, 4], over[k] = _value(imgs[i, v, u])
                    pid[k] = i
                    k += 1
        ptr[i] = a0
        use[i] = k - a0 > 14
    ptr[nv] = k
    n = k
    np_ = NPAR[form] if iters >= 0 else 0      # negative: only judge the shape as it is
    p = np.zeros(6)
    q0 = start                          # S says which pixels take part, start is where the search begins
    p[0], p[1], p[2], p[3], p[4], p[5] = q0[0], q0[1], q0[2], q0[3], q0[5], q0[4]
    pin = p.copy()
    bad = (p.copy(), np.zeros((6, 6)), np.zeros(8), np.zeros((nv, M)), np.zeros((0, 7)))
    if use.sum() < 5 or n < 60:
        return bad
    # ---- everything that stays put
    F = np.zeros((n, M))
    hole = kind[f] == HOLE
    own = inside[f]                     # for a hole: the pad around it
    for q in range(n):
        i = pid[q]
        x, y, sx, sy = X[q, 0], X[q, 1], X[q, 2], X[q, 3]
        sc = np.sqrt(max(J[i, 0] ** 2 + J[i, 1] ** 2, J[i, 2] ** 2 + J[i, 3] ** 2))
        F[q, 0], F[q, 1], F[q, 2] = 1.0, (x - s0[0]) / (ext + 2 * gsd), (y - s0[1]) / (ext + 2 * gsd)
        for j in range(ns):
            if not near[j]:
                continue
            t, l = _cover(x, y, sx, sy, th, kind[j] == HOLE, S[j], J[i], psf[0], bl[i], nodes, sc)
            if kind[j] == HOLE:
                mine = inside[j] == f and not hole
                if inside[j] >= 0:
                    F[q, 3 if mine or (hole and inside[j] == own and own >= 0) else 4] -= t
                F[q, 5 if mine else 7] += t - l
                F[q, 6 if mine else 8] += l
                if mine:
                    _shade(x, y, sx, sy, th, S[j], t, l, F[q])
            else:
                F[q, 3 if hole and j == own else 4] += t
    act = np.zeros((n, 2))
    dact = np.zeros((n, 2, max(np_, 1)))
    G = np.zeros(M)
    coef = np.zeros((nv, M))
    res = np.zeros(n)
    wt = np.ones(n)
    noise = np.full(nv, 0.02)
    T, T0 = np.zeros(6), np.zeros(6)
    step = 0.02 * gsd
    lam = 1e-3
    cost0 = 1e300
    H, g = np.zeros((6, 6)), np.zeros(6)
    pbest, best = p.copy(), 1e300
    cov = np.zeros((6, 6))
    B = np.zeros((n, M))
    A, rhs = np.zeros((M, M)), np.zeros(M)
    AJ = np.zeros((M, 6))
    for it_ in range(max(iters, 1)):
        for a in range(-1, np_):
            pp = p.copy()
            if a >= 0:
                h = step if a != 4 else step / max(ext, 0.2)
                pp[a] += h
            _unpack(pp, form, T)
            if a < 0:
                T0[:] = T
            for q in range(n):
                i = pid[q]
                sc = np.sqrt(max(J[i, 0] ** 2 + J[i, 1] ** 2, J[i, 2] ** 2 + J[i, 3] ** 2))
                t, l = _cover(X[q, 0], X[q, 1], X[q, 2], X[q, 3], th, hole, T, J[i], psf[0], bl[i], nodes, sc)
                if a < 0:
                    act[q, 0], act[q, 1] = t, l
                else:
                    dact[q, 0, a], dact[q, 1, a] = (t - act[q, 0]) / h, (l - act[q, 1]) / h
        H[:] = 0; g[:] = 0
        cost = 0.0
        for i in range(nv):
            if not use[i]:
                continue
            i0, i1 = ptr[i], ptr[i + 1]
            for q in range(i0, i1):
                for m in range(M):
                    B[q, m] = F[q, m]
                if hole:
                    if own >= 0:
                        B[q, 3] -= act[q, 0]
                    B[q, 5] += act[q, 0] - act[q, 1]
                    B[q, 6] += act[q, 1]
                    _shade(X[q, 0], X[q, 1], X[q, 2], X[q, 3], th, T0, act[q, 0], act[q, 1], B[q])
                else:
                    B[q, 3] += act[q, 0]
            for rep in range(2):
                A[:] = 0; rhs[:] = 0
                for q in range(i0, i1):
                    w = wt[q]
                    for m in range(M):
                        bw = B[q, m] * w
                        if bw == 0:
                            continue
                        rhs[m] += bw * X[q, 4]
                        for o in range(m + 1):
                            A[m, o] += bw * B[q, o]
                n2 = noise[i] ** 2
                for m in range(M):
                    pw = n2 / prior[i, m, 1] ** 2
                    A[m, m] += pw + 1e-9
                    rhs[m] += pw * prior[i, m, 0]
                _solve(A, rhs, M)
                s2 = 0.0
                sw = 0.0
                for q in range(i0, i1):
                    r = X[q, 4]
                    for m in range(M):
                        r -= B[q, m] * rhs[m]
                    res[q] = r
                    s2 += wt[q] * r * r
                    sw += wt[q]
                if it_ == 0 or rep == 0:
                    noise[i] = max(np.sqrt(s2 / max(sw - 6, 3)), 0.003)
                    # details that are not part of the drawing (print, tracks) must not pull on it
                    for q in range(i0, i1):
                        wt[q] = 1 / (1 + (res[q] / (3 * noise[i])) ** 2)
                        if over[q] * res[q] < 0:
                            wt[q] = 0.0           # the drawing is brighter than the brightest white: no contradiction
            coef[i] = rhs
            iw = 1 / noise[i] ** 2
            # variable projection: brightness re-solves itself for any change of shape
            AJ[:] = 0
            for q in range(i0, i1):
                for a in range(np_):
                    t, l = dact[q, 0, a], dact[q, 1, a]
                    if hole:
                        d = (t - l) * rhs[5] + l * rhs[6] - (t * rhs[3] if own >= 0 else 0.0)
                    else:
                        d = t * rhs[3]
                    dact[q, 0, a] = d
                    for m in range(M):
                        AJ[m, a] += B[q, m] * wt[q] * d
            for a in range(np_):
                G[:] = AJ[:, a]
                # A now holds the Cholesky factor
                for ii in range(M):
                    s = G[ii]
                    for kk in range(ii):
                        s -= A[ii, kk] * G[kk]
                    G[ii] = s / A[ii, ii]
                for ii in range(M - 1, -1, -1):
                    s = G[ii]
                    for kk in range(ii + 1, M):
                        s -= A[kk, ii] * G[kk]
                    G[ii] = s / A[ii, ii]
                for q in range(i0, i1):
                    s = dact[q, 0, a]
                    for m in range(M):
                        s -= B[q, m] * G[m]
                    dact[q, 1, a] = s
            for q in range(i0, i1):
                w = wt[q] * iw
                cost += np.log(1 + (res[q] / (3 * noise[i])) ** 2) + np.log(noise[i]) * 0.2222
                for a in range(np_):
                    da = dact[q, 1, a]
                    g[a] += w * da * res[q]
                    for b in range(np_):
                        H[a, b] += w * da * dact[q, 1, b]
        for a in range(np_):                # what is known beforehand about the shape
            H[a, a] += hold[a]
            g[a] += hold[a] * (pin[a] - p[a])
            cost += 0.111 * hold[a] * (pin[a] - p[a]) ** 2
        if cost < best:
            best = cost
            pbest = p.copy()
            for a in range(np_):
                for b in range(np_):
                    cov[a, b] = H[a, b]
            lam = max(lam / 5, 1e-6)
            Hb, gb = H.copy(), g.copy()
            fresh = True
        else:
            lam *= 8
            fresh = False
        if it_ >= iters - 1:
            break
        K = np.zeros((6, 6)); d = np.zeros(6)
        for a in range(np_):
            for b in range(np_):
                K[a, b] = Hb[a, b]
            K[a, a] += lam * Hb[a, a] + 1e-6
            d[a] = gb[a]
        _solve(K, d, np_)
        big = 0.0
        for a in range(np_):
            lim = 0.6 * gsd if a != 4 else 0.3
            d[a] = min(max(d[a], -lim), lim)
            big = max(big, abs(d[a]) * (ext if a == 4 else 1.0))
            p[a] = pbest[a] + d[a]
        lo = 0.12 * gsd
        p[2] = max(p[2], lo)
        if form != CIRCLE:
            p[3] = max(p[3], lo)
        if form == ROUNDED:
            p[5] = min(max(p[5], 0.0), min(p[2], p[3]))
        if big < 2e-5 or lam > 1e4:
            break
    C6 = np.zeros((6, 6))
    I = np.eye(max(np_, 1))
    for a in range(np_):
        for b in range(np_):
            I[a, b] = cov[a, b]
        I[a, a] += 1e-9
    I = np.linalg.inv(I)
    for a in range(np_):
        for b in range(np_):
            C6[a, b] = I[a, b]
    # how much of the picture the shape explains, and how strongly it stands out
    stat = np.zeros(8)
    num = den = cnt = 0.0
    for i in range(nv):
        if use[i]:
            cnt += 1
            m0 = 0.0
            for q in range(ptr[i], ptr[i + 1]):
                own_ = B[q, 3] * coef[i, 3] + (B[q, 5] * coef[i, 5] + B[q, 6] * coef[i, 6])
                den += wt[q] * own_ ** 2 / noise[i] ** 2
                num += wt[q] * res[q] ** 2 / noise[i] ** 2
    stat[0], stat[1], stat[2], stat[3] = best, np.sqrt(den / max(num, 1e-9)), cnt, n
    lv = np.zeros((3, nv))
    k = 0
    for i in range(nv):
        if use[i]:
            stat[4] += np.log(noise[i]) * (ptr[i + 1] - ptr[i]) / n         # misfit, for comparing explanations
            lv[0, k], lv[1, k], lv[2, k] = coef[i, 3], coef[i, 5], abs(coef[i, 6] - coef[i, 5])
            k += 1
    if k:
        stat[5], stat[6], stat[7] = np.median(lv[0, :k]), np.median(lv[1, :k]), np.median(lv[2, :k])
    dump = np.zeros((1, 6 + max(np_, 1)))
    if want:
        dump = np.empty((n, 6 + max(np_, 1)))
        for q in range(n):
            dump[q, 0], dump[q, 1], dump[q, 2], dump[q, 3] = X[q, 0], X[q, 1], X[q, 4], res[q]
            dump[q, 4], dump[q, 5] = pid[q], wt[q]
            for a in range(np_):
                dump[q, 6 + a] = dact[q, 1, a]
    return pbest, C6, stat, coef, dump


@njit(cache=True, parallel=True)
def _fit_all(todo, S, kind, forms, inside, vis, imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, nodes, prior, start, hold, iters, margin):
    n = len(todo)
    P, C, Q, L = np.zeros((n, 6)), np.zeros((n, 6, 6)), np.zeros((n, 8)), np.zeros((n, len(Rs), M))
    for k in prange(n):
        f = todo[k]
        a, b, c, d, _ = _fit(f, S, kind, forms[k], inside, vis[f], imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, nodes,
                             prior[k], start[k], hold[k], iters, margin, False)
        P[k], C[k], Q[k], L[k] = a, b, c, d
    return P, C, Q, L


@njit(cache=True, nogil=True)
def _refill(g, white):
    """Overexposed pixels: at least as bright as the brightest neighbour that is not."""
    H, W = g.shape
    for v in range(H):
        for u in range(W):
            if white[v, u]:
                for q in range(max(v - 2, 0), min(v + 3, H)):
                    for p in range(max(u - 2, 0), min(u + 3, W)):
                        if not white[q, p] and g[q, p] > g[v, u]:
                            g[v, u] = g[q, p]


@njit(cache=True, parallel=True, fastmath=True)
def _finish(g, white, black, t0, t1, out):
    H, W = g.shape
    for v in prange(H):
        for u in range(W):
            x = g[v, u]
            q = min(max(x, 0.0), 1.0)
            x += t0 * 4 * q * (1 - q) + t1 * 10 * q * (1 - q) * (1 - 2 * q)
            x = x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
            out[v, u] = x + 100 if white[v, u] else x - 100 if black[v, u] else x


class Photos:
    """The part of every photo that shows the board, with cameras in the board frame.

    Uses brightness, not green like the rest of the program: JPEG files keep colour at half the
    resolution only, which smears the green channel wherever the colour changes.

    What the phone did to the picture after the lens is undone first: `sharp` is the strength and
    width of its sharpening, `tone` two numbers for how its contrast curve departs from sRGB."""

    def __init__(self, images, R, t, its, B, o, half, margin=14):
        """images: one 8-bit brightness picture after the other, in the order of the cameras, or pairs of
        it and the colour picture, which tells where a single colour channel was at its limit."""
        self.R = np.ascontiguousarray(R @ B)
        self.t = R @ o + t
        self.C = np.stack([-r.T @ q for r, q in zip(self.R, self.t)])
        self.its = its.copy()
        n = len(R)
        self.white, self.black = [], []
        self.raw, self.shapes, self.corner = [], np.zeros((n, 2), np.int64), np.zeros((n, 2))
        for i, im in enumerate(images):
            im, rgb = im if isinstance(im, tuple) else (im, None)
            c = np.array([_to_pixel(self.R[i], self.t[i], its[i], x, y) for x in np.linspace(-half[0], half[0], 5)
                          for y in np.linspace(-half[1], half[1], 5)])
            a = np.maximum(np.floor(c.min(0)).astype(int) - margin, 0)
            b = np.minimum(np.ceil(c.max(0)).astype(int) + margin, im.shape[::-1])
            b = np.maximum(b, a + 8)
            cut = slice(a[1], b[1]), slice(a[0], b[0])
            self.raw.append(im[cut].astype(np.float32) / 255)
            white, black = im[cut] > 250, im[cut] < 3
            if rgb is not None:
                white, black = white | (rgb[cut].max(2) > 250), black | (rgb[cut].min(2) < 1)
            self.white.append(white)
            self.black.append(black)
            self.its[i, 1:3] -= a
            self.corner[i] = a
            self.shapes[i] = self.raw[-1].shape
        self.img = np.zeros((n, *self.shapes.max(0)), np.float32)
        self.blur, self.lift = np.zeros(n), np.zeros(3)
        self.psf, self.sharp, self.tone = np.array([0.7, 5.0]), np.array([0.3, 1.3]), np.zeros(2)
        self.paper = np.ones((2, 2)), np.array([0.0, 0.0, 0.0])        # see ground()
        self.plain = None               # the pictures without the sharpening
        self.develop()

    def develop(self):
        """Phone picture -> light, as float images."""
        a, w = self.sharp
        if self.plain is None or self.plain[0] != (a, w):
            def undo(i):
                v, white = self.raw[i], self.white[i]
                g, some = v, bool(white.any())
                for _ in range(7 if a > 0.01 else 0):
                    g = cv2.addWeighted(v, 1 / (1 + a), cv2.GaussianBlur(g, (0, 0), w, borderType=cv2.BORDER_REPLICATE), a / (1 + a), 0)
                    if some:            # sharpening went past white: the place was as bright as what lies next to it
                        _refill(g, white)
                return g
            with ThreadPoolExecutor(8) as pool:
                self.plain = (a, w), list(pool.map(undo, range(len(self.raw))))
        for i, g in enumerate(self.plain[1]):
            # white and black have no detail left: the light there was at least (at most) this strong
            _finish(g, self.white[i], self.black[i], self.tone[0], self.tone[1], self.img[i])

    def args(self):
        return self.img, self.shapes, self.R, self.t, self.its, self.C, self.lift, self.psf, self.blur


def _busy():
    """Hand shapes to the processor cores one by one: some take a hundred times longer than others."""
    import numba
    numba.set_parallel_chunksize(1)


def shape_of(p, form):
    S = np.zeros(6)
    _unpack(np.asarray(p, float), form, S)
    return S


def flat_prior(n, nv):
    prior = np.zeros((n, nv, M, 2))
    prior[..., 1] = 10.0
    prior[:, :, 1:3, 1] = 0.05              # light changes only slowly along the board
    prior[:, :, 9:, 1] = 0.15
    return prior


def fit(ph: Photos, S, kind, inside, vis, todo, forms, th, prior=None, iters=14, margin=4.0, start=None, hold=None):
    """Fit the shapes listed in `todo` with all others held where they are. `hold` ties a number of a
    shape (x, y, a, b, angle, r) to its start value, as 1 / sigma^2."""
    todo, forms = np.asarray(todo, np.int64), np.asarray(forms, np.int64)
    if prior is None:
        prior = flat_prior(len(todo), len(ph.R))
    start = S[todo] if start is None else np.asarray(start, float)
    hold = np.zeros((len(todo), 6)) if hold is None else np.asarray(hold, float)
    _busy()
    P, C, Q, L = _fit_all(todo, S, kind, forms, inside, vis, *ph.args(), th, NODES, prior, start, hold, iters, margin)
    return np.stack([shape_of(p, f) for p, f in zip(P, forms)]), C, Q, L


@njit(cache=True, parallel=True)
def _judge_all(todo, S, kind, forms, inside, vis, imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, nodes, prior, margin, passes):
    out = [np.zeros((1, 6)) for _ in range(len(todo))]
    for k in prange(len(todo)):
        f = todo[k]
        out[k] = _fit(f, S, kind, forms[k], inside, vis[f], imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, nodes,
                      prior[k], S[f], np.zeros(6), passes, margin, True)[4]
    return out


def judge(ph, S, kind, inside, vis, todo, forms, th, margin=4.0, prior=None, slopes=False):
    """Per shape, the misfit of every pixel with the shape as it is: rows of x, y, brightness, misfit,
    photo, weight, and with `slopes` how the misfit reacts to each number of the shape."""
    todo = np.asarray(todo, np.int64)
    if prior is None:
        prior = flat_prior(len(todo), len(ph.R))
    _busy()
    return _judge_all(todo, S, kind, np.asarray(forms, np.int64), inside, vis, *ph.args(), th, NODES, prior, margin, 1 if slopes else -1)


# what is learned about the camera: name, step for the slope, largest change per round, prior value, prior width, limits
RENDER = (("psf", 0, 0.01, 0.2, 0.7, 0.5, 0.3, 2.5), ("sharp", 0, 0.03, 0.25, 0.5, 0.3, 0.0, 1.5),
          ("sharp", 1, 0.05, 0.25, 1.3, 0.1, 0.7, 3.0))
# height and tilt of the top face
LIFT = (("lift", 0, 0.02, 0.3, 0.0, 0.5, -1.0, 1.0), ("lift", 1, 0.001, 0.01, 0.0, 0.02, -0.05, 0.05),
        ("lift", 2, 0.001, 0.01, 0.0, 0.02, -0.05, 0.05))


WEIGHT = 0.02           # how closely (share of the contrast) the drawn edge should follow the photographed one

LENS = (("psf", 1, 1.0, 20.0, 5.0, 10.0, 0.0, 200.0),)


def _bins(ph, S, todo, parts):
    """For every pixel: how far it lies from the edge, as a bin number, and the contrast there."""
    out, con, a = [], [], 0
    for f, p in zip(todo, parts):
        s = S[f]
        c, k = np.cos(s[5]), np.sin(s[5])
        x, y = p[:, 0] - s[0], p[:, 1] - s[1]
        u, v = c * x + k * y, -k * x + c * y
        qx, qy = np.abs(u) - (s[2] - s[4]), np.abs(v) - (s[3] - s[4])
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - s[4]
        l = np.hypot(np.maximum(qx, 1e-9), np.maximum(qy, 1e-9))
        round_ = (qx > 0) & (qy > 0)
        gu = np.where(round_, qx / l, qx > qy) * np.sign(u)
        gv = np.where(round_, qy / l, qx <= qy) * np.sign(v)
        gx, gy = c * gu - k * gv, k * gu + c * gv
        i = p[:, 4].astype(int)
        per, lev = np.ones(len(p)), np.ones(len(p))
        for j in np.unique(i):
            m = i == j
            R, C = ph.R[j], ph.C[j]
            z = np.linalg.norm(C - [s[0], s[1], 0])
            # one pixel covers z / f across the view, and more along it because the board is tilted
            w = (np.array([s[0], s[1], 0]) - C) / z
            h = np.hypot(w[0], w[1]) + 1e-12
            al = (gx[m] * w[0] + gy[m] * w[1]) / h
            per[m] = z / ph.its[j, 0] * np.sqrt(1 - al ** 2 + (al / abs(w[2])) ** 2)
            t = d[m] / per[m]
            q = p[m, 2]
            inn, ou = q[t < min(-1.0, t.min() * 0.6)], q[t > 1.5]
            lev[m] = abs(inn.mean() - ou.mean()) if len(inn) and len(ou) else 1.0
        t = np.clip(np.floor((d / per + 4) * 5).astype(int), 0, 39)
        g = per / np.median([np.linalg.norm(q) for q in ph.C / ph.its[:, :1]])
        out.append(t + 40 * np.digitize(g, [1.25, 1.65]))
        con.append(np.maximum(lev, 0.03))
        a += len(p)
    return np.concatenate(out), np.concatenate(con)


def contrast(ph, S, kind, inside, vis, todo, forms, th, steps=2):
    """Learn the phone's contrast curve. A wrong curve moves every edge by a share of its blur. Seen at a
    low angle the blur covers more of the board than seen from above, so the same pad would come out with
    a different size. The right curve is the one that makes it the same.

    (How the edge itself looks also depends on the curve, but far more on details of the lens.)"""
    look = ph.C[:, 2] / np.linalg.norm(ph.C, axis=1)
    seen = look[vis[todo].any(0)]
    if len(seen) < 12:
        return
    low, high = np.quantile(seen, [0.4, 0.6])
    a, b = look <= low, look >= max(high, low + 1e-6)
    if look[b].mean() - look[a & (look > 0.33)].mean() < 0.12:
        return

    def gap():
        ph.develop()
        E, V = [], []
        for m in (a, b):
            P, C, Q, _ = fit(ph, S, kind, inside, vis & m, todo, forms, th, iters=5)
            E.append((P[:, 2:4] - S[todo][:, 2:4]).mean(1))
            V.append(np.where(Q[:, 2] >= 5, C[:, 2, 2] + 1e-6, 1.0))
        return E[0] - E[1], V[0] + V[1]

    h, both = 0.02, 0.02 * float(np.median(np.linalg.norm(ph.C, axis=1) / ph.its[:, 0]))
    for _ in range(steps):
        g, v = gap()
        c0, J = ph.tone.copy(), []
        for k in range(2):
            ph.tone[k] = c0[k] + h
            J.append((gap()[0] - g) / h)
            ph.tone[k] = c0[k]
        # what is left of errors in the cameras shifts all pads alike, and all holes alike
        J = np.column_stack([*J, kind[todo] == PAD, kind[todo] == HOLE]).astype(float)
        w = 1 / (v + 0.004 ** 2)
        pw = 1 / np.array([0.03, 0.02, both, both]) ** 2
        for _ in range(6):
            d = np.linalg.solve((J * w[:, None]).T @ J + np.diag(pw), -(J * w[:, None]).T @ g - pw * np.r_[c0, 0, 0])
            e = (g + J @ d) / np.sqrt(v + 0.004 ** 2)
            w = 1 / (v + 0.004 ** 2) / (1 + (e / 2.5) ** 2)
        ph.tone[:] = np.clip(c0 + np.clip(d[:2], -0.05, 0.05), -0.12, 0.12)
        ph.develop()
        if np.abs(d[:2]).max() < 0.004:
            break


def tune(ph, S, kind, inside, vis, todo, forms, th, rounds=3, level=True):
    """Learn from clear shapes how this phone renders an edge, how blurred each photo is, and (with
    `level`) how high the top face lies.

    The size of a shape and the phone's contrast curve pull in the same direction, so they are solved
    together; views at different angles, where the blur covers more or less of the board, separate them."""
    nv = len(ph.R)

    def run(slopes=False):
        d = judge(ph, S, kind, inside, vis, todo, forms, th, slopes=slopes)
        return d if slopes else np.concatenate([x[:, 3] for x in d])

    def get(k):
        return getattr(ph, k[0])[k[1]]

    def put(k, x):
        getattr(ph, k[0])[k[1]] = x

    for _ in range(rounds):
        contrast(ph, S, kind, inside, vis, todo, forms, th, 1)
        for knobs in (RENDER, LENS + LIFT) if level else (RENDER, LENS):
            parts = run(True)
            base = np.concatenate([p[:, :6] for p in parts])
            r, i, w = base[:, 3], base[:, 4].astype(int), base[:, 5]
            ns = np.sqrt(np.bincount(i, w * r * r, nv) / np.maximum(np.bincount(i, w, nv), 1)) + 1e-3
            w = np.sqrt(w) / ns[i]
            cols = []
            for k in knobs:
                v = get(k)
                put(k, v + k[2])
                if k[0] == "sharp":
                    ph.develop()
                cols.append((run() - r) / k[2])
                put(k, v)
            ph.develop()
            A, y = np.stack(cols, 1) * w[:, None], -r * w
            a = 0
            for p in parts:                 # remove whatever a change of the shape itself could explain
                b = a + len(p)
                Js = p[:, 6:] * w[a:b, None]
                if len(p) > Js.shape[1]:
                    Q = np.linalg.qr(Js)[0]
                    A[a:b] -= Q @ (Q.T @ A[a:b])
                    y[a:b] -= Q @ (Q.T @ y[a:b])
                a = b
            if knobs is RENDER:
                # Undoing the sharpening also smooths plain noise, so the smallest misfit would be the wrong
                # goal. What counts is the misfit that repeats at the same distance from every edge.
                b, con = _bins(ph, S, todo, parts)
                q = ns[i] / con             # as a share of the contrast
                n = np.bincount(b, minlength=120)
                g = np.sqrt(n / np.maximum(n + 30.0, 1)) / WEIGHT
                y = np.bincount(b, y * q, 120) / np.maximum(n, 1) * g
                A = np.stack([np.bincount(b, c * q, 120) / np.maximum(n, 1) * g for c in A.T], 1)
                H, gr = A.T @ A, A.T @ y
            else:
                H, gr = A.T @ A / 25, A.T @ y / 25
            pw = np.array([1 / k[5] ** 2 for k in knobs])
            x0, mid = np.array([get(k) for k in knobs]), np.array([k[4] for k in knobs])
            d = np.linalg.solve(H + np.diag(pw), gr + pw * (mid - x0))
            f = min(1.0, min(k[3] / max(abs(q), 1e-9) for k, q in zip(knobs, d)))      # keep the direction
            for k, q, v in zip(knobs, d, x0):
                put(k, float(np.clip(v + f * q, k[6], k[7])))
            ph.develop()
        # each photo on its own
        r = run()
        blur0, h = ph.blur.copy(), 0.03
        ph.blur = blur0 + h
        c = (run() - r) / h
        for j in range(nv):
            m = i == j
            q = c[m] * w[m]
            d = -(q @ (r[m] * w[m])) / (q @ q + 20.0) if m.sum() > 60 else 0.0
            ph.blur[j] = np.clip(blur0[j] + np.clip(d, -0.3, 0.3), 0.06 - ph.psf[0] ** 2, 4.0)
        mean = np.median(ph.blur)
        ph.psf[0], ph.blur = np.sqrt(max(ph.psf[0] ** 2 + mean, 0.06)), ph.blur - mean
    return ph


def sightings(ph, S, kind, inside, vis, todo, forms, th):
    """Where each photo by itself sees the centre of each shape: photo, shape, pixel (full photo), 1-sigma."""
    out = []
    todo = np.asarray(todo)
    for f, d in zip(todo, judge(ph, S, kind, inside, vis, todo, forms, th, slopes=True)):
        for i in np.unique(d[:, 4].astype(int)):
            q = d[d[:, 4] == i]
            if len(q) < 20:
                continue
            w = q[:, 5]
            A = q[:, 6:8]
            n2 = (w * q[:, 3] ** 2).sum() / max(w.sum() - 8, 3)
            H = (A * w[:, None]).T @ A
            if np.linalg.eigvalsh(H)[0] < 1e-6:
                continue
            m = np.linalg.solve(H, (A * w[:, None]).T @ q[:, 3])
            up = ph.lift[0] + ph.lift[1] * S[f, 0] + ph.lift[2] * S[f, 1]
            R, t = ph.R[i], ph.t[i] + ph.R[i][:, 2] * up
            u0 = np.array(_to_pixel(R, t, ph.its[i], S[f, 0], S[f, 1]))
            J = np.array([np.subtract(_to_pixel(R, t, ph.its[i], S[f, 0] + 0.1, S[f, 1]), u0),
                          np.subtract(_to_pixel(R, t, ph.its[i], S[f, 0], S[f, 1] + 0.1), u0)]).T * 10
            sd = np.sqrt(np.trace(J @ np.linalg.inv(H) @ J.T) / 2 * n2)
            if np.abs(J @ m).max() < 1.5:
                out.append([i, f, *(u0 + J @ m + ph.corner[i]), sd])
    return np.array(out).reshape(-1, 5)


# ---------------------------------------------------------------- longer edges
@njit(cache=True, fastmath=True)
def _look_up(G, g0, x, y):
    if g0[2] == 0:
        return 1.0
    u = min(max((x - g0[0]) / g0[2], 0.0), G.shape[1] - 1.001)
    v = min(max((y - g0[1]) / g0[2], 0.0), G.shape[0] - 1.001)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    return (1 - b) * ((1 - a) * G[j, i] + a * G[j, i + 1]) + b * ((1 - a) * G[j + 1, i] + a * G[j + 1, i + 1])


@njit(cache=True, parallel=True)
def _bottom(D, g0, imgs, shapes, Rs, ts, its, Cs, up, th, clear):
    """Brightness of the sheet in every photo at places where the photo sees it past the board."""
    H, W = D.shape
    n = len(Rs)
    out = np.full((H, W, n), np.nan, np.float32)
    for j in prange(H):
        for i in range(W):
            if D[j, i] <= 0:
                continue
            x, y = g0[0] + i * g0[2], g0[1] + j * g0[2]
            for k in range(n):
                C = Cs[k]
                q = th / (C[2] + th - up)
                dx, dy = (C[0] - x) * q, (C[1] - y) * q
                dist = np.sqrt((C[0] - x) ** 2 + (C[1] - y) ** 2 + C[2] ** 2)
                m = clear * dist / its[k, 0]
                m2 = m * dist / C[2]                       # a pixel covers more of the sheet along the view
                if D[j, i] < m or _look_up(D, g0, x + dx, y + dy) < m2 or _look_up(D, g0, x + dx / 2, y + dy / 2) < m:
                    continue
                # the point lies below the board's top, so give the camera the depth it has
                R, t, it = Rs[k], ts[k], its[k]
                z = up - th
                a = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
                b = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]
                c = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
                u, v = distort(a / c, b / c, it[3], it[4], it[5], it[6], it[7])
                u, v = it[0] * u + it[1], it[0] * v + it[2]
                if u < 2 or v < 2 or u > shapes[k, 1] - 4 or v > shapes[k, 0] - 4:
                    continue
                p, w = int(u), int(v)
                e, f = u - p, v - w
                s, bad = 0.0, False
                for dv in range(2):
                    for du in range(2):
                        val, o = _value(imgs[k, w + dv, p + du])
                        bad = bad or o != 0
                        s += val * (e if du else 1 - e) * (f if dv else 1 - f)
                if not bad:
                    out[j, i, k] = s
    return out


def ground(ph, D, xs, ys, th, clear=1.5):
    """How brightly each place of the sheet under and around the board is lit, compared with open places.

    Close to the board and at the bottom of holes the sheet lies partly in shadow. In a photo that shadow
    runs along the edge of the board and would shift it. But other photos see the same place from another
    side, clear of the edge, so the shadow can be measured. D: distance to the board, mm (0 = under it)."""
    ph.paper = np.ones((2, 2)), np.zeros(3)
    k = max(1, int(round(0.1 / (xs[1] - xs[0]))))
    D, xs, ys = np.ascontiguousarray(D[::k, ::k], float), xs[::k], ys[::k]
    g0 = np.array([xs[0], ys[0], xs[1] - xs[0]])
    V = _bottom(D, g0, ph.img, ph.shapes, ph.R, ph.t, ph.its, ph.C, float(ph.lift[0]), th + float(ph.lift[0]), clear)
    j, i = np.nonzero((D > 0) & (np.isfinite(V).sum(2) >= 3))
    if len(j) < 200:
        return
    A = V[j, i].astype(float)
    ok = np.isfinite(A)
    A[~ok] = 0
    G, g = np.ones(len(A)), np.array([np.median(a[m]) if m.sum() > 50 else np.nan for a, m in zip(A.T, ok.T)])
    w = ok & np.isfinite(g)
    g = np.where(np.isfinite(g), g, 1.0)
    for _ in range(12):
        c = w / (1 + ((A - G[:, None] * g) / (0.05 * g)) ** 2)
        G = (c * A * g).sum(1) / np.maximum((c * g * g).sum(1), 1e-9)
        g = (c * A * G[:, None]).sum(0) / np.maximum((c * G[:, None] ** 2).sum(0), 1e-9)
        q = np.quantile(G, 0.9)
        G, g = G / q, np.maximum(g * q, 1e-3)
    M, W = np.zeros(D.shape), np.zeros(D.shape)
    c = c.sum(1)
    M[j, i], W[j, i] = G * c, c
    # small gaps and the strip right at the edge, which is never seen clearly, continue what lies next to them
    out, left = np.ones(D.shape), np.ones(D.shape)
    for s in (0.7, 1.5, 3.0, 6.0, 15.0):
        m, n = cv2.GaussianBlur(M, (0, 0), s), cv2.GaussianBlur(W, (0, 0), s)
        a = np.clip(n / (0.15 * max(np.median(c), 1e-9)), 0, 1)
        out = np.where(n > 1e-9, out - left + left * (a * m / np.maximum(n, 1e-9) + 1 - a), out)
        left = left * (1 - a)
    ph.paper = np.ascontiguousarray(np.clip(out, 0.02, 1.5)), g0


@njit(cache=True, fastmath=True)
def _edge(E, vis, imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, half, iters, span, G, g0):
    """Where exactly an edge runs. E = x, y, direction out of the board (2), curvature (positive: the
    board is on the inside of the curve). Beyond the edge a photo shows the wall, or, from the other
    side, what lies behind. Returns the offset outwards, its 1-sigma, contrast, photos used."""
    nv = len(Rs)
    ex, ey, nx, ny, kap = E[0], E[1], E[2], E[3], E[4]
    up = lift[0] + lift[1] * ex + lift[2] * ey
    th = th + up
    N = 0
    cap = nv * 900
    over = np.zeros(cap, np.int8)
    X = np.empty((cap, 6))              # across, along, across at the lower rim, brightness, blur in mm, light on the sheet
    ptr = np.zeros(nv + 1, np.int64)
    for i in range(nv):
        ptr[i + 1] = N
        if not vis[i]:
            continue
        u, v = _to_pixel(Rs[i], ts[i], its[i], ex, ey)
        ux, vx = _to_pixel(Rs[i], ts[i], its[i], ex + 0.1 * nx, ey + 0.1 * ny)
        uy, vy = _to_pixel(Rs[i], ts[i], its[i], ex - 0.1 * ny, ey + 0.1 * nx)
        a, c, b, d = (ux - u) * 10, (vx - v) * 10, (uy - u) * 10, (vy - v) * 10
        det = abs(a * d - b * c)
        # blur across the edge, mm: size of the gradient of `across` per pixel
        per = np.sqrt(d * d + b * b) / det
        w = per * np.sqrt(max(psf[0] ** 2 + blur[i] + _defocus(Rs[i], ts[i], ex, ey, psf), 0.04))
        if per > 3.2 * np.sqrt(1 / det):
            continue
        reach = span * per
        r = np.ceil(max(abs(a) * reach + abs(b) * half, abs(c) * reach + abs(d) * half)) + 1
        r = min(r, 14.0)
        if u - r < 2 or v - r < 2 or u + r > shapes[i, 1] - 3 or v + r > shapes[i, 0] - 3:
            continue
        for q in range(int(v - r), int(v + r) + 2):
            for p in range(int(u - r), int(u + r) + 2):
                x, y, sx, sy = _to_plane(Rs[i], Cs[i], its[i], p, q)
                dx, dy = x - sx * up - ex, y - sy * up - ey
                along = -ny * dx + nx * dy
                if abs(along) > half or N >= cap:
                    continue
                bx, by = dx + sx * th, dy + sy * th
                if abs(kap) > 1e-6:
                    R = 1 / kap
                    s = 1.0 if R > 0 else -1.0
                    ac = s * np.sqrt((dx + nx * R) ** 2 + (dy + ny * R) ** 2) - R
                    lo = s * np.sqrt((bx + nx * R) ** 2 + (by + ny * R) ** 2) - R
                else:
                    ac, lo = nx * dx + ny * dy, nx * bx + ny * by
                if abs(ac) > reach:
                    continue
                X[N, 0], X[N, 1], X[N, 2], X[N, 4] = ac, along, lo, w
                X[N, 5] = _look_up(G, g0, ex + bx, ey + by)
                X[N, 3], over[N] = _value(imgs[i, q, p])
                N += 1
        ptr[i + 1] = N
    m = 7
    A, rhs, G = np.zeros((m, m)), np.zeros(m), np.zeros(m)
    B, dB = np.zeros((N, m)), np.zeros((N, m))
    wt, res = np.ones(N), np.zeros(N)
    off, H, used, con = 0.0, 0.0, 0, 0.0
    for it in range(iters):
        H = g = 0.0
        used = 0
        con = 0.0
        h = 0.02 * (X[0, 4] if N else 1.0)
        for i in range(nv):
            i0, i1 = ptr[i], ptr[i + 1]
            if i1 - i0 < 16:
                continue
            wl = 0.0
            for q in range(i0, i1):
                for z in range(2):
                    o = off + (h if z else 0.0)
                    t = 0.5 - 0.5 * erf((X[q, 0] - o) / X[q, 4] * 0.70710678)
                    l = 0.5 - 0.5 * erf((X[q, 2] - o) / X[q, 4] * 0.70710678) if X[q, 2] < X[q, 0] else 0.0
                    wall = (1 - t) * l
                    pap = (1 - t) * (1 - l) * X[q, 5]
                    al, ac = X[q, 1] / half, X[q, 0] / (4 * X[q, 4])
                    T = B if z == 0 else dB
                    T[q, 0], T[q, 1], T[q, 2], T[q, 3], T[q, 4], T[q, 5] = t, t * al, wall, pap, pap * ac, t * ac
                    deep = min(max((X[q, 0] - o) / max(X[q, 0] - X[q, 2], 1e-6), 0.0), 1.0)
                    T[q, 6] = wall * (deep - 0.5)          # the wall gets darker further down
                    wl += wall
                for z in range(m):
                    dB[q, z] = (dB[q, z] - B[q, z]) / h
            sg = 0.0
            for rep in range(3 if it == 0 else 1):
                A[:] = 0; rhs[:] = 0
                for q in range(i0, i1):
                    for a in range(m):
                        bw = B[q, a] * wt[q]
                        rhs[a] += bw * X[q, 3]
                        for b in range(a + 1):
                            A[a, b] += bw * B[q, b]
                for a in range(m):
                    A[a, a] += 1e-6 + (0.02 if a in (1, 4, 5, 6) else 0.0)
                _solve(A, rhs, m)
                s2 = sw = 0.0
                for q in range(i0, i1):
                    r = X[q, 3]
                    for a in range(m):
                        r -= B[q, a] * rhs[a]
                    res[q] = r
                    s2 += wt[q] * r * r; sw += wt[q]
                sg = max(np.sqrt(s2 / max(sw - 5, 3)), 0.004)
                for q in range(i0, i1):
                    wt[q] = 1 / (1 + (res[q] / (3 * sg)) ** 2)
                    if over[q] * res[q] < 0:
                        wt[q] = 0.0
            G[:] = 0
            for q in range(i0, i1):
                d = 0.0
                for a in range(m):
                    d += dB[q, a] * rhs[a]
                dB[q, 0] = d
                for a in range(m):
                    G[a] += B[q, a] * wt[q] * d
            for a in range(m):
                s = G[a]
                for k in range(a):
                    s -= A[a, k] * G[k]
                G[a] = s / A[a, a]
            for a in range(m - 1, -1, -1):
                s = G[a]
                for k in range(a + 1, m):
                    s -= A[k, a] * G[k]
                G[a] = s / A[a, a]
            hh = gg = 0.0
            for q in range(i0, i1):
                d = dB[q, 0]
                for a in range(m):
                    d -= B[q, a] * G[a]
                hh += wt[q] * d * d
                gg += wt[q] * d * res[q]
            # No drawing is exact to better than a small share of the blur, so a photo with much contrast must
            # not outvote the others, and one that disagrees with them (a shadow, a reflection) counts less.
            e = gg / max(hh, 1e-12)
            fl = 0.06
            if wl > 0.02 * (i1 - i0):
                # Where the wall shows, the picture has two edges, and the lower one also depends on the thickness
                # and on the shadow at the foot of the wall. Trust it as far as the upper one stands out.
                a, b = abs(rhs[0] - rhs[2]), abs(rhs[2] - rhs[3])
                fl /= max(a / (a + b + 1e-9), 0.05) ** 2
            va = sg ** 2 / max(hh, 1e-12) + (fl * X[i0, 4]) ** 2
            if it > 2:
                va *= 1 + e * e / (6 * va)
            H += 1 / va; g += e / va
            used += 1
            con += abs(rhs[0] - rhs[3]) / sg
        if used < 4 or H <= 0:
            return 0.0, 9.0, 0.0, used
        step = min(max(g / H, -1.2 * X[0, 4]), 1.2 * X[0, 4])
        off += step
        if abs(step) < 1e-5:
            break
    return off, np.sqrt(1 / H), con / used, used


@njit(cache=True, parallel=True)
def _edges(E, vis, imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, half, iters, span, G, g0):
    out = np.zeros((len(E), 4))
    for k in prange(len(E)):
        a, b, c, d = _edge(E[k], vis[k], imgs, shapes, Rs, ts, its, Cs, lift, psf, blur, th, half, iters, span, G, g0)
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = a, b, c, d
    return out


def edges(ph, E, vis, th, half=0.5, iters=12, span=3.5):
    return _edges(np.asarray(E, float), vis, *ph.args(), th, half, iters, span, *ph.paper)
