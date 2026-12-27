"""A flat plate as an exact solid: sharp outline, truly round holes, closed and watertight."""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree


def ring(S, grow=0.0, tol=0.0004, most=0.12):
    """Outline of a shape as points, counter-clockwise. `tol` is how far a chord may cut a curve, and
    curves are drawn half inside, half outside, so size and area stay right."""
    x, y, a, b, r, ang = S
    a, b, r = a + grow, b + grow, max(r + grow, 0.0) if r > 0 else 0.0
    pts = []
    if r > 1e-6:
        step = 2 * np.arccos(max(1 - 2 * tol / r, 0.0))
        n = int(np.clip(np.ceil(np.pi / 2 / step), 12, 90))
        t = np.linspace(0, np.pi / 2, n + 1)
        e = r / np.cos((t[1] - t[0]) / 2) ** 0.5
        arc = np.column_stack([np.cos(t), np.sin(t)]) * e
        for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
            q = arc @ np.array([[c, s], [-s, c]]) + [sx * (a - r), sy * (b - r)]
            pts.append(q)
    else:
        pts.append(np.array([[a, b], [-a, b], [-a, -b], [a, -b]], float))
    P = np.concatenate(pts)
    keep = np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 1e-7
    P = divide(P[keep], most)
    c, s = np.cos(ang), np.sin(ang)
    return P @ np.array([[c, s], [-s, c]]) + [x, y]


def divide(P, most):
    """Split long sides of a closed line."""
    out = []
    for p, q in zip(P, np.roll(P, -1, 0)):
        n = max(int(np.ceil(np.linalg.norm(q - p) / most)), 1)
        out.append(p + (q - p) * np.arange(n)[:, None] / n)
    return np.concatenate(out)


def area(P):
    q = np.roll(P, -1, 0)
    return 0.5 * float((P[:, 0] * q[:, 1] - P[:, 1] * q[:, 0]).sum())


@njit(cache=True, parallel=True)
def crossings(X, A, B):
    """How many of the segments A-B lie to the right of each point: odd means inside."""
    out = np.zeros(len(X), np.int64)
    for i in prange(len(X)):
        x, y, n = X[i, 0], X[i, 1], 0
        for k in range(len(A)):
            y0, y1 = A[k, 1], B[k, 1]
            if (y0 > y) != (y1 > y) and x < A[k, 0] + (y - y0) / (y1 - y0) * (B[k, 0] - A[k, 0]):
                n += 1
        out[i] = n
    return out


def inside(X, loops):
    A = np.concatenate(loops)
    B = np.concatenate([np.roll(l, -1, 0) for l in loops])
    return crossings(np.asarray(X, float), A, B) % 2 == 1


def offset(P, d):
    """Closed line moved sideways by d, to its left (into a counter-clockwise outline)."""
    q = np.roll(P, -1, 0) - P
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    n = np.column_stack([-q[:, 1], q[:, 0]])
    m = n + np.roll(n, 1, 0)
    m /= np.maximum((m * m).sum(1, keepdims=True) / 2, 0.5)
    return P + m * d


def mesh2d(loops, free, clear):
    """Triangles between closed lines. `free` points are used where they keep `clear` away from the
    lines. Lines are split until every side is an edge of the triangulation.
    Returns points, triangles, and the point numbers along each line."""
    loops = [np.asarray(l, float) for l in loops]
    for _ in range(12):
        L = np.concatenate(loops)
        gap = np.concatenate([np.linalg.norm(np.roll(l, -1, 0) - l, axis=1) for l in loops])
        F = free
        if len(F):
            d, j = cKDTree(np.concatenate([L, (L + np.concatenate([np.roll(l, -1, 0) for l in loops])) / 2])).query(F)
            F = F[d > np.maximum(clear, 0.75 * gap[j % len(L)])]
        P = np.vstack([L, F]) if len(F) else L
        T = Delaunay(P, qhull_options="Qbb Qc Qz Q12").simplices
        n = len(P)
        e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        have = np.unique(e[:, 0].astype(np.int64) * n + e[:, 1])
        ok, a, new, idx = True, 0, [], []
        for l in loops:
            i = a + np.arange(len(l))
            k = np.sort(np.column_stack([i, np.roll(i, -1)]), axis=1).astype(np.int64)
            miss = ~np.isin(k[:, 0] * n + k[:, 1], have)
            idx.append(i)
            a += len(l)
            if miss.any():
                ok = False
                q = np.repeat(l, 1 + miss, axis=0)
                w = np.cumsum(1 + miss) - 1
                q[w[miss]] = ((l + np.roll(l, -1, 0)) / 2)[miss]
                l = q
            new.append(l)
        if ok:
            break
        loops = new
    else:
        raise RuntimeError("the outline crosses itself")
    # what the lines separate is inside or outside as a whole; asking each triangle by itself goes wrong
    # for the slivers without area between points of a straight line
    m = len(T)
    e = np.sort(np.stack([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]], 1), axis=2).astype(np.int64)
    key = e[:, :, 0] * n + e[:, :, 1]
    line = np.concatenate([np.sort(np.column_stack([i, np.roll(i, -1)]), axis=1) for i in idx]).astype(np.int64)
    fence = np.isin(key, line[:, 0] * n + line[:, 1])
    who, side = np.repeat(np.arange(m), 3), key.ravel()
    order = np.argsort(side, kind="stable")
    who, side, open_ = who[order], side[order], ~fence.ravel()[order]
    k = np.nonzero((side[1:] == side[:-1]) & open_[1:])[0]
    lab = connected_components(coo_matrix((np.ones(len(k)), (who[k], who[k + 1])), shape=(m, m)), directed=False)[1]
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    s = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    order = np.argsort(np.abs(s), kind="stable")
    big = np.zeros(lab.max() + 1, int)
    big[lab[order]] = order                 # the largest triangle of each piece
    good = inside((a + b + c)[big] / 3, loops)
    # and whatever reaches the rim of the triangulation other than along a line is outside
    alone = np.ones(len(side), bool)
    alone[k] = alone[k + 1] = False
    good[lab[who[alone & open_]]] = False
    T = T[good[lab]]
    return P, T, idx


def plate(outline, cuts, th, soft=(), free=None, spacing=0.3, skin=0.03, open_=()):
    """Solid between z = -th and z = 0.

    outline: closed line; cuts: closed lines of everything that goes right through; soft: closed lines
    drawn on the top face only (pads); open_: closed lines where something stands on the top face,
    left open there so that it can be joined on. Returns V, F, part of each vertex (0 top, 1 wall,
    2 underside), and the vertex numbers around each `open_` line."""
    outline = outline if area(outline) > 0 else outline[::-1]
    cuts = [c[::-1] if area(c) > 0 else c for c in cuts]
    open_ = [c[::-1] if area(c) > 0 else c for c in open_]
    hard = [outline, *cuts, *open_]
    if free is None:
        lo, hi = outline.min(0), outline.max(0)
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0], spacing), np.arange(lo[1], hi[1], spacing))
        free = np.column_stack([gx.ravel(), gy.ravel()])
        free[:, 0] += np.tile(np.array([0, spacing / 2]), len(gy))[:len(gy)].repeat(gx.shape[1])
    # a thin rim beside each edge keeps shading and colour from bleeding over it
    rims = [offset(l, skin) for l in hard]
    P0 = free[inside(free, hard)]
    S = np.concatenate([*rims, *soft]) if len(soft) else np.concatenate(rims)
    S = S[inside(S, hard)]
    d = cKDTree(np.concatenate(hard)).query(S)[0]
    S = S[d > 0.6 * skin]
    if len(P0):
        P0 = P0[cKDTree(S).query(P0)[0] > 0.35 * spacing]
    top, T, idx = mesh2d(hard, np.vstack([S, P0]), 0.6 * skin)
    k = 1 + len(cuts)
    walls = [top[i] for i in idx[:k]]
    g = max(spacing * 6, 2.0)
    lo, hi = outline.min(0), outline.max(0)
    gx, gy = np.meshgrid(np.arange(lo[0] + g / 2, hi[0], g), np.arange(lo[1] + g / 2, hi[1], g))
    B = np.column_stack([gx.ravel(), gy.ravel()])
    R = np.concatenate([offset(l, skin) for l in walls])
    B = np.vstack([R[inside(R, walls)], B[inside(B, walls)]])
    low, Tb, ib = mesh2d(walls, B, 0.6 * skin)
    if any(len(a) != len(b) for a, b in zip(idx, ib)):
        # the underside needed finer sides: use its lines for the top as well
        return plate(low[ib[0]], [low[i] for i in ib[1:]], th, soft, free, spacing, skin, open_)
    n0 = len(top)
    V = [np.column_stack([top, np.zeros(n0)])]
    F, part = [T], [np.zeros(n0, int)]
    n = n0
    nb = len(low)
    V.append(np.column_stack([low, np.full(nb, -th)]))
    lp = np.full(nb, 2)
    for i in ib:
        lp[i] = 1
    part.append(lp)
    Tb = Tb[:, ::-1] + n
    # let every underside triangle start at a vertex that belongs to the underside alone
    first = np.argmax(np.concatenate(part)[Tb] == 2, axis=1)
    F.append(np.stack([Tb[np.arange(len(Tb)), (first + s) % 3] for s in range(3)], 1))
    n += nb
    for t, b in zip(idx[:k], ib):
        b = b + n0
        m = np.arange(len(t)) + n
        V.append(np.column_stack([top[t], np.full(len(t), -min(skin, th / 4))]))
        part.append(np.ones(len(t), int))
        n += len(t)
        for u, l in ((t, m), (m, b)):
            u1, l1 = np.roll(u, -1), np.roll(l, -1)
            F += [np.column_stack([l, l1, u1]), np.column_stack([l, u1, u])]
    return np.concatenate(V), np.concatenate(F), np.concatenate(part), idx[k:]
