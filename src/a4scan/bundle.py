"""Bundle adjustment with the A4 sheet built in.

Solved jointly: lens (per camera group), camera pose plus small per-photo focal and
principal point changes (autofocus breathing, optical stabiliser), the real shape of
the sheet, and every tracked 3D point. The result carries a full covariance, which is
where the stated +/- on dimensions comes from.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, njit, prange

from .geometry import N_INTR, rodrigues
from .paper import BLOOM, N_SHEET, project1, sheet_point

CAM = 9     # rotation vector, translation, focal scale, principal point offset


@dataclass
class Problem:
    cam: np.ndarray        # N x 9
    group: np.ndarray      # N -> camera group
    intr: np.ndarray       # G x 8
    sheet: np.ndarray      # see paper.py
    X: np.ndarray          # M x 3
    obs_c: np.ndarray      # K: camera index, sorted by point
    obs_p: np.ndarray      # K: point index
    obs_uv: np.ndarray     # K x 2
    edge_c: np.ndarray     # E: camera index
    edge: np.ndarray       # E x 7: edge, s, x, y, nx, ny, blur
    size: np.ndarray       # G x 2 image width, height
    sheet_sigma: tuple = (0.5, 0.5)
    sheet_size: tuple = (297.0, 210.0)
    px_point: float = 0.7
    px_edge: float = 0.35
    curl_sigma: float = 1.0
    curl_mean: np.ndarray | float = 0.0   # expected heights of the 24 nodes along the sheet edge
    df_sigma: float = 0.006
    dc_sigma: float = 0.004   # of image width
    f0: np.ndarray | None = None
    f_sigma: float = 0.25
    free_lens: bool = True
    obs_px: np.ndarray | None = None   # K: accuracy of each point observation, instead of px_point

    @property
    def px(self):
        return np.full(len(self.obs_c), self.px_point) if self.obs_px is None else self.obs_px


@njit(cache=True, fastmath=True)
def cam_intr(intr, c):
    o = intr.copy()
    o[0] = intr[0] * (1 + c[6])
    o[1] = intr[1] + c[7]
    o[2] = intr[2] + c[8]
    return o


@njit(cache=True)
def _proj(c, intr, X, Y, Z):
    return project1(rodrigues(c[:3]), c[3:6], cam_intr(intr, c), X, Y, Z)


HC = np.array([1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3, 1e-6, 1e-2, 1e-2])
HI = np.array([1e-2, 1e-2, 1e-2, 1e-5, 1e-5, 1e-5, 1e-6, 1e-6])


@njit(cache=True, parallel=True)
def point_residuals(cam, group, intr, X, oc, op, uv):
    r = np.empty((len(oc), 2))
    for k in prange(len(oc)):
        c = cam[oc[k]]
        u, v = _proj(c, intr[group[oc[k]]], X[op[k], 0], X[op[k], 1], X[op[k], 2])
        r[k, 0], r[k, 1] = u - uv[k, 0], v - uv[k, 1]
    return r


@njit(cache=True, parallel=True)
def edge_residuals(cam, group, intr, q, ec, E):
    r = np.empty(len(ec))
    for k in prange(len(ec)):
        X, Y, Z = sheet_point(q, int(E[k, 0]), E[k, 1])
        u, v = _proj(cam[ec[k]], intr[group[ec[k]]], X, Y, Z)
        r[k] = (u - E[k, 2]) * E[k, 4] + (v - E[k, 3]) * E[k, 5] + q[BLOOM] * E[k, 6]
    return r


@njit(cache=True, parallel=True)
def _point_jac(cam, group, intr, X, oc, op):
    K = len(oc)
    Jc, Ji, Jx = np.empty((K, 2, CAM)), np.empty((K, 2, N_INTR)), np.empty((K, 2, 3))
    for k in prange(K):
        c = cam[oc[k]].copy()
        it = intr[group[oc[k]]].copy()
        x = X[op[k]].copy()
        for a in range(CAM):
            o = c[a]
            c[a] = o + HC[a]; u1, v1 = _proj(c, it, x[0], x[1], x[2])
            c[a] = o - HC[a]; u0, v0 = _proj(c, it, x[0], x[1], x[2])
            c[a] = o
            Jc[k, 0, a], Jc[k, 1, a] = (u1 - u0) / (2 * HC[a]), (v1 - v0) / (2 * HC[a])
        for a in range(N_INTR):
            o = it[a]
            it[a] = o + HI[a]; u1, v1 = _proj(c, it, x[0], x[1], x[2])
            it[a] = o - HI[a]; u0, v0 = _proj(c, it, x[0], x[1], x[2])
            it[a] = o
            Ji[k, 0, a], Ji[k, 1, a] = (u1 - u0) / (2 * HI[a]), (v1 - v0) / (2 * HI[a])
        for a in range(3):
            o = x[a]
            x[a] = o + 1e-3; u1, v1 = _proj(c, it, x[0], x[1], x[2])
            x[a] = o - 1e-3; u0, v0 = _proj(c, it, x[0], x[1], x[2])
            x[a] = o
            Jx[k, 0, a], Jx[k, 1, a] = (u1 - u0) / 2e-3, (v1 - v0) / 2e-3
    return Jc, Ji, Jx


@njit(cache=True, parallel=True)
def _edge_jac(cam, group, intr, q, ec, E):
    K = len(ec)
    J = np.zeros((K, CAM + N_INTR + N_SHEET))
    for k in prange(K):
        c = cam[ec[k]].copy()
        it = intr[group[ec[k]]].copy()
        qq = q.copy()
        e, s, nx, ny = int(E[k, 0]), E[k, 1], E[k, 4], E[k, 5]
        X, Y, Z = sheet_point(qq, e, s)
        for a in range(CAM):
            o = c[a]
            c[a] = o + HC[a]; u1, v1 = _proj(c, it, X, Y, Z)
            c[a] = o - HC[a]; u0, v0 = _proj(c, it, X, Y, Z)
            c[a] = o
            J[k, a] = ((u1 - u0) * nx + (v1 - v0) * ny) / (2 * HC[a])
        for a in range(N_INTR):
            o = it[a]
            it[a] = o + HI[a]; u1, v1 = _proj(c, it, X, Y, Z)
            it[a] = o - HI[a]; u0, v0 = _proj(c, it, X, Y, Z)
            it[a] = o
            J[k, CAM + a] = ((u1 - u0) * nx + (v1 - v0) * ny) / (2 * HI[a])
        J[k, CAM + N_INTR + BLOOM] = E[k, 6]
        for a in range(BLOOM):
            o = qq[a]
            qq[a] = o + 1e-3; X, Y, Z = sheet_point(qq, e, s); u1, v1 = _proj(c, it, X, Y, Z)
            qq[a] = o - 1e-3; X, Y, Z = sheet_point(qq, e, s); u0, v0 = _proj(c, it, X, Y, Z)
            qq[a] = o
            J[k, CAM + N_INTR + a] = ((u1 - u0) * nx + (v1 - v0) * ny) / 2e-3
    return J


@njit(cache=True, parallel=True, fastmath=True)
def _accumulate(S, g, Vinv, gx, start, oc, group, Jc, Ji, Jx, r, w, N, G, lam, nt):
    """Add point observations to the reduced normal equations (Schur complement)."""
    M, D = len(start) - 1, S.shape[0]
    Sp, gp = np.zeros((nt, D, D)), np.zeros((nt, D))
    for th in prange(nt):
        St, gt = Sp[th], gp[th]
        slot = np.empty(G, np.int64)
        for p in range(th, M, nt):
            a, b = start[p], start[p + 1]
            m = b - a
            V, bx = np.zeros((3, 3)), np.zeros(3)
            Vinv[p] = 0
            gx[p] = 0
            if m == 0:
                continue
            slot[:] = -1
            ng = 0
            for k in range(a, b):
                if slot[group[oc[k]]] < 0:
                    slot[group[oc[k]]] = ng
                    ng += 1
                for i in range(2):
                    for c in range(3):
                        bx[c] += w[k] * Jx[k, i, c] * r[k, i]
                        for d in range(3):
                            V[c, d] += w[k] * Jx[k, i, c] * Jx[k, i, d]
            for c in range(3):
                V[c, c] = V[c, c] * (1 + lam) + 1e-9
            c00 = V[1, 1] * V[2, 2] - V[1, 2] * V[2, 1]
            c01 = V[1, 2] * V[2, 0] - V[1, 0] * V[2, 2]
            c02 = V[1, 0] * V[2, 1] - V[1, 1] * V[2, 0]
            det = V[0, 0] * c00 + V[0, 1] * c01 + V[0, 2] * c02
            Vi = np.empty((3, 3))
            Vi[0, 0] = c00 / det; Vi[1, 0] = c01 / det; Vi[2, 0] = c02 / det
            Vi[0, 1] = Vi[1, 0]; Vi[0, 2] = Vi[2, 0]
            Vi[1, 1] = (V[0, 0] * V[2, 2] - V[0, 2] * V[2, 0]) / det
            Vi[2, 1] = (V[0, 1] * V[2, 0] - V[0, 0] * V[2, 1]) / det
            Vi[1, 2] = Vi[2, 1]
            Vi[2, 2] = (V[0, 0] * V[1, 1] - V[0, 1] * V[1, 0]) / det
            for c in range(3):
                gx[p, c] = bx[c]
                for d in range(3):
                    Vinv[p, c, d] = Vi[c, d]
            n = m * CAM + ng * N_INTR
            idx = np.empty(n, np.int64)
            W = np.zeros((n, 3))
            for j in range(m):
                k = a + j
                gk = group[oc[k]]
                o1, o2 = j * CAM, m * CAM + slot[gk] * N_INTR
                b1, b2 = oc[k] * CAM, N * CAM + gk * N_INTR
                for c in range(CAM):
                    idx[o1 + c] = b1 + c
                    u0, u1 = w[k] * Jc[k, 0, c], w[k] * Jc[k, 1, c]
                    gt[b1 + c] += u0 * r[k, 0] + u1 * r[k, 1]
                    for d in range(CAM):
                        St[b1 + c, b1 + d] += u0 * Jc[k, 0, d] + u1 * Jc[k, 1, d]
                    for d in range(N_INTR):
                        v = u0 * Ji[k, 0, d] + u1 * Ji[k, 1, d]
                        St[b1 + c, b2 + d] += v
                        St[b2 + d, b1 + c] += v
                    for d in range(3):
                        W[o1 + c, d] = u0 * Jx[k, 0, d] + u1 * Jx[k, 1, d]
                for c in range(N_INTR):
                    idx[o2 + c] = b2 + c
                    u0, u1 = w[k] * Ji[k, 0, c], w[k] * Ji[k, 1, c]
                    gt[b2 + c] += u0 * r[k, 0] + u1 * r[k, 1]
                    for d in range(N_INTR):
                        St[b2 + c, b2 + d] += u0 * Ji[k, 0, d] + u1 * Ji[k, 1, d]
                    for d in range(3):
                        W[o2 + c, d] += u0 * Jx[k, 0, d] + u1 * Jx[k, 1, d]
            for c in range(n):
                y0 = W[c, 0] * Vi[0, 0] + W[c, 1] * Vi[1, 0] + W[c, 2] * Vi[2, 0]
                y1 = W[c, 0] * Vi[0, 1] + W[c, 1] * Vi[1, 1] + W[c, 2] * Vi[2, 1]
                y2 = W[c, 0] * Vi[0, 2] + W[c, 1] * Vi[1, 2] + W[c, 2] * Vi[2, 2]
                ic = idx[c]
                gt[ic] -= y0 * bx[0] + y1 * bx[1] + y2 * bx[2]
                for d in range(n):
                    St[ic, idx[d]] -= y0 * W[d, 0] + y1 * W[d, 1] + y2 * W[d, 2]
    for th in range(nt):
        S += Sp[th]
        g += gp[th]


@njit(cache=True)
def _back(dx, dc, Vinv, gx, start, oc, group, Jc, Ji, Jx, w, N):
    for p in range(len(start) - 1):
        v = gx[p].copy()
        for k in range(start[p], start[p + 1]):
            b, gb = oc[k] * CAM, N * CAM + group[oc[k]] * N_INTR
            for i in range(2):
                s = 0.0
                for c in range(CAM):
                    s += Jc[k, i, c] * dc[b + c]
                for c in range(N_INTR):
                    s += Ji[k, i, c] * dc[gb + c]
                for d in range(3):
                    v[d] += w[k] * Jx[k, i, d] * s
        dx[p] = -(Vinv[p] @ v)


def _priors(P: Problem):
    """Diagonal Gaussian priors: (index, value, target, sigma) plus curl smoothness."""
    N, G = len(P.cam), len(P.intr)
    base = N * CAM
    idx, tgt, sig = [], [], []
    for i in range(N):
        wpx = P.size[P.group[i], 0]
        idx += [i * CAM + 6, i * CAM + 7, i * CAM + 8]
        tgt += [0, 0, 0]
        sig += [P.df_sigma, P.dc_sigma * wpx, P.dc_sigma * wpx]
    tight = 1e-6
    for g in range(G):
        w, h = P.size[g]
        b = base + g * N_INTR
        idx += list(range(b, b + N_INTR))
        tgt += [P.f0[g], w / 2 - 0.5, h / 2 - 0.5, 0, 0, 0, 0, 0]
        sig += [P.f_sigma * P.f0[g], 0.02 * w, 0.02 * w]
        sig += [0.3, 0.6, 0.6, 0.003, 0.003] if P.free_lens else [tight] * 5
    b = base + G * N_INTR
    idx += list(range(b, b + N_SHEET))
    tgt += [P.sheet_size[0], P.sheet_size[1], *(np.zeros(24) + P.curl_mean), 0]
    sig += [P.sheet_sigma[0], P.sheet_sigma[1]] + [P.curl_sigma] * 24 + [0.3]
    return np.array(idx), np.array(tgt, float), np.array(sig, float)


def _flat(P):
    return np.concatenate([P.cam.ravel(), P.intr.ravel(), P.sheet])


def _unflat(P, v):
    N, G = len(P.cam), len(P.intr)
    a, b = N * CAM, N * CAM + G * N_INTR
    return v[:a].reshape(N, CAM), v[a:b].reshape(G, N_INTR), v[b:]


def _cost(P, v, X, idx, tgt, sig):
    cam, intr, q = _unflat(P, v)
    r = point_residuals(cam, P.group, intr, X, P.obs_c, P.obs_p, P.obs_uv) / P.px[:, None]
    e = edge_residuals(cam, P.group, intr, q, P.edge_c, P.edge) / P.px_edge
    r2, e2 = (r ** 2).sum(1), e ** 2
    pr = (v[idx] - tgt) / sig
    # Cauchy losses: one stray match or occluded edge must not bend the solution
    c = 4.0 * np.log1p(r2 / 4.0).sum() + 4.0 * np.log1p(e2 / 4.0).sum() + (pr ** 2).sum()
    return c, r, e, 1 / (1 + r2 / 4.0), 1 / (1 + e2 / 4.0), pr


def _normal(P, v, X, r, e, wr, we, idx, sig, pr, start, lam):
    N, G = len(P.cam), len(P.intr)
    D = len(v)
    cam, intr, q = _unflat(P, v)
    S, g = np.zeros((D, D)), np.zeros(D)
    M = len(X)
    Vinv, gx = np.zeros((M, 3, 3)), np.zeros((M, 3))
    if len(P.obs_c):
        Jc, Ji, Jx = _point_jac(cam, P.group, intr, X, P.obs_c, P.obs_p)
        w = P.px[:, None, None]
        Jc /= w; Ji /= w; Jx /= w
        _accumulate(S, g, Vinv, gx, start, P.obs_c, P.group, Jc, Ji, Jx, r, wr, N, G, lam, get_num_threads())
    else:
        Jc, Ji, Jx = np.zeros((0, 2, CAM)), np.zeros((0, 2, N_INTR)), np.zeros((0, 2, 3))
    if len(P.edge_c):
        J = _edge_jac(cam, P.group, intr, q, P.edge_c, P.edge) / P.px_edge
        for i in range(N):
            k = np.nonzero(P.edge_c == i)[0]
            if not len(k):
                continue
            col = np.r_[i * CAM:(i + 1) * CAM,
                        N * CAM + P.group[i] * N_INTR:N * CAM + (P.group[i] + 1) * N_INTR,
                        D - N_SHEET:D]
            Jw = J[k] * we[k][:, None]
            S[np.ix_(col, col)] += J[k].T @ Jw
            g[col] += Jw.T @ e[k]
    S[idx, idx] += 1 / sig ** 2
    g[idx] += pr / sig
    # neighbouring heights along an edge should agree unless the pictures say otherwise
    b = D - N_SHEET
    ks = 1 / (0.8 * P.curl_sigma) ** 2
    for a, c in _curl_pairs():
        d = v[b + a] - v[b + c]
        S[b + a, b + a] += ks; S[b + c, b + c] += ks
        S[b + a, b + c] -= ks; S[b + c, b + a] -= ks
        g[b + a] += ks * d; g[b + c] -= ks * d
    return S, g, Vinv, gx, Jc, Ji, Jx


def _curl_pairs():
    out = []
    for e in range(4):
        chain = [2 + e] + [6 + 5 * e + k for k in range(5)] + [2 + (e + 1) % 4]
        out += list(zip(chain[:-1], chain[1:]))
    return out


def _curl_cost(P, v):
    b = len(v) - N_SHEET
    ks = 1 / (0.8 * P.curl_sigma) ** 2
    return sum(ks * (v[b + a] - v[b + c]) ** 2 for a, c in _curl_pairs())


def solve(P: Problem, iters=30, tol=1e-6, verbose=False):
    """Levenberg-Marquardt. Updates P in place and returns a summary dict."""
    idx, tgt, sig = _priors(P)
    start = np.searchsorted(P.obs_p, np.arange(len(P.X) + 1)) if len(P.obs_c) else np.zeros(len(P.X) + 1, np.int64)
    v, X, lam = _flat(P), P.X.copy(), 1e-4
    c, r, e, wr, we, pr = _cost(P, v, X, idx, tgt, sig)
    c += _curl_cost(P, v)
    for it in range(iters):
        ok = False
        for _ in range(8):
            S, g, Vinv, gx, Jc, Ji, Jx = _normal(P, v, X, r, e, wr, we, idx, sig, pr, start, lam)
            d = np.sqrt(np.maximum(np.diag(S), 1e-12))
            A = S / d[:, None] / d[None] + lam * np.eye(len(d))
            try:
                dv = -np.linalg.solve(A, g / d) / d
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            dX = np.zeros_like(X)
            if len(P.obs_c):
                _back(dX, dv, Vinv, gx, start, P.obs_c, P.group, Jc, Ji, Jx, wr, len(P.cam))
            n = _cost(P, v + dv, X + dX, idx, tgt, sig)
            cn = n[0] + _curl_cost(P, v + dv)
            if np.isfinite(cn) and cn < c:
                ok = True
                break
            lam *= 8
        if not ok:
            break
        gain = (c - cn) / c
        v, X, c = v + dv, X + dX, cn
        _, r, e, wr, we, pr = n
        lam = max(lam / 6, 1e-10)
        if verbose:
            print(f"  ba {it}: cost {c:.1f} lam {lam:.1e}")
        if gain < tol:
            break
    P.cam, P.intr, P.sheet = (a.copy() for a in _unflat(P, v))
    P.X = X
    rp = np.sqrt((r ** 2).sum(1)) * P.px
    return dict(cost=float(c), point_px=rp, edge_px=e * P.px_edge,
                point_rms=float(np.sqrt(np.mean(rp[rp < 3] ** 2))) if (rp < 3).any() else 0.0,
                edge_rms=float(np.sqrt(np.mean((e * P.px_edge)[np.abs(e) < 6] ** 2))) if len(e) else 0.0)


def covariance(P: Problem):
    """Covariance of cameras, lens and sheet, rescaled by the observed misfit."""
    idx, tgt, sig = _priors(P)
    start = np.searchsorted(P.obs_p, np.arange(len(P.X) + 1)) if len(P.obs_c) else np.zeros(len(P.X) + 1, np.int64)
    v = _flat(P)
    _, r, e, wr, we, pr = _cost(P, v, P.X, idx, tgt, sig)
    S = _normal(P, v, P.X, r, e, wr, we, idx, sig, pr, start, 0.0)[0]
    d = np.sqrt(np.maximum(np.diag(S), 1e-12))
    C = np.linalg.inv(S / d[:, None] / d[None] + 1e-12 * np.eye(len(d))) / d[:, None] / d[None]
    return C
