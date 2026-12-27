"""Finding the A4 sheet in a picture and locating its edges to sub-pixel precision."""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from numba import njit, prange

from .geometry import SRGB_LUT, distort, paper_corners, rodrigues, rotvec

# Shape of the sheet: [W, H, 4 corner heights, 5 interior edge heights x 4 edges, bloom].
# "bloom": phones brighten and sharpen pictures, which pushes the edge of white paper
# outwards by an amount proportional to the local blur. It differs per phone, so it is
# solved for (pixels of shift per pixel of blur) instead of being ignored.
# Edge e runs from corner e to corner e+1. Heights let curled corners be measured
# instead of silently corrupting the scale.
NODE_S = np.array([0.0, 0.08, 0.2, 0.5, 0.8, 0.92, 1.0])
N_SHEET = 27
BLOOM = 26


def sheet_params(w, h):
    q = np.zeros(N_SHEET)
    q[0], q[1] = w, h
    return q


@njit(cache=True)
def _node_z(q, e, k):
    if k == 0:
        return q[2 + e]
    if k == 6:
        return q[2 + (e + 1) % 4]
    return q[6 + 5 * e + k - 1]


@njit(cache=True)
def sheet_point(q, e, s):
    """World point at fraction s along sheet edge e, following any curl.

    The paper itself does not stretch, so a lifted edge has a shorter footprint."""
    L = q[0] if e % 2 == 0 else q[1]
    k = 0
    while k < 5 and s > NODE_S[k + 1]:
        k += 1
    a = (s - NODE_S[k]) / (NODE_S[k + 1] - NODE_S[k])
    z0, z1 = _node_z(q, e, k), _node_z(q, e, k + 1)
    z = z0 + a * (z1 - z0)
    c = 0.0
    if s >= 0.5:
        for i in range(3, k + 1):
            ds = (NODE_S[i + 1] - NODE_S[i]) * L
            dz = _node_z(q, e, i + 1) - _node_z(q, e, i)
            c -= dz * dz / (2 * ds) * (a if i == k else 1.0)
    else:
        for i in range(k, 3):
            ds = (NODE_S[i + 1] - NODE_S[i]) * L
            dz = _node_z(q, e, i + 1) - _node_z(q, e, i)
            c += dz * dz / (2 * ds) * ((1 - a) if i == k else 1.0)
    u = (s - 0.5) * L + c
    hw, hh = q[0] / 2, q[1] / 2
    if e == 0:
        return u, -hh, z
    if e == 1:
        return hw, u, z
    if e == 2:
        return -u, hh, z
    return -hw, -u, z


@njit(cache=True, fastmath=True)
def project1(R, t, intr, X, Y, Z):
    xc = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z + t[0]
    yc = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z + t[1]
    zc = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z + t[2]
    if zc < 1e-3:
        return -1e6, -1e6
    x, y = distort(xc / zc, yc / zc, intr[3], intr[4], intr[5], intr[6], intr[7])
    return intr[0] * x + intr[1], intr[0] * y + intr[2]


@njit(cache=True, fastmath=True)
def _phi(x):
    # normal CDF, Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7)
    z = abs(x) * 0.7071067811865476
    t = 1 / (1 + 0.3275911 * z)
    e = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
             + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1 + e) if x >= 0 else 0.5 * (1 - e)


@njit(cache=True)
def _fit_step(xs, p, n):
    """Fit a - b*Phi((x - x0)/sig) to a falling edge. Returns a, b, x0, sig, rms, ok."""
    best, bi = 0.0, -1
    hw = xs[n - 1]
    for i in range(3, n - 3):
        d = (p[i - 1] + p[i - 2] + p[i - 3] - p[i + 1] - p[i + 2] - p[i + 3]) / 3
        d *= 1 - 0.35 * abs(xs[i]) / hw
        if d > best:
            best, bi = d, i
    if bi < 0:
        return 0.0, 0.0, 0.0, 1.0, 1.0, False
    x0 = xs[bi]
    step = xs[1] - xs[0]
    lo, hi = max(bi - int(8 / step), 0), min(bi + int(8 / step), n - 1)
    a = max(p[lo], p[max(bi - int(4 / step), 0)])
    b = a - min(p[hi], p[min(bi + int(4 / step), n - 1)])
    if b <= 1e-4:
        return 0.0, 0.0, 0.0, 1.0, 1.0, False
    slope = max(best / (4 * step), 1e-6)
    sig = min(max(b / (slope * 2.5066), 0.6), 6.0)
    rms = 1.0
    for it in range(12):
        w = 3.0 * sig + 2.0
        A = np.zeros((4, 4)); g = np.zeros(4)
        m, sse = 0, 0.0
        J = np.empty(4)
        for i in range(n):
            u = xs[i] - x0
            if abs(u) > w:
                continue
            v = u / sig
            ph = _phi(v)
            pdf = 0.3989422804 * np.exp(-0.5 * v * v)
            r = p[i] - (a - b * ph)
            J[0] = 1.0; J[1] = -ph; J[2] = b * pdf / sig; J[3] = b * pdf * v / sig
            for q in range(4):
                g[q] += J[q] * r
                for c in range(4):
                    A[q, c] += J[q] * J[c]
            sse += r * r
            m += 1
        if m < 8:
            return a, b, x0, sig, 1.0, False
        rms = np.sqrt(sse / m)
        for q in range(4):
            A[q, q] = A[q, q] * 1.001 + 1e-9
        d = np.linalg.solve(A, g)
        a += d[0]; b += d[1]
        x0 += min(max(d[2], -1.0), 1.0)
        sig = min(max(sig + min(max(d[3], -0.7), 0.7), 0.35), 8.0)
        if b <= 1e-4 or abs(x0) > hw - 1:
            return a, b, x0, sig, 1.0, False
        if abs(d[2]) < 1e-4 and abs(d[3]) < 1e-3:
            break
    return a, b, x0, sig, rms, True


@njit(cache=True, parallel=True)
def sample_edges(img, lut, R, t, intr, q, ns, hw):
    """Measure the sheet outline. One row per sample:
    [edge, s, x, y, nx, ny, blur, contrast, inside level, valid]"""
    H, W = img.shape
    out = np.zeros((4 * ns, 10))
    cu, cv = project1(R, t, intr, 0.0, 0.0, 0.0)
    step = 0.5
    n = int(2 * hw / step) + 1
    for k in prange(4 * ns):
        e, i = k // ns, k % ns
        s = 0.012 + 0.976 * (i + 0.5) / ns
        X, Y, Z = sheet_point(q, e, s)
        u, v = project1(R, t, intr, X, Y, Z)
        X2, Y2, Z2 = sheet_point(q, e, min(s + 0.004, 1.0))
        u2, v2 = project1(R, t, intr, X2, Y2, Z2)
        tx, ty = u2 - u, v2 - v
        ln = np.sqrt(tx * tx + ty * ty)
        out[k, 0], out[k, 1] = e, s
        if ln < 1e-9 or not (hw + 4 < u < W - hw - 5 and hw + 4 < v < H - hw - 5):
            continue
        tx /= ln; ty /= ln
        nx, ny = ty, -tx
        if nx * (cu - u) + ny * (cv - v) > 0:
            nx, ny = -nx, -ny
        xs = np.empty(n); p = np.zeros(n)
        for j in range(n):
            xs[j] = -hw + j * step
            for m in range(-2, 3):
                x = u + nx * xs[j] + tx * m
                y = v + ny * xs[j] + ty * m
                ix, iy = int(x), int(y)
                fx, fy = x - ix, y - iy
                p[j] += ((lut[img[iy, ix]] * (1 - fx) + lut[img[iy, ix + 1]] * fx) * (1 - fy)
                         + (lut[img[iy + 1, ix]] * (1 - fx) + lut[img[iy + 1, ix + 1]] * fx) * fy) / 5
        a, b, x0, sig, rms, ok = _fit_step(xs, p, n)
        if not ok or b < 0.03 or b < 0.18 * a or rms > 0.13 * b:
            continue
        out[k, 2], out[k, 3] = u + nx * x0, v + ny * x0
        out[k, 4], out[k, 5] = nx, ny
        out[k, 6], out[k, 7], out[k, 8], out[k, 9] = sig, b, a, 1.0
    return out


def clean_samples(S):
    """Drop samples whose bright side is not paper (the object is in front there)."""
    ok = S[:, 9] > 0
    if ok.sum() < 8:
        return S[ok]
    a = S[:, 8]
    med = np.percentile(a[ok], 60)
    ok &= (a > 0.5 * med) & (a < 1.6 * med)
    return S[ok]


@njit(cache=True)
def _edge_res(w, t, intr, q, S):
    R = rodrigues(w)
    r = np.empty(S.shape[0])
    for i in range(S.shape[0]):
        X, Y, Z = sheet_point(q, int(S[i, 0]), S[i, 1])
        u, v = project1(R, t, intr, X, Y, Z)
        r[i] = (u - S[i, 2]) * S[i, 4] + (v - S[i, 3]) * S[i, 5] + q[BLOOM] * S[i, 6]
    return r


def fit_pose_to_edges(S, R, t, intr, q, iters=12, scale=1.0):
    """Robust pose from edge samples. Returns R, t, rms (px, inliers), inlier share."""
    x = np.concatenate([rotvec(R), t])
    lam = 1e-3
    r = _edge_res(x[:3], x[3:], intr, q, S)
    s = max(1.4826 * np.median(np.abs(r)), scale)
    cost = np.sum(np.log1p((r / s) ** 2))
    h = np.array([1e-6] * 3 + [1e-3] * 3)
    for _ in range(iters):
        J = np.empty((len(r), 6))
        for k in range(6):
            d = np.zeros(6); d[k] = h[k]
            J[:, k] = (_edge_res(x[:3] + d[:3], x[3:] + d[3:], intr, q, S)
                       - _edge_res(x[:3] - d[:3], x[3:] - d[3:], intr, q, S)) / (2 * h[k])
        w = 1 / (1 + (r / s) ** 2)
        A = J.T @ (J * w[:, None])
        g = J.T @ (w * r)
        dx = -np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-12 * np.eye(6), g)
        rn = _edge_res(x[:3] + dx[:3], x[3:] + dx[3:], intr, q, S)
        cn = np.sum(np.log1p((rn / s) ** 2))
        if cn < cost:
            done = cost - cn < 1e-7 * cost
            x, r, cost, lam = x + dx, rn, cn, max(lam / 5, 1e-9)
            s = max(1.4826 * np.median(np.abs(r)), scale)
            cost = np.sum(np.log1p((r / s) ** 2))
            if done:
                break
        else:
            lam *= 8
            if lam > 1e6:
                break
    inl = np.abs(r) < 3 * s
    return rodrigues(x[:3]), x[3:], float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else 99.0, float(inl.mean())


# ---------------------------------------------------------------- detection
def _lines(gray, max_lines=14):
    """Long straight bright/dark boundaries as (point, direction) with bright side known."""
    seg = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if seg is None:
        return []
    seg = seg.reshape(-1, 4).astype(float)
    d = seg[:, 2:] - seg[:, :2]
    ln = np.hypot(d[:, 0], d[:, 1])
    keep = ln > 0.025 * max(gray.shape)
    seg, d, ln = seg[keep], d[keep], ln[keep]
    if not len(seg):
        return []
    d /= ln[:, None]
    n = np.column_stack([-d[:, 1], d[:, 0]])
    # orient so that the normal points to the bright side
    mid = (seg[:, :2] + seg[:, 2:]) / 2
    H, W = gray.shape

    def val(p):
        x = np.clip(np.round(p[:, 0]).astype(int), 0, W - 1)
        y = np.clip(np.round(p[:, 1]).astype(int), 0, H - 1)
        return gray[y, x].astype(float)

    diff = sum(val(mid + n * k) - val(mid - n * k) for k in (2, 3, 4))
    flip = diff < 0
    d[flip] *= -1
    n[flip] *= -1
    weight = ln * np.clip(np.abs(diff) / 3, 0, 60)
    order = np.argsort(-weight)
    used = np.zeros(len(seg), bool)
    lines = []
    for i in order:
        if used[i]:
            continue
        # gather collinear segments with the same bright side, then refit
        grp = np.zeros(len(seg), bool)
        grp[i] = True
        p0, n0, d0 = mid[i], n[i], d[i]
        for _ in range(2):
            grp = (d @ d0 > np.cos(np.deg2rad(4))) & (np.abs((mid - p0) @ n0) < 0.008 * max(H, W)) & ~used
            if not grp.any():
                break
            pts = np.vstack([seg[grp][:, :2], seg[grp][:, 2:]])
            ww = np.r_[ln[grp], ln[grp]]
            p0 = (pts * ww[:, None]).sum(0) / ww.sum()
            _, _, vt = np.linalg.svd((pts - p0) * np.sqrt(ww)[:, None], full_matrices=False)
            d1 = vt[0] if vt[0] @ d0 > 0 else -vt[0]
            d0, n0 = d1, np.array([-d1[1], d1[0]])
        if not grp.any():
            used[i] = True
            continue
        used |= grp
        lines.append((weight[grp].sum(), p0, d0, n0))
    lines.sort(key=lambda a: -a[0])
    return lines[:max_lines]


def _support(gray, quad, n=28):
    """Share of the outline that is bright inside and dark outside, and the inner level."""
    H, W = gray.shape
    c = quad.mean(0)
    s = (np.arange(n) + 0.5) / n
    tot, lev, per = 0.0, [], []
    for e in range(4):
        a, b = quad[e], quad[(e + 1) % 4]
        d = b - a
        nrm = np.array([d[1], -d[0]]) / (np.hypot(*d) + 1e-9)
        if nrm @ (c - a) > 0:
            nrm = -nrm
        p = a + s[:, None] * d
        best = np.zeros(n)
        li = np.zeros(n)
        inb = (p[:, 0] > 5) & (p[:, 0] < W - 6) & (p[:, 1] > 5) & (p[:, 1] < H - 6)
        for off in (-1, 0, 1):
            i = np.round(p + nrm * (off - 3)).astype(int)
            o = np.round(p + nrm * (off + 3)).astype(int)
            vi = gray[np.clip(i[:, 1], 0, H - 1), np.clip(i[:, 0], 0, W - 1)].astype(float)
            vo = gray[np.clip(o[:, 1], 0, H - 1), np.clip(o[:, 0], 0, W - 1)].astype(float)
            better = vi - vo > best
            best[better] = (vi - vo)[better]
            li[better] = vi[better]
        good = inb & (best > 14)
        per.append(good.mean())
        lev += list(li[good])
        tot += good.mean() / 4
    lev = np.array(lev)
    spread = np.median(np.abs(lev - np.median(lev))) if len(lev) else 255.0
    return tot, min(per), spread, np.median(lev) if len(lev) else 0.0


def _pose_candidates(quad, intr, w, h):
    """Both ways the 297 mm side can be assigned, best first. quad is in pixels."""
    K = np.array([[intr[0], 0, intr[1]], [0, intr[0], intr[2]], [0, 0, 1.0]])
    dist = np.array([intr[3], intr[4], intr[6], intr[7], intr[5]])
    C = paper_corners(w, h)
    res = []
    for roll in range(2):
        im = np.roll(quad, -roll, axis=0)
        ok, rv, tv, err = cv2.solvePnPGeneric(C, im.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_IPPE)[:4]
        for r, tt, e in zip(rv, tv, np.ravel(err)):
            R = cv2.Rodrigues(r)[0]
            t = tt.ravel()
            if -(R.T @ t)[2] > 0 and t[2] > 0:     # camera must be above the sheet
                res.append((float(e), R, t))
    res.sort(key=lambda a: a[0])
    return res


# zoom factors tried when nothing is known about the lens: ultra-wide to 3x telephoto
ZOOMS = tuple(np.geomspace(0.46, 2.4, 19))


def detect_sheet(green, intr, w=297.0, h=210.0, small=720, refine=True, zooms=(1.0,)):
    """Find the sheet. Returns dict(R, t, corners, support, rms, inliers) or None.

    `zooms` are focal lengths to try, relative to `intr`; the result then also holds the
    best one and the misfit of each ("zoom", "by_zoom").

    A blank sheet looks the same after half a turn, so the pose is only known up to
    that; `solve` and `live` resolve it from texture, markers or motion."""
    H, W = green.shape
    s = small / max(H, W)
    g = cv2.resize(green, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else green
    s = min(s, 1.0)
    g = cv2.GaussianBlur(g, (0, 0), 0.8)
    lines = _lines(g)
    best = None
    gh, gw = g.shape
    diag = np.hypot(gh, gw)
    for combo in combinations(range(len(lines)), 4):
        L = [lines[i] for i in combo]
        c = np.mean([l[1] for l in L], 0)
        L.sort(key=lambda l: np.arctan2(*(l[1] - c)[::-1]))
        pts, ok = [], True
        for a, b in zip(L, L[1:] + L[:1]):
            M = np.column_stack([a[2], -b[2]])
            if abs(np.linalg.det(M)) < 0.12:
                ok = False
                break
            pts.append(a[1] + a[2] * np.linalg.solve(M, b[1] - a[1])[0])
        if not ok:
            continue
        quad = np.array(pts)
        if (quad < -0.25 * diag).any() or (quad > 1.25 * diag).any():
            continue
        if not cv2.isContourConvex(quad.astype(np.float32)):
            continue
        area = cv2.contourArea(quad.astype(np.float32))
        if area < 0.025 * gh * gw:
            continue
        m = quad.mean(0)
        if any(l[3] @ (m - l[1]) < 0 for l in L):       # bright side must face inwards
            continue
        sup, worst, spread, lev = _support(g, quad)
        if sup < 0.45 or worst < 0.08:
            continue
        score = sup + 0.25 * worst - 0.012 * spread + 0.0008 * lev + 0.12 * np.sqrt(area / (gh * gw))
        if best is None or score > best[0]:
            # image y points down: make the corner order match the world's when seen from above
            q = quad if np.cross(np.r_[quad[1] - quad[0], 0], np.r_[quad[2] - quad[1], 0])[2] < 0 else quad[::-1]
            size = np.sqrt(area) / s
            cand = []
            for z in zooms:
                it = np.array(intr, float)
                it[0] *= z
                c = _pose_candidates((q + 0.5) / s - 0.5, it, w, h)
                if c and c[0][0] <= 0.045 * size:
                    cand += [(z, it, *k) for k in c[:4]]
            if not cand:
                continue
            best = (score, cand, q, sup)
    if best is None:
        return None
    _, cand, quad, sup = best
    out = None                      # noqa: decided by the full-resolution edge fit below
    by_zoom = {}
    for zoom, it, err, R, t in cand:
        rms, inl = err, 1.0
        if refine:
            q = sheet_params(w, h)
            fit = None
            for hw in (max(10.0, 5 / s), 10.0):
                S = clean_samples(sample_edges(green, SRGB_LUT, R, t, it, q, 40, hw))
                if len(S) < 30:
                    fit = None
                    break
                fit = fit_pose_to_edges(S, R, t, it, q)
                R, t = fit[0], fit[1]
            if fit is None:
                continue
            # judged over the whole outline: samples with no edge where one should be count against it
            r = np.abs(_edge_res(rotvec(R), t, it, q, S))
            hit = r < max(3 * fit[2], 1.5)
            per = [hit[S[:, 0] == e].sum() / 40 for e in range(4)]
            rms, inl = fit[2], float(np.mean(per))
            if sum(x > 0.15 for x in per) < 3:
                continue
        val = rms / max(inl, 0.1) ** 3
        by_zoom[zoom] = min(val, by_zoom.get(zoom, np.inf))
        if out is None or val < out["score"]:
            out = dict(R=R, t=t, corners=(quad + 0.5) / s - 0.5, support=float(sup), rms=rms,
                       inliers=inl, score=val, zoom=zoom)
    if out is not None:
        out["by_zoom"] = by_zoom
    return out


class ZoomVote:
    """Finds the focal length nobody told us, by how well the sheet's outline fits in several photos."""

    def __init__(self, zooms=ZOOMS):
        self.zooms, self.cost, self.n = zooms, np.zeros(len(zooms)), 0

    def add(self, d):
        self.cost += [np.log(np.clip(d["by_zoom"].get(z, np.inf), 0.15, 6.0)) for z in self.zooms]
        self.n += 1

    def best(self):
        """Factor on the assumed focal length, and by how much it beats clearly different ones."""
        i = int(np.argmin(self.cost))
        z = np.log(self.zooms)
        x = z[i]
        if 0 < i < len(z) - 1:                      # between the grid values
            a, b, c = self.cost[i - 1:i + 2]
            x += 0.5 * (a - c) / max(a - 2 * b + c, 1e-9) * (z[1] - z[0])
        far = np.abs(np.arange(len(z)) - i) > 2
        return float(np.exp(x)), float(self.cost[far].min() - self.cost[i])




def flip_pose(R, t):
    """The same view of a blank sheet after half a turn about z."""
    return R @ np.diag([-1.0, -1.0, 1.0]), t
