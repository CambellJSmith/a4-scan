"""Dimensions with uncertainties.

Everything is measured on the refined point cloud, never on the smoothed mesh.
A stated uncertainty is a 95 % interval built from: how well the scale is known (paper
size), how well the points define the face, and a floor for systematic stereo error.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

K95 = 2.0


class Exact:
    """Holes and flat shapes on the top face whose outline is known exactly."""

    def __init__(self, cloud, t):
        self.c = cloud
        self.B, self.o, self.S, self.hole, self.form = t["B"], t["o"], t["S"], t["hole"], t["form"]
        # half sizes: what the fit says, and a floor for what the camera model leaves. Part of that does not
        # shrink with sharper photos: bright metal always spreads a little (tests/bench.py, pcb_fresh2)
        g, b = cloud.gsd, float(t["blur"])
        size = 2 * np.minimum(self.S[:, 2], self.S[:, 3])
        small = np.where(self.hole, np.clip(7.5 * b / size, 1.0, 1.9) ** 2.2, np.maximum(5.5 * b / size, 1.0) ** 0.6)
        self.u = np.hypot(np.nan_to_num(t["sd"], nan=g)[:, 1:], np.hypot(0.1 * b * small, 0.011)[:, None])
        bare = self.hole & (t["inside"] < 0)
        self.at = np.hypot(np.nan_to_num(t["sd"], nan=g)[:, 0], np.hypot(0.07 * b, np.where(bare, 0.018, 0.009)))
        cloud.floor = float(np.hypot(max(cloud.floor, 0.15 * b), 0.018))

    def _local(self, p):
        return (p - self.o) @ self.B

    def _far(self, q):
        """Distance to the outline of every shape, negative inside."""
        S = self.S
        c, s = np.cos(S[:, 5]), np.sin(S[:, 5])
        x, y = q[0] - S[:, 0], q[1] - S[:, 1]
        qx, qy = np.abs(c * x + s * y) - (S[:, 2] - S[:, 4]), np.abs(-s * x + c * y) - (S[:, 3] - S[:, 4])
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - S[:, 4]

    def pick(self, p):
        """The shape a click means: a hole if it is on or next to its rim, else the shape under it."""
        q = self._local(p)
        d = self._far(q)
        reach = np.where(self.hole, 0.12 if q[2] > -0.05 else 0.3, 0.0)
        ok = np.nonzero(d <= reach)[0]
        if not len(ok) or q[2] < -0.05 and not self.hole[ok].any():
            return None
        if self.hole[ok].any():
            ok = ok[self.hole[ok]]
            return int(ok[np.abs(d[ok]).argmin()])
        return int(ok[np.argmin(self.S[ok, 2] * self.S[ok, 3])])

    def _axis(self, k, along):
        a = self.S[k, 5] + (0 if along else np.pi / 2)
        return self.B @ [np.cos(a), np.sin(a), 0.0]

    def centre(self, k):
        return self.o + self.B @ [self.S[k, 0], self.S[k, 1], 0.0]

    def size_at(self, p):
        k = self.pick(p)
        if k is None:
            return None
        c, what = self.centre(k), "hole" if self.hole[k] else "circle"
        if self.form[k] == 0:
            r = self.S[k, 2]
            return dict(kind=f"{what} diameter", **self.c.value(2 * r, [2 * self.u[k, 0]]), arc=360.0, a=c.tolist(),
                        axis=self.B[:, 2].tolist(), radius=float(r), rms=0.0)
        return self._side(k, False)

    def _side(self, k, along):
        """Length or width of something that is not round."""
        c = self.centre(k)
        long_ = self.S[k, 2] >= self.S[k, 3]
        i = 2 if along == long_ else 3                  # `along`: the longer way
        h = self.S[k, i]
        e = self._axis(k, i == 2) * h
        o = self.S[k, 5 - i]
        m = self.c.value(2 * h, [2 * self.u[k, i - 2]])
        n = self.c.value(2 * o, [2 * self.u[k, 3 - i]])
        what = "hole " if self.hole[k] else ""
        return dict(kind=what + ("length" if along else "width"), **m, a=(c - e).tolist(), b=(c + e).tolist(),
                    note=f"{'Width' if along else 'Length'} {n['mm']:.2f} mm, within {n['u95']:.2f} mm.")

    def between(self, a, b):
        i, j = self.pick(a), self.pick(b)
        if i is None and j is None:
            return None
        if i is not None and i == j:
            if self.form[i] == 0:
                return self.size_at(a)
            d = np.abs((b - a) @ np.column_stack([self._axis(i, True), self._axis(i, False)]))
            return self._side(i, bool((d[0] >= d[1]) == (self.S[i, 2] >= self.S[i, 3])))
        if i is not None and j is not None:
            p, q = self.centre(i), self.centre(j)
            if np.linalg.norm(p - q) < 0.3:             # a hole and the ring around it
                return self.size_at(a)
            return dict(kind="centre to centre", **self.c.value(np.linalg.norm(p - q), [self.at[i], self.at[j]]),
                        a=p.tolist(), b=q.tolist())
        # one shape and a side of the object
        k, p = (i, b) if i is not None else (j, a)
        f = self.c.grow(p)
        if f is None or f["curved"] or abs(f["n"][2]) > 0.2:
            return None
        c = self.centre(k)
        d = (c - f["m"]) @ f["n"]
        return dict(kind="centre to edge", **self.c.value(abs(d), [self.at[k], f["u"]]), a=c.tolist(), b=(c - d * f["n"]).tolist())


class Cloud:
    def __init__(self, Q, gsd, scale=1.0, scale_sd=0.0015, level_sd=0.0, exact=None):
        self.P, self.N, self.sig = Q[:, :3], Q[:, 3:6], np.maximum(Q[:, 6], 1e-3)
        self.gsd, self.scale, self.scale_sd = gsd, scale, scale_sd
        self.tree = cKDTree(self.P)
        self.floor = 0.11 * gsd         # per face; checked against ground truth in tests/bench.py
        self.exact = Exact(self, exact) if exact is not None and len(exact["S"]) else None
        self.ground = float(np.hypot(self.floor, level_sd))     # the level the object stands on

    def _u(self, scatter, cells):
        """1-sigma position of a face. Points normally scatter by under 0.12 of a pixel. More than that
        means weak texture, where neighbouring points are wrong together and averaging does not help;
        on the nearly blank test object whole faces were off by about twice their scatter."""
        extra = 4 * max(scatter ** 2 - (0.12 * self.gsd) ** 2, 0.0)
        return float(np.sqrt(scatter ** 2 / max(cells, 1) + self.floor ** 2 + extra))

    def value(self, length, u_faces):
        """Scale a raw length and attach the 95 % interval."""
        L = float(length * self.scale)
        u = float(np.sqrt((L * self.scale_sd) ** 2 + sum(x * x for x in u_faces)))
        return dict(mm=L, u95=K95 * u, u_scale=K95 * L * self.scale_sd, u_fit=K95 * float(np.sqrt(sum(x * x for x in u_faces))))

    # ------------------------------------------------------------ faces
    def grow(self, p, max_angle=12.0, limit=60000):
        """Smoothly connected flat neighbourhood around a picked point."""
        d, i = self.tree.query(p)
        if d > 5:
            return None
        near = np.array(self.tree.query_ball_point(self.P[i], 2.2))
        n = np.median(self.N[near], 0)
        n /= np.linalg.norm(n)
        c = np.median(self.P[near] @ n)
        idx = near
        for r in (4.0, 8.0, 16.0, 32.0, 80.0, 300.0):
            cand = np.array(self.tree.query_ball_point(self.P[i], r))
            res = self.P[cand] @ n - c
            tol = max(4 * 1.4826 * np.median(np.abs(self.P[idx] @ n - np.median(self.P[idx] @ n))), 0.35 * self.gsd, 0.05)
            ok = (np.abs(res) < tol) & (self.N[cand] @ n > np.cos(np.deg2rad(max_angle)))
            if ok.sum() < 12:
                break
            new = cand[ok]
            fit = self.plane(new)
            if len(new) > 1.02 * len(idx) or r <= 8:
                n, c, idx = fit["n"], fit["c"], new
        if len(idx) < 12:
            return None
        f = self.plane(idx)
        f["curved"] = self._bends(f)
        return f

    def _bends(self, f):
        """Is this patch part of a round surface? There the normals turn steadily along it, and
        a flat fit would sit inside the true surface."""
        P, N = self.P[f["idx"]] - f["m"], self.N[f["idx"]]
        if len(P) < 40:
            return True
        n = f["n"]
        u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.7 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        a, b = P @ u, P @ v
        cells = max(len(np.unique(np.floor(P / (6 * self.gsd)).astype(int), axis=0)), 4)

        def fit(A, y):
            w = np.ones(len(y))
            for _ in range(5):
                x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
                r = y - A @ x
                s = max(1.4826 * np.median(np.abs(r)), 1e-4)
                w = 1 / np.sqrt(1 + (r / (2 * s)) ** 2)
            return x, s

        one = np.ones_like(a)
        # how fast the normals turn ...
        A = np.column_stack([a, b, one])
        K = np.stack([fit(A, N @ u)[0][:2], fit(A, N @ v)[0][:2]])
        w, e = np.linalg.eigh((K + K.T) / 2)
        i = int(np.argmax(np.abs(w)))
        k, d = w[i], a * e[0, i] + b * e[1, i]          # strongest bend and the coordinate along it
        o = a * e[0, 1 - i] + b * e[1, 1 - i]
        # ... and whether the points themselves bow by the same amount. On a narrow flat face
        # the normals near the edges lean outwards, but the points stay in line.
        x, s = fit(np.column_stack([d * d / 2, o * o / 2, d * o, d, o, one]), P @ n)
        se = s / max((d * d / 2).std(), 1e-9) / np.sqrt(cells)
        return bool(abs(k) > 1 / 800 and abs(x[0]) > 5 * se and abs(x[0]) > 0.4 * abs(k)
                    and abs(k) * 2 * d.std() > np.deg2rad(0.8))

    def plane(self, idx):
        P = self.P[idx]
        w = 1 / (self.sig[idx] ** 2 + (0.1 * self.gsd) ** 2)
        for _ in range(4):
            m = (P * w[:, None]).sum(0) / w.sum()
            _, _, vt = np.linalg.svd((P - m) * np.sqrt(w)[:, None], full_matrices=False)
            n = vt[2]
            r = (P - m) @ n
            s = max(1.4826 * np.median(np.abs(r)), 1e-3)
            w = w / w.max() / (1 + (r / (2.5 * s)) ** 2)
        if n @ self.N[idx].mean(0) < 0:
            n = -n
        r = (P - m) @ n
        rms = float(1.4826 * np.median(np.abs(r)))
        ext = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((P - m).T))[1:], 0)) * 2
        # neighbouring points share pixels, so they are far from independent
        cells = len(np.unique(np.floor(P / (6 * self.gsd)).astype(int), axis=0))
        u = self._u(rms, cells)
        return dict(n=n, c=float(m @ n), m=m, rms=rms, u=float(u), count=len(idx), idx=idx, extent=ext)

    def between(self, a, b):
        """Distance between two picked places: face to face if both are flat and parallel."""
        if self.exact:
            m = self.exact.between(np.asarray(a, float), np.asarray(b, float))
            if m:
                return m
        fa, fb = self.grow(a), self.grow(b)
        a, b = np.asarray(a, float), np.asarray(b, float)
        if fa and fb and fa["curved"] and fb["curved"] and fa["n"] @ fb["n"] < -0.8:
            # straight across something round: a caliper would read its diameter
            m = self.round_at(a)
            if m:
                d = self.P[self.tree.query(b)[1]] - np.array(m["a"])
                if "cylinder" in m["kind"]:
                    ax = np.array(m["axis"])
                    d = d - (d @ ax) * ax
                if abs(np.linalg.norm(d) - m["radius"]) < max(0.5 * self.gsd, 0.01 * m["radius"], 0.15):
                    return m
        if fa and fb and not fa["curved"] and not fb["curved"]:
            ang = np.degrees(np.arccos(np.clip(abs(fa["n"] @ fb["n"]), 0, 1)))
            big = min(fa["count"], fb["count"]) >= 60
            if big and ang < 4 and abs((fa["m"] - fb["m"]) @ fa["n"]) > 0.3:
                n = fa["n"] if fa["n"] @ fb["n"] > 0 else fa["n"]
                d1 = abs((fb["m"] - fa["m"]) @ fa["n"])
                d2 = abs((fb["m"] - fa["m"]) @ fb["n"])
                return dict(kind="face to face", **self.value((d1 + d2) / 2, [fa["u"], fb["u"]]), angle=float(ang),
                            a=fa["m"].tolist(), b=(fa["m"] + n * ((fb["m"] - fa["m"]) @ n)).tolist())
        ia, ib = self.tree.query(a)[1], self.tree.query(b)[1]
        return dict(kind="point to point", **self.value(np.linalg.norm(self.P[ia] - self.P[ib]), [0.7 * self.gsd] * 2),
                    a=self.P[ia].tolist(), b=self.P[ib].tolist(),
                    note="Picked by hand, so your click adds its own error. Click two parallel faces for a precise value.")

    def height_at(self, p):
        """Height above the sheet of the flat face under a picked point."""
        f = self.grow(p)
        if f is None or f["curved"] or abs(f["n"][2]) < 0.99:
            return None
        return dict(kind="height above sheet", **self.value(f["m"][2], [f["u"], self.ground]), a=f["m"].tolist(),
                    b=[f["m"][0], f["m"][1], 0.0])

    # ------------------------------------------------------------ round shapes
    def round_at(self, p):
        """Diameter of the cylinder or ball under a picked point, or of the hole or stud whose rim it is on."""
        m = self._round_at(p)
        if m:
            return m
        p = np.asarray(p, float)
        n = self.N[self.tree.query(p)[1]]
        idx = np.array(self.tree.query_ball_point(p, 3.0), int)
        idx = idx[np.abs(self.N[idx] @ n) < 0.3]            # the walls that start at this rim
        for i in idx[np.argsort(np.linalg.norm(self.P[idx] - p, axis=1))][[0, len(idx) // 2]] if len(idx) >= 3 else []:
            m = self._round_at(self.P[i])
            if m and m["arc"] > 180:                        # not the rounded corner of a block
                return m
        return None

    def _round_at(self, p):
        if self.exact:
            m = self.exact.size_at(np.asarray(p, float))
            if m:
                return m
        i = self.tree.query(p)[1]
        flat = self.grow(p)
        # any flat face also fits a huge enough ball, and a strip along a thin cylinder looks flat:
        # then only believe a shape that goes well round
        least = 90 if flat and not flat["curved"] and flat["count"] >= 60 else 25
        best, last = {}, 0
        for r in (6.0, 12.0, 25.0, 60.0, 150.0):
            idx = self._smooth_patch(i, r)
            if len(idx) < 60 or len(idx) == last:
                continue
            last = len(idx)
            for kind in ("cylinder", "ball"):
                f = self._fit_round(idx, kind)
                if f and (kind not in best or f["score"] > best[kind]["score"]):
                    best[kind] = f
        if not best:
            return None
        near = np.array(self.tree.query_ball_point(self.P[i], 200.0))
        full, top = [], max(b["score"] for b in best.values())
        for k, b in best.items():
            if b["score"] < 0.4 * top:
                continue
            # grow to the whole shape, so every click gives the same answer
            for _ in range(4):
                n = self._fit_round(near, k, b)
                if n is None:
                    break
                moved, b = abs(n["r"] - b["r"]), n
                if moved < 0.002:
                    break
            full.append(b)
        f = max(full, key=lambda f: f["score"])
        arc = f["arc"]
        if arc < least:                             # too little of the curve to tell its size
            return None
        u = self._u(f["rms"], f["cells"]) * (1.0 if arc > 170 else 1 / np.sin(np.deg2rad(max(arc, 20) / 2)) ** 2)
        return dict(kind=f"{f['kind']} diameter", **self.value(2 * f["r"], [2 * u / np.sqrt(2)]), arc=float(arc),
                    a=f["center"].tolist(), axis=f["axis"].tolist(), radius=float(f["r"]), rms=float(f["rms"]))

    def _smooth_patch(self, i, r):
        """Points within r that can be reached from point i without crossing an edge."""
        idx = np.array(self.tree.query_ball_point(self.P[i], r))
        if len(idx) < 20:
            return idx
        if len(idx) > 15000:
            idx = np.append(np.random.default_rng(0).choice(idx[idx != i], 15000, replace=False), i)
        P, N = self.P[idx], self.N[idx]
        d, j = cKDTree(P).query(P, k=min(9, len(P)))
        a = np.repeat(np.arange(len(P)), j.shape[1] - 1)
        b = j[:, 1:].ravel()
        reach = 3 * np.median(d[:, 1:].max(1))
        ok = ((N[a] * N[b]).sum(1) > np.cos(np.deg2rad(14))) & (d[:, 1:].ravel() < reach)
        # an edge shows as normals that turn within a point's own neighbourhood much faster than elsewhere
        g = coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(P), len(P)))
        lab = connected_components(g, directed=False)[1]
        return idx[lab == lab[np.nonzero(idx == i)[0][0]]]

    def _fit_round(self, idx, kind, start=None):
        P, N = self.P[idx], self.N[idx]
        from scipy.optimize import least_squares
        if start is None:
            if len(P) > 2500:
                k = np.random.default_rng(0).choice(len(P), 2500, replace=False)
                P, N, idx = P[k], N[k], idx[k]
            if kind == "ball":
                A = np.column_stack([2 * P, np.ones(len(P))])
                s = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
                r2 = s[3] + s[:3] @ s[:3]
                if r2 <= 0:
                    return None
                x0 = np.r_[s[:3], np.sqrt(r2)]
            else:
                w, v = np.linalg.eigh(np.cov(N.T))
                if w[1] < 4 * max(w[0], 1e-6) or w[1] < 2e-3:
                    return None
                ax = v[:, 0]
                e1 = np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.7 else [0, 1, 0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(ax, e1)
                q = np.column_stack([P @ e1, P @ e2])
                s = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q ** 2).sum(1), rcond=None)[0]
                r2 = s[2] + s[:2] @ s[:2]
                if r2 <= 0:
                    return None
                x0 = np.r_[s[0] * e1 + s[1] * e2 + ax * (P @ ax).mean(), np.sqrt(r2)]
                x0 = np.r_[x0, ax]
        else:
            x0 = np.r_[start["center"], start["r"], start["axis"]] if kind == "cylinder" else np.r_[start["center"], start["r"]]
            d, nn = self._round_res(x0, P, N, kind)
            tol = max(4 * start["rms"], 0.3 * self.gsd)
            ok = (np.abs(d) < tol) & (nn > 0.97)
            if ok.sum() < 60:
                return None
            P, N = P[ok], N[ok]
            if len(P) > 6000:
                k = np.random.default_rng(0).choice(len(P), 6000, replace=False)
                P, N = P[k], N[k]
        if not 0.5 < x0[3] < 400:
            return None
        s = max(0.02, 0.1 * self.gsd)
        fit = least_squares(lambda x: self._round_res(x, P, N, kind)[0], x0, loss="soft_l1", f_scale=2 * s, x_scale="jac")
        x = fit.x
        d, nn = self._round_res(x, P, N, kind)
        rms = float(1.4826 * np.median(np.abs(d)))
        good = np.abs(d) < max(4 * rms, 0.3 * self.gsd)
        share = float((good & (nn > 0.95)).mean())
        if share < 0.75 or x[3] < 0.5:
            return None
        if kind == "cylinder":
            ax = x[4:7] / np.linalg.norm(x[4:7])
            c = x[:3] + ax * ((P[good] - x[:3]) @ ax).mean()
            e1 = np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.7 else [0, 1, 0]); e1 /= np.linalg.norm(e1)
            e2 = np.cross(ax, e1)
            th = np.sort(np.degrees(np.arctan2((P[good] - c) @ e2, (P[good] - c) @ e1)))
            arc = 360 - max(np.diff(th).max(initial=0), th[0] + 360 - th[-1])
        else:
            ax, c = np.array([0, 0, 1.0]), x[:3]
            v = (P[good] - c) / np.linalg.norm(P[good] - c, axis=1, keepdims=True)
            arc = 2 * np.degrees(np.arccos(np.clip((v @ (v.mean(0) / np.linalg.norm(v.mean(0)))).min(), -1, 1)))
        cells = len(np.unique(np.floor(P[good] / (6 * self.gsd)).astype(int), axis=0))
        flat = x[3] > 6 * np.ptp(P, axis=0).max()          # a huge radius is just a plane
        if flat:
            return None
        return dict(kind=kind, center=c, axis=ax, r=float(abs(x[3])), rms=rms, arc=min(arc, 360.0), cells=cells,
                    score=share * np.sqrt(good.sum()) / (rms + 0.05 * self.gsd)
                    * np.exp(-np.degrees(np.arccos(np.clip(np.median(nn), -1, 1))) / 4))

    @staticmethod
    def _round_res(x, P, N, kind):
        d = P - x[:3]
        if kind == "cylinder":
            ax = x[4:7] / (np.linalg.norm(x[4:7]) + 1e-12)
            d = d - (d @ ax)[:, None] * ax
        l = np.linalg.norm(d, axis=1) + 1e-12
        return l - abs(x[3]), np.abs((d / l[:, None] * N).sum(1))

    # ------------------------------------------------------------ overall size
    def _extreme(self, d):
        """How far the object reaches in direction d: the face or rounded cap there."""
        h, f = self.P @ d, self.N @ d
        top = np.percentile(h, 99.7)
        for cosmin, band in ((0.97, 0.8), (0.9, 1.5), (0.7, 2.5)):
            k = (h > top - band) & (f > cosmin)
            if k.sum() >= 60:
                break
        else:
            return float(top), 0.5 * self.gsd
        P, y = self.P[k], h[k]
        e1 = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        a, b = P @ e1, P @ e2
        ca, cb = np.median(a), np.median(b)
        sa, sb = np.ptp(a) / 2 + 1e-6, np.ptp(b) / 2 + 1e-6
        a, b = (a - ca) / sa, (b - cb) / sb
        def fit(A):
            w = np.ones(len(y))
            for _ in range(8):
                x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
                r = y - A @ x
                s = max(1.4826 * np.median(np.abs(r)), 1e-3)
                w = 1 / np.sqrt(1 + (r / (2 * s)) ** 2)
            return x, s, w

        A = np.column_stack([np.ones_like(a), a, b])
        x, s, w = fit(A)
        A2 = np.column_stack([A, a * a, a * b, b * b])
        x2, s2, w2 = fit(A2)
        if s2 < 0.8 * s and s > 0.12 * self.gsd:                 # clearly rounded, not just noisy
            A, x, s, w = A2, x2, s2, w2
        cells = len(np.unique(np.floor(P / (6 * self.gsd)).astype(int), axis=0))
        # only judge the fit where there are points: beyond them it can swing anywhere
        lo, v = np.percentile(A @ x, [0.5, 99.5])
        if v - lo < max(1.5 * s, 0.3 * self.gsd, 0.05):          # flat face: its average, not its highest point
            v = float(np.average(y, weights=w ** 2))
        v = float(v)
        return v, self._u(s, cells)

    def overall(self):
        """Length x width x height, aligned with the object."""
        P = self.P[:, :2].astype(np.float32)
        rect = cv2.minAreaRect(P)
        th = np.deg2rad(rect[2])
        # turn the box to agree with the walls, if there are any
        up = np.abs(self.N[:, 2]) < 0.2
        if up.sum() > 200:
            a = np.arctan2(self.N[up, 1], self.N[up, 0])
            for w in (15, 6, 3):
                d = (a - th + np.pi / 4) % (np.pi / 2) - np.pi / 4
                k = np.abs(d) < np.deg2rad(w)
                if k.mean() > 0.35:
                    th += np.median(d[k])
        out = []
        for ang in (th, th + np.pi / 2):
            d = np.array([np.cos(ang), np.sin(ang), 0])
            (p, up1), (m, um) = self._extreme(d), self._extreme(-d)
            out.append((p + m, [up1, um], d, p, m))
        out.sort(key=lambda o: -o[0])
        z, uz = self._extreme(np.array([0, 0, 1.0]))
        res = {"length": self.value(out[0][0], out[0][1]), "width": self.value(out[1][0], out[1][1]),
               "height": self.value(z, [uz, self.ground])}
        res["frame"] = [out[0][2].tolist(), out[1][2].tolist()]
        res["box"] = [out[0][3], out[0][4], out[1][3], out[1][4], z]
        return res
