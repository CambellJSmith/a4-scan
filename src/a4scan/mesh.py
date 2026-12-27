"""Points -> closed surface, plus file export. All units are millimetres."""
from __future__ import annotations

import io
import os
import zipfile

import cv2
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def clean(Q, cell):
    """Drop unreliable, isolated and detached points."""
    ok = (Q[:, 9] < 0.5) & (Q[:, 6] < 0.6 * cell) & (Q[:, 2] > 0.25)
    Q = Q[ok]
    if len(Q) < 100:
        return Q
    for _ in range(2):
        d, idx = cKDTree(Q[:, :3]).query(Q[:, :3], k=13, workers=-1)
        # distance of the point from the plane through its neighbours
        nb = Q[idx[:, 1:], :3]
        n = Q[idx, 3:6].mean(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        off = np.abs(((Q[:, None, :3] - nb) * n[:, None]).sum(2))
        off = np.median(off, 1)
        m = d[:, 1:].mean(1)
        keep = (off < max(3.5 * np.median(off), 0.12 * cell)) & (m < 4 * np.median(m))
        Q = Q[keep]
        if len(Q) < 100:
            return Q
    g = np.floor(Q[:, :3] / (3 * cell)).astype(int)
    g -= g.min(0)
    vol = np.zeros(g.max(0) + 1, bool)
    vol[tuple(g.T)] = True
    lab, n = ndi.label(vol, np.ones((3, 3, 3)))
    if n > 1:
        l = lab[tuple(g.T)]
        cnt = np.bincount(l)
        Q = Q[cnt[l] >= max(0.02 * len(Q), 30)]
    return Q


def footprint(Q, region, cell):
    """Where the object touches the sheet, as points on z = 0 facing down.

    Only claimed when the walls were measured right down to the paper; something round
    underneath (a ball, a bowl) is left open and reported as not measured."""
    none = np.zeros((0, 6))
    gr, cov = region.ground, region.covered
    low = Q[(Q[:, 2] < max(12 * cell, 5.0)) & (Q[:, 5] > -0.35) & (Q[:, 5] < 0.7)]
    if len(low) < 60 or cov is None or low[:, 2].min() > 2.5:
        return none
    # follow each wall down its own slope to the paper
    nh = np.linalg.norm(low[:, 3:5], axis=1)
    low = low.copy()
    low[:, :2] += low[:, 3:5] / nh[:, None] * (low[:, 2] * low[:, 5] / nh)[:, None]
    # a spot is under the object if it is covered from above and lies behind the nearest
    # walls; this copes with gaps in the measured walls and with holes right through
    yy, xx = np.nonzero(cov)
    G = np.column_stack([xx * gr["cell"] + gr["x0"], yy * gr["cell"] + gr["y0"]])
    d, j = cKDTree(low[:, :2]).query(G, k=9, workers=-1)
    out = low[j, 3:5] / np.linalg.norm(low[j, 3:5], axis=2, keepdims=True)
    side = ((G[:, None] - low[j, :2]) * out).sum(2)
    inside = (side < 0).mean(1) > 0.5
    im = np.zeros(cov.shape, np.uint8)
    im[yy[inside], xx[inside]] = 1
    im = cv2.morphologyEx(im, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if im.sum() < 0.3 * cov.sum():
        return none
    # most of its outline has to have wall measured close by
    ey, ex = np.nonzero(im & ~cv2.erode(im, np.ones((3, 3), np.uint8)))
    de = cKDTree(low[:, :2]).query(np.column_stack([ex * gr["cell"] + gr["x0"], ey * gr["cell"] + gr["y0"]]))[0]
    if (de < 3 * cell).mean() < 0.6:
        return none
    yy, xx = np.nonzero(cv2.erode(im.astype(np.uint8), np.ones((3, 3), np.uint8)))
    n = len(xx)
    return np.column_stack([xx * gr["cell"] + gr["x0"], yy * gr["cell"] + gr["y0"], np.zeros(n), np.zeros(n),
                            np.zeros(n), -np.ones(n)])


@njit(cache=True, parallel=True, fastmath=True)
def _snap(V, N, idx, cnt, P, rad):
    """Move vertices onto a local weighted plane through the measured points."""
    out = V.copy()
    for i in prange(len(V)):
        sw = 0.0
        c = np.zeros(3)
        n = np.zeros(3)
        for k in range(cnt[i]):
            j = idx[i, k]
            d2 = 0.0
            dn = 0.0
            for a in range(3):
                d2 += (P[j, a] - V[i, a]) ** 2
                dn += P[j, 3 + a] * N[i, a]
            if dn < 0.8:
                continue
            w = np.exp(-d2 / (0.5 * rad * rad)) * (dn - 0.8)
            sw += w
            for a in range(3):
                c[a] += w * P[j, a]
                n[a] += w * P[j, 3 + a]
        if sw < 1e-6:
            continue
        l = np.sqrt((n * n).sum()) + 1e-12
        o = 0.0
        for a in range(3):
            o += (c[a] / sw - V[i, a]) * n[a] / l
        o = min(max(o, -0.5 * rad), 0.5 * rad)
        for a in range(3):
            out[i, a] += o * n[a] / l
    return out


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(F[:, k], fn[:, a], len(V))
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def surface(Q, base, cell):
    """Screened Poisson surface through measured points (and the contact area)."""
    import pymeshlab
    P = np.vstack([Q[:, :6], base[:, :6]]) if len(base) else Q[:, :6]
    ext = (P[:, :3].max(0) - P[:, :3].min(0)).max() * 1.1
    depth = int(np.clip(np.ceil(np.log2(ext / (0.8 * cell))), 6, 10))
    ms = pymeshlab.MeshSet(verbose=False)
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=P[:, :3], v_normals_matrix=P[:, 3:6]))
    ms.generate_surface_reconstruction_screened_poisson(depth=depth, samplespernode=1.5, pointweight=8.0,
                                                        preclean=True, threads=max(1, min(4, (os.cpu_count() or 2) // 2)))
    ms.meshing_remove_connected_component_by_face_number(mincomponentsize=200)
    ms.meshing_repair_non_manifold_edges(method="Remove Faces")
    ms.meshing_close_holes(maxholesize=400)
    m = ms.current_mesh()
    V, F = m.vertex_matrix().copy(), m.face_matrix().astype(np.int64).copy()
    if len(F) == 0:
        raise RuntimeError("surface reconstruction produced nothing")
    F = close(F)
    tree = cKDTree(Q[:, :3])
    rad = 2.0 * cell
    for _ in range(2):
        N = vertex_normals(V, F)
        d, idx = tree.query(V, k=24, distance_upper_bound=rad * 1.5, workers=-1)
        cnt = np.isfinite(d).sum(1)
        V = _snap(V, N, np.where(np.isfinite(d), idx, 0), cnt, Q[:, :6], rad)
    if len(base):
        db, _ = cKDTree(base[:, :3]).query(V, workers=-1)
        V[(db < 1.5 * cell) & (V[:, 2] < 0.6 * cell), 2] = 0.0
    V[:, 2] = np.maximum(V[:, 2], 0.0)
    d, _ = tree.query(V, workers=-1)
    measured = d < 2.5 * cell
    contact = (V[:, 2] < 0.3 * cell) & ~measured if len(base) else np.zeros(len(V), bool)
    return V, F, measured, contact


def clamp(V, Q, base, size):
    """Pull in anything that bulges out past the measured points.

    The smooth surface overshoots a little at sharp edges and wherever it was filled in.
    Nothing real lies outside the convex outline of the measured points, nor outside the
    stated overall size, so exported files match the dimensions shown."""
    from scipy.spatial import ConvexHull
    P = np.vstack([Q[:, :3], base[:, :3], np.column_stack([Q[:, :2], np.zeros(len(Q))])[Q[:, 2] < 6]])
    H = ConvexHull(P).equations.astype(np.float32)
    V = V.copy()
    out = np.arange(len(V))
    for _ in range(40):
        worst, k = np.empty(len(out)), np.empty(len(out), int)
        for s in range(0, len(out), 4000):
            d = V[out[s:s + 4000]].astype(np.float32) @ H[:, :3].T + H[:, 3]
            k[s:s + 4000] = d.argmax(1)
            worst[s:s + 4000] = d.max(1)
        bad = worst > 1e-3
        if not bad.any():
            break
        out, k, worst = out[bad], k[bad], worst[bad]
        V[out] -= worst[:, None] * H[k, :3]
    (a, b), (p0, m0, p1, m1, z) = np.array(size["frame"]), size["box"]
    for d, hi, lo in ((a, p0, -m0), (b, p1, -m1), (np.array([0, 0, 1.0]), z, 0.0)):
        h = V @ d
        V += (np.clip(h, lo, hi) - h)[:, None] * d
    return V


def face_area(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def close(F):
    """Fill what gaps are left with triangles between the points that are there."""
    F = np.asarray(F)
    for _ in range(4):
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        n = int(E.max()) + 1
        there, back = E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0]
        open_ = E[~np.isin(there, back)]
        if not len(open_):
            break
        nxt = {}
        for a, b in open_[:, ::-1].tolist():        # a filling triangle runs along the edge the other way
            nxt.setdefault(a, []).append(b)
        new = []
        for a in list(nxt):
            while nxt.get(a):
                loop, at = [a], {a: 0}
                while nxt.get(loop[-1]):
                    b = nxt[loop[-1]].pop()
                    if b in at:                     # a round is complete, the rest goes on from here
                        ring = loop[at[b]:]
                        new += [(ring[0], ring[i], ring[i + 1]) for i in range(1, len(ring) - 1)]
                        for q in loop[at[b] + 1:]:
                            del at[q]
                        loop = loop[:at[b] + 1]
                    else:
                        at[b] = len(loop)
                        loop.append(b)
        if not new:
            break
        F = np.concatenate([F, np.array(new, F.dtype)])
    return F


def is_watertight(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return bool((c == 2).all())


def volume(V, F):
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)


def colors(V, N, sol, views, D):
    """Average colour from the three most frontal photos that see each vertex."""
    from .geometry import camera_center, project_points
    n, nv = len(V), len(views)
    sc = np.zeros((nv, n), np.float32)
    for j, v in enumerate(views):
        c = camera_center(v.R, v.t) - V
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        f = (c * N).sum(1)
        Xc = V @ v.R.T + v.t
        uv = Xc[:, :2] / Xc[:, 2:] * v.K[0] + v.K[1:]
        iu, iv = np.round(uv).astype(int).T
        h, w = v.img.shape
        ok = (iu >= 0) & (iv >= 0) & (iu < w) & (iv < h) & (f > 0.2)
        d = np.zeros(n)
        d[ok] = D[j, iv[ok], iu[ok]]
        ok &= (d == 0) | (np.abs(d - Xc[:, 2]) < 0.01 * Xc[:, 2])
        sc[j] = np.where(ok, f * np.where(d > 0, 1.0, 0.5), 0)
    top = np.argsort(-sc, axis=0)[:3]
    acc, wt = np.zeros((n, 3)), np.zeros(n)
    for j, p in enumerate(sol.photos):
        k = np.nonzero(((top == j) & (np.take_along_axis(sc, top, 0) > 0)).any(0))[0]
        if not len(k):
            continue
        im = cv2.imread(str(p.path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if im.shape[:2] != p.green.shape:
            im = cv2.resize(im, p.green.shape[::-1], interpolation=cv2.INTER_AREA)
        uv, _ = project_points(*sol.pose(j), sol.intr(j), V[k])
        iu = np.clip(np.nan_to_num(uv[:, 0]).round().astype(int), 0, im.shape[1] - 1)
        iv = np.clip(np.nan_to_num(uv[:, 1]).round().astype(int), 0, im.shape[0] - 1)
        im = cv2.GaussianBlur(im, (0, 0), 0.8)
        w = sc[j, k] ** 2
        acc[k] += im[iv, iu][:, ::-1] * w[:, None]
        wt[k] += w
    out = np.full((n, 3), 170.0)
    out[wt > 0] = acc[wt > 0] / wt[wt > 0, None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- export
def to_stl(V, F):
    tri = V[F].astype("<f4")
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-20
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    head = b"a4scan binary STL, units are millimetres".ljust(80)
    return head + np.uint32(len(F)).tobytes() + rec.tobytes()


def to_ply(V, F, C):
    v = np.zeros(len(V), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    v["p"], v["c"] = V, C
    f = np.zeros(len(F), dtype=[("k", "u1"), ("i", "<i4", 3)])
    f["k"], f["i"] = 3, F
    head = (f"ply\nformat binary_little_endian 1.0\ncomment units millimetres\nelement vertex {len(V)}\n"
            "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
            f"property uchar blue\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    return head.encode() + v.tobytes() + f.tobytes()


def to_obj(V, F, C):
    b = io.StringIO()
    b.write("# a4scan, units are millimetres\n")
    np.savetxt(b, np.column_stack([V, C / 255.0]), fmt="v %.6f %.6f %.6f %.3f %.3f %.3f")
    np.savetxt(b, F + 1, fmt="f %d %d %d")
    return b.getvalue().encode()


def to_3mf(V, F):
    x = io.StringIO()
    x.write('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n<resources>'
            '<object id="1" type="model"><mesh><vertices>\n')
    np.savetxt(x, V, fmt='<vertex x="%.6f" y="%.6f" z="%.6f"/>')
    x.write("</vertices><triangles>\n")
    np.savetxt(x, F, fmt='<triangle v1="%d" v2="%d" v3="%d"/>')
    x.write('</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/'
                   'vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/'
                   'vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="r0" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", x.getvalue())
    return out.getvalue()
