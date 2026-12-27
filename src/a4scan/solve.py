"""From a pile of photos to metric camera poses."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import bundle as ba
from .features import Tracks, epipolar_error, extract, match, rays_of, triangulate
from .geometry import N_INTR, SRGB_LUT, camera_center, project_points, rodrigues, rotvec
from .paper import BLOOM, N_SHEET, NODE_S, ZOOMS, ZoomVote, clean_samples, detect_sheet, fit_pose_to_edges, flip_pose, sample_edges, sheet_params, sheet_point
from .sheet import DICT, marker_corners_world

F_GUESS = 0.76      # focal length / long image side for a typical phone main camera


class ScanError(Exception):
    """A problem the person scanning can do something about."""


@dataclass
class Photo:
    path: Path
    green: np.ndarray
    group: int
    f_hint: float | None = None
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    flip_known: bool = False
    hint: tuple | None = None         # (R, t) from the live tracker
    hinted: bool = False
    markers: dict = field(default_factory=dict)
    why: str = ""


@dataclass
class Solution:
    photos: list
    problem: ba.Problem
    cov: np.ndarray
    stats: dict

    def intr(self, i):
        P = self.problem
        return ba.cam_intr(P.intr[P.group[i]], P.cam[i])

    def pose(self, i):
        c = self.problem.cam[i]
        return rodrigues(c[:3]), c[3:6].copy()


def read_green(path):
    """Green channel in sensor orientation (EXIF rotation ignored so the lens model is shared).

    Green is used for all geometry: it has the most real pixels on the sensor and
    avoids the colour fringes a lens puts on edges."""
    im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ScanError(f"{Path(path).name} is not a readable picture")
    return im[:, :, 1].copy()


def exif_focal(path):
    """Focal length as a fraction of the long side, from the 35 mm equivalent if present."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            ex = im.getexif().get_ifd(0x8769)
            w, h = im.size
        f35 = float(ex.get(41989, 0))
        lens = (round(float(ex.get(37386, 0)), 2), f35)
        if f35 > 8:
            return f35 * np.hypot(w, h) / 43.27 / max(w, h), lens
        return None, lens
    except Exception:
        return None, (0, 0)


def load(paths, hints=None, max_side=4032):
    photos, groups = [], {}
    for i, p in enumerate(paths):
        g = read_green(p)
        f, lens = exif_focal(p)
        s = max_side / max(g.shape)
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        key = (g.shape, lens)
        grp = groups.setdefault(key, len(groups))
        photos.append(Photo(Path(p), g, grp, f, hint=hints[i] if hints else None))
    return photos, len(groups)


def _markers(green):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT))
    s = min(1.0, 2000 / max(green.shape))
    im = cv2.resize(green, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else green
    c, ids, _ = det.detectMarkers(im)
    if ids is None:
        return {}
    known = marker_corners_world()
    out = {}
    for q, i in zip(c, ids.ravel()):
        if int(i) in known:
            pts = ((q.reshape(4, 2) + 0.5) / s - 0.5).astype(np.float32).reshape(-1, 1, 2)
            side = np.linalg.norm(pts[0] - pts[1])
            win = int(np.clip(side / 14, 2, 8))
            cv2.cornerSubPix(green, pts, (win, win), (-1, -1), (3, 30, 0.01))
            out[int(i)] = pts.reshape(4, 2).astype(float)
    return out if len(out) >= 3 else {}


def _angle(a, b):
    ca, cb = camera_center(*a), camera_center(*b)
    return np.degrees(np.arccos(np.clip(ca @ cb / np.linalg.norm(ca) / np.linalg.norm(cb), -1, 1)))


def _resolve_flips(photos, feats, intr, log):
    """Decide, for every photo of a blank sheet, which way round it is.

    Each matched pair votes on whether the two photos agree or differ by a half turn;
    the votes are combined over the whole set."""
    n = len(photos)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = (photos[i].R, photos[i].t), (photos[j].R, photos[j].t)
            d, df = _angle(a, b), _angle(a, flip_pose(*b))
            if photos[i].flip_known and photos[j].flip_known:
                df = 999
            if min(d, df) < 38:
                pairs.append((min(d, df), i, j))
    pairs.sort()
    deg = np.zeros(n, int)
    pick = []
    for d, i, j in pairs:
        if deg[i] < 12 or deg[j] < 12:
            pick.append((i, j))
            deg[i] += 1; deg[j] += 1
    votes, found = np.zeros((n, n)), {}
    x = [rays_of(intr[p.group], f[0]) for p, f in zip(photos, feats)]

    def work(ij):
        i, j = ij
        m = match(feats[i][1], feats[j][1])
        if len(m) < 12:
            return ij, None
        f = intr[photos[i].group][0]
        tol = 0.004 * photos[i].green.shape[1]
        a, b = photos[i], photos[j]
        e0 = epipolar_error(a.R, a.t, b.R, b.t, x[i][m[:, 0]], x[j][m[:, 1]], f)
        e1 = epipolar_error(a.R, a.t, *flip_pose(b.R, b.t), x[i][m[:, 0]], x[j][m[:, 1]], f)
        return ij, (m, e0 < tol, e1 < tol)

    with ThreadPoolExecutor(4) as ex:
        for (i, j), r in ex.map(work, pick):
            if r is None:
                continue
            found[i, j] = r
            v = float(r[1].sum()) - float(r[2].sum())
            if max(r[1].sum(), r[2].sum()) >= 12:
                votes[i, j] = votes[j, i] = v
    sign = np.zeros(n)
    prior = np.array([1.0 if p.flip_known else 0.0 for p in photos])
    # maximum spanning forest, seeded from photos whose orientation is certain
    comps = []
    while (sign == 0).any():
        free = sign == 0
        known = free & (prior > 0)
        seed = int(np.argmax(np.where(known if known.any() else free, np.abs(votes).sum(1) + 1, -1)))
        sign[seed] = 1
        comp = [seed]
        while True:
            w = np.abs(votes[np.ix_(comp, np.nonzero(sign == 0)[0])])
            if w.size == 0 or w.max() < 8:
                break
            a, b = np.unravel_index(np.argmax(w), w.shape)
            k = np.nonzero(sign == 0)[0][b]
            sign[k] = sign[comp[a]] * np.sign(votes[comp[a], k])
            comp.append(int(k))
        for _ in range(10):
            new = sign.copy()
            for k in comp:
                if prior[k] and prior[seed]:
                    new[k] = 1
                    continue
                s = np.sum(votes[k, comp] * sign[comp])
                new[k] = np.sign(s) if s else sign[k]
            if (new == sign).all():
                break
            sign = new
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    main = set(comps[0])
    # the live tracker followed the phone round the sheet, which settles how separate
    # groups of photos relate to each other
    hinted = np.array([p.hinted for p in photos])
    sure = []
    for c in comps:
        c = np.array(c)
        h = c[hinted[c]]
        if len(h) and not prior[c].any() and abs(sign[h].mean()) > 0.5:
            sign[c] *= np.sign(sign[h].sum())
            sure.append(set(c.tolist()))
    if sure and set(comps[0]) in sure:
        for c in sure:
            main |= c
    for c in comps[1:]:
        if all(prior[k] for k in c) and all(prior[k] for k in comps[0]):
            main |= set(c)              # orientation certain on both sides, texture not needed
    for k, p in enumerate(photos):
        if sign[k] < 0:
            p.R, p.t = flip_pose(p.R, p.t)
    out = {}
    for (i, j), (m, e0, e1) in found.items():
        if i in main and j in main:
            good = e0 if sign[i] == sign[j] else e1
            if good.sum() >= 10:
                out[i, j] = m[good]
    return sorted(main), out


def _edge_table(photos, cams, intr, group, q, ns=60, hw=7.0):
    ec, E = [], []
    for i, p in enumerate(photos):
        S = sample_edges(p.green, SRGB_LUT, rodrigues(cams[i, :3]), cams[i, 3:6].copy(),
                         ba.cam_intr(intr[group[i]], cams[i]), q, ns, hw)
        S = clean_samples(S)
        ec.append(np.full(len(S), i))
        E.append(S[:, :7])
    return np.concatenate(ec).astype(np.int64), np.concatenate(E)


def _build_points(photos, feats, pairs, cams, intr, group, use_markers):
    """Tracks -> triangulated points and observation arrays."""
    n = len(photos)
    tr = Tracks([len(f[0]) for f in feats])
    for (i, j), m in pairs.items():
        tr.add(i, j, m)
    items = [(im, [feats[a][0][b] for a, b in zip(im, kp)]) for im, kp in tr.build(3)]
    if use_markers:
        ids = sorted({k for p in photos for k in p.markers})
        for mid in ids:
            seen = [i for i, p in enumerate(photos) if mid in p.markers]
            if len(seen) >= 3:
                for c in range(4):
                    items.append((np.array(seen), [photos[i].markers[mid][c] for i in seen]))
    Rs = [rodrigues(c[:3]) for c in cams]
    ts = [c[3:6].copy() for c in cams]
    its = [ba.cam_intr(intr[group[i]], cams[i]) for i in range(n)]
    X, oc, op, uv = [], [], [], []
    lim = 0.006 * photos[0].green.shape[1]
    for im, xy in items:
        xy = np.array(xy)
        rays = np.array([rays_of(its[i], p)[0] for i, p in zip(im, xy)])
        P = triangulate([Rs[i] for i in im], [ts[i] for i in im], rays)
        err = np.array([np.hypot(*(project_points(Rs[i], ts[i], its[i], P[None])[0][0] - p))
                        for i, p in zip(im, xy)])
        ok = err < lim
        if ok.sum() < 3 or not np.isfinite(P).all():
            continue
        C = np.array([camera_center(Rs[i], ts[i]) for i in im[ok]])
        d = (P - C) / np.linalg.norm(P - C, axis=1, keepdims=True)
        if np.degrees(np.arccos(np.clip((d @ d.T).min(), -1, 1))) < 4 or abs(P).max() > 2500:
            continue
        k = len(X)
        X.append(P)
        oc += list(im[ok]); op += [k] * int(ok.sum()); uv += list(xy[ok])
    return (np.array(X).reshape(-1, 3), np.array(oc, np.int64), np.array(op, np.int64),
            np.array(uv, float).reshape(-1, 2))


def _drop_outliers(P, res, px):
    """Remove observations beyond px and points left with fewer than 3 views."""
    keep = res["point_px"] < px
    cnt = np.bincount(P.obs_p[keep], minlength=len(P.X))
    good = cnt >= 3
    keep &= good[P.obs_p]
    remap = np.cumsum(good) - 1
    P.X = P.X[good]
    P.obs_c, P.obs_uv = P.obs_c[keep], P.obs_uv[keep]
    P.obs_p = remap[P.obs_p[keep]]


def guess_zoom(photos, sheet_size=(297.0, 210.0)):
    """Focal length relative to F_GUESS, from the outline of the sheet in a few photos."""
    def look(p):
        H, W = p.green.shape
        k = 960 / max(H, W)
        im = cv2.resize(p.green, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else p.green
        h, w = im.shape
        return detect_sheet(im, np.array([F_GUESS * max(w, h), w / 2 - 0.5, h / 2 - 0.5, 0, 0, 0, 0, 0]), *sheet_size, zooms=ZOOMS)
    v = ZoomVote()
    with ThreadPoolExecutor(4) as ex:
        for d in ex.map(look, photos):
            if d is not None:
                v.add(d)
    return v.best()[0] if v.n else 1.0


def _summary(P, r):
    """Covariance and the figures reported to the user."""
    q, cov = P.sheet, ba.covariance(P)
    b = len(cov) - N_SHEET
    g = np.array([1 / q[0], 1 / q[1]])
    return cov, dict(edge_rms=r["edge_rms"], sheet=(float(q[0]), float(q[1])),
                     sheet_sd=(float(np.sqrt(cov[b, b])), float(np.sqrt(cov[b + 1, b + 1]))),
                     scale_rel_sd=float(np.sqrt(max(g @ cov[b:b + 2, b:b + 2] @ g, 0)) / 2),
                     curl_max=float(np.abs(q[2:BLOOM]).max()), bloom=float(q[BLOOM]),
                     focal=[float(v) for v in P.intr[:, 0]])


PAPER = 0.1     # thickness of a sheet, mm


def table_plane(X, w, h):
    """Height of the table around the sheet as z = a x + b y + c, from tracked points on it.
    Returns (a, b, c), 1-sigma of the level under the object; or None if the table is not seen well."""
    x, y = np.abs(X[:, 0]), np.abs(X[:, 1])
    k = ((x > w / 2 + 4) | (y > h / 2 + 4)) & (x < w / 2 + 160) & (y < h / 2 + 160) & (np.abs(X[:, 2]) < 9)
    X = X[k]
    if len(X) < 60:
        return None
    A = np.column_stack([X[:, :2], np.ones(len(X))])
    q = np.ones(len(X))
    for _ in range(25):
        c = np.linalg.lstsq(A * q[:, None], X[:, 2] * q, rcond=None)[0]
        r = X[:, 2] - A @ c
        s = max(1.4826 * np.median(np.abs(r)), 0.02)
        q = 1 / np.sqrt(1 + (r / (2 * s)) ** 2)
    good = np.abs(r) < 3 * s
    sector = (np.arctan2(X[good, 1], X[good, 0]) // (np.pi / 4)).astype(int)
    if s > 0.6 or good.mean() < 0.6 or np.hypot(*c[:2]) > 0.03 or (np.bincount(sector + 4, minlength=8)[:8] >= 5).sum() < 6:
        return None
    # tables bend a little, so many points do not make the level perfect
    return c, float(np.hypot(0.05, s / np.sqrt(good.sum() / 10)))


def level(sol):
    """Put z = 0 where the object stands.

    The outline of a flat sheet shows its plane exactly. When the edges curl up, the outline
    alone cannot tell how high the middle lies, but the table around it can.
    Changes `sol`; returns the move as (A, s), new = A @ old + s, or None if nothing moved."""
    P = sol.problem
    curl = float(np.abs(P.sheet[2:BLOOM]).max())
    sol.stats.update(level_sd=0.35 * curl, level="sheet")
    f = table_plane(P.X, P.sheet[0], P.sheet[1]) if curl > 0.4 else None
    if f is None:
        return None
    (a, b, c), sd = f
    n = np.array([-a, -b, 1.0])
    n /= np.linalg.norm(n)
    ax = np.cross(n, [0, 0, 1.0])
    A = rodrigues(ax / max(np.linalg.norm(ax), 1e-12) * np.arcsin(np.linalg.norm(ax)))     # turns n into z
    s = np.array([0, 0, -float((A @ [0, 0, c])[2]) - PAPER])
    P.X = P.X @ A.T + s
    for i in range(len(P.cam)):
        R = rodrigues(P.cam[i, :3]) @ A.T
        P.cam[i, 3:6] -= R @ s
        P.cam[i, :3] = rotvec(R)
        sol.photos[i].R, sol.photos[i].t = R, P.cam[i, 3:6].copy()
    q = P.sheet
    for k in range(24):
        e, m = (k, 0) if k < 4 else ((k - 4) // 5, (k - 4) % 5 + 1)
        x, y, z = sheet_point(q, e, NODE_S[m])
        q[2 + k] = (A @ [x, y, z] + s)[2]
    P.curl_mean = q[2:BLOOM].copy()             # so that solving again keeps this level
    sol.stats.update(level_sd=sd, level="table", curl_max=float(np.abs(q[2:BLOOM]).max()))
    return A, s


def polish(sol, X, oc, op, uv, px):
    """Solve the cameras again from finely aligned surface patches instead of keypoints.

    Patches line up to about a tenth of a pixel, keypoints only to about 0.7. A photo with too
    few patches keeps its keypoints as well."""
    A = sol.problem
    thin = np.bincount(oc, minlength=len(A.cam)) < 60
    k = thin[A.obs_c]
    used, pid = np.unique(A.obs_p[k], return_inverse=True)
    keep = np.isin(A.obs_p, used)               # whole tracks, so their points stay well placed
    pid = np.searchsorted(used, A.obs_p[keep])
    ec, E = _edge_table(sol.photos, A.cam, A.intr, A.group, A.sheet, hw=8.0)
    P = ba.Problem(A.cam.copy(), A.group, A.intr.copy(), A.sheet.copy(), np.concatenate([X, A.X[used]]),
                   np.concatenate([oc, A.obs_c[keep]]), np.concatenate([op, len(X) + pid]),
                   np.concatenate([uv, A.obs_uv[keep]]), ec, E, size=A.size, sheet_sigma=A.sheet_sigma,
                   sheet_size=A.sheet_size, f0=A.f0, curl_mean=A.curl_mean, obs_px=np.concatenate([px, np.full(keep.sum(), A.px_point)]))
    r = ba.solve(P, iters=12, tol=1e-5)
    rel = r["point_px"] / P.px
    s = max(float(1.4826 * np.median(rel[:len(oc)])) / 1.18, 0.3)      # the claimed accuracy, corrected by what is seen
    good = rel < 4.5 * max(s, 1.0)
    cnt = np.bincount(P.obs_p[good], minlength=len(P.X)) >= 3
    good &= cnt[P.obs_p]
    P.X, P.obs_p = P.X[cnt], (np.cumsum(cnt) - 1)[P.obs_p[good]]
    fine = np.arange(len(good))[good] < len(oc)
    P.obs_c, P.obs_uv, P.obs_px = P.obs_c[good], P.obs_uv[good], P.obs_px[good] * np.where(fine, s, 1.0)
    r = ba.solve(P, iters=25, tol=1e-7)
    cov, st = _summary(P, r)
    stats = dict(sol.stats, **st, tie_rms=float(np.sqrt(np.mean(r["point_px"][fine] ** 2) / 2)), ties=int(fine.sum()))
    return Solution(sol.photos, P, cov, stats)


def _place(k, feat, feats, P, intr, good):
    """Pose of one photo from surface details whose 3D position is already known.

    Rescues photos in which the sheet was cut off or mistaken for something else.
    Returns R, t and the matches with each other photo, or None."""
    X, uv, links = [], [], {}
    for j in good:
        o = P.obs_c == j
        m = match(feat[1], feats[j][1])
        if len(m) < 8 or not o.any():
            continue
        d, i = cKDTree(P.obs_uv[o]).query(feats[j][0][m[:, 1]])
        ok = d < 0.05
        links[j] = m
        X.append(P.X[P.obs_p[o][i[ok]]])
        uv.append(feat[0][m[ok, 0]])
    if not X or sum(map(len, X)) < 40:
        return None
    X, uv = np.concatenate(X), np.concatenate(uv)
    K = np.array([[intr[0], 0, intr[1]], [0, intr[0], intr[2]], [0, 0, 1.0]])
    dist = np.array([intr[3], intr[4], intr[6], intr[7], intr[5]])
    ok, rv, tv, inl = cv2.solvePnPRansac(X, uv.reshape(-1, 1, 2), K, dist, iterationsCount=2000, reprojectionError=6.0, confidence=0.9999)
    if not ok or inl is None or len(np.unique(uv[inl.ravel()].round(1), axis=0)) < 25 or len(inl) < 0.2 * len(uv):
        return None
    inl = inl.ravel()
    ok, rv, tv = cv2.solvePnP(X[inl], uv[inl].reshape(-1, 1, 2), K, dist, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    R, t = cv2.Rodrigues(rv)[0], tv.ravel()
    return (R, t, links) if camera_center(R, t)[2] > 10 else None


def solve_cameras(photos, n_groups, sheet_size=(297.0, 210.0), sheet_sigma=(0.5, 0.5), log=print):
    """Full camera solve. Photos that cannot be used are dropped with a reason in .why"""
    n_in = len(photos)
    dropped = []
    G = n_groups
    size = np.zeros((G, 2))
    f0 = np.zeros(G)
    for p in photos:
        H, W = p.green.shape
        size[p.group] = W, H
        f0[p.group] = (p.f_hint or F_GUESS) * max(W, H)
    # pictures without lens data (video frames, edited photos): work the zoom out from the sheet
    for g in range(G):
        mine = [p for p in photos if p.group == g]
        if mine and mine[0].f_hint is None:
            f0[g] *= guess_zoom([mine[i] for i in np.unique(np.linspace(0, len(mine) - 1, 12).astype(int))], sheet_size)
    intr = np.zeros((G, N_INTR))
    intr[:, 0], intr[:, 1], intr[:, 2] = f0, size[:, 0] / 2 - 0.5, size[:, 1] / 2 - 0.5
    q = sheet_params(*sheet_size)

    log("Finding the sheet in every photo")
    known = marker_corners_world()

    def find(p):
        p.markers = _markers(p.green)
        it = intr[p.group]
        if p.markers:
            obj = np.concatenate([known[k] for k in p.markers])
            img = np.concatenate(list(p.markers.values()))
            K = np.array([[it[0], 0, it[1]], [0, it[0], it[2]], [0, 0, 1.0]])
            ok, rv, tv, inl = cv2.solvePnPRansac(obj, img.reshape(-1, 1, 2), K, None, reprojectionError=12.0)
            if ok and len(inl) >= 8:
                R, t = cv2.Rodrigues(rv)[0], tv.ravel()
                S = clean_samples(sample_edges(p.green, SRGB_LUT, R, t, it, q, 40, 22.0))
                if len(S) >= 30:
                    R, t, _, _ = fit_pose_to_edges(S, R, t, it, q)
                p.R, p.t, p.flip_known = R, t, True
                return
        r = detect_sheet(p.green, it, *sheet_size)
        if r is None or r["inliers"] < 0.35:
            p.why = "the whole sheet could not be found"
            return
        p.R, p.t = r["R"], r["t"]
        if p.hint is not None:
            hR, ht = p.hint
            a = _angle((p.R, p.t), (hR, ht))
            fR, ft = flip_pose(p.R, p.t)
            b = _angle((fR, ft), (hR, ht))
            if min(a, b) < 30 and abs(a - b) > 30:
                if b < a:
                    p.R, p.t = fR, ft
                p.hinted = True         # believed, but surface texture can overrule it

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(find, photos))
    cnt = np.bincount([p.group for p in photos if p.R is not None], minlength=G)
    for p in photos:
        if p.R is not None and cnt[p.group] < 5 and cnt.max() >= 12:
            p.R, p.why = None, "taken with a different lens, zoom or picture size than the rest"
    lost = [p for p in photos if p.R is None]
    photos = [p for p in photos if p.R is not None]
    dropped += lost
    if len(photos) < 8:
        raise ScanError(f"The A4 sheet was only found in {len(photos)} of {n_in} photos. Keep all four corners "
                        "in view, and use a table that is clearly darker than the paper.")

    # first solve from the sheet outline alone: gives a usable focal length and lens shape
    group = np.array([p.group for p in photos])
    cams = np.zeros((len(photos), ba.CAM))
    for i, p in enumerate(photos):
        cams[i, :3], cams[i, 3:6] = rotvec(p.R), p.t
    empty = dict(X=np.zeros((0, 3)), obs_c=np.zeros(0, np.int64), obs_p=np.zeros(0, np.int64),
                 obs_uv=np.zeros((0, 2)))
    common = dict(size=size, sheet_sigma=sheet_sigma, sheet_size=sheet_size, f0=f0)
    log("Calibrating the lens from the sheet")
    for rnd, hw in enumerate((14.0, 9.0, 8.0)):
        ec, E = _edge_table(photos, cams, intr, group, q, hw=hw)
        P = ba.Problem(cams, group, intr, q, edge_c=ec, edge=E, curl_sigma=0.02 if rnd == 0 else 0.3, **empty, **common)
        r = ba.solve(P, iters=20)
        cams, intr, q = P.cam, P.intr, P.sheet
    for i, p in enumerate(photos):
        p.R, p.t = rodrigues(cams[i, :3]), cams[i, 3:6].copy()

    log("Matching surface texture between photos")
    with ThreadPoolExecutor(4) as ex:
        feats = list(ex.map(lambda p: extract(p.green), photos))
    use_markers = sum(bool(p.markers) for p in photos) >= 0.5 * len(photos)
    main, pairs = _resolve_flips(photos, feats, intr, log)
    if len(main) < max(8, 0.5 * len(photos)):
        raise ScanError("The photos could not be tied together. A blank sheet looks the same from both ends, so the "
                        "tool needs some visible texture: use a patterned table or newspaper under the sheet, "
                        "take photos closer together, or print the marker sheet.")
    remap = {k: i for i, k in enumerate(main)}
    spare = [(p, feats[k]) for k, p in enumerate(photos) if k not in remap]
    for p, _ in spare:
        p.why = "no texture in common with the other photos"
        dropped.append(p)
    big = np.bincount(group, minlength=G)
    spare += [(p, None) for p in lost if big[p.group] >= 5]
    for i, p in enumerate(photos):
        cams[i, :3], cams[i, 3:6] = rotvec(p.R), p.t
    photos = [photos[k] for k in main]
    feats = [feats[k] for k in main]
    cams, group = cams[main], group[main]
    pairs = {(remap[i], remap[j]): m for (i, j), m in pairs.items()}
    log(f"Solving {len(photos)} camera positions")
    for rnd in range(3):
        ec, E = _edge_table(photos, cams, intr, group, q, hw=8.0)
        X, oc, op, uv = _build_points(photos, feats, pairs, cams, intr, group, use_markers)
        P = ba.Problem(cams, group, intr, q, X, oc, op, uv, ec, E, **common)
        for px in (6.0, 2.5):
            r = ba.solve(P, iters=15, tol=1e-4)
            _drop_outliers(P, r, px)
        r = ba.solve(P, iters=30, tol=1e-6 if rnd == 2 else 1e-4)
        cams, intr, q = P.cam, P.intr, P.sheet
        if rnd == 2:
            break
        # a photo that shares almost nothing with the solution is in the wrong place
        seen = np.bincount(P.obs_c, minlength=len(photos))
        weak = [i for i in range(len(photos)) if seen[i] < max(15, 0.06 * np.median(seen))]
        good = [i for i in range(len(photos)) if i not in weak]
        its = [ba.cam_intr(intr[group[i]], cams[i]) for i in range(len(photos))]

        def link(k, R, t, links):
            for j in [x for x in pairs if k in x]:
                del pairs[j]
            it = intr[group[k]]
            for j, m in links.items():
                e = epipolar_error(R, t, rodrigues(cams[j, :3]), cams[j, 3:6], rays_of(it, feats[k][0][m[:, 0]]),
                                   rays_of(its[j], feats[j][0][m[:, 1]]), it[0])
                m = m[e < 0.0025 * size[group[k]][0]]
                if len(m) >= 10:
                    pairs[(k, j) if k < j else (j, k)] = m if k < j else m[:, ::-1]

        gone = []
        for i in weak:
            r2 = _place(i, feats[i], feats, P, intr[group[i]], good)
            if r2 is None:
                photos[i].why = "it does not fit together with the other photos"
                gone.append(i)
                continue
            cams[i] = 0
            cams[i, :3], cams[i, 3:6] = rotvec(r2[0]), r2[1]
            link(i, *r2)
        if rnd == 0:
            for p, f in spare:
                f = f or extract(p.green)
                r2 = _place(len(photos), f, feats, P, intr[p.group], good)
                if r2 is None:
                    continue
                dropped[:] = [d for d in dropped if d is not p]
                p.why = ""
                photos.append(p)
                feats.append(f)
                group = np.append(group, p.group)
                row = np.zeros((1, cams.shape[1]))
                row[0, :3], row[0, 3:6] = rotvec(r2[0]), r2[1]
                cams = np.vstack([cams, row])
                link(len(photos) - 1, *r2)
        if gone:
            keep = [i for i in range(len(photos)) if i not in gone]
            dropped += [photos[i] for i in gone]
            new = {k: i for i, k in enumerate(keep)}
            photos, feats = [photos[i] for i in keep], [feats[i] for i in keep]
            cams, group = cams[keep], group[keep]
            pairs = {(new[a], new[b]): m for (a, b), m in pairs.items() if a in new and b in new}
    seen = np.bincount(P.obs_c, minlength=len(photos))
    if (seen < 10).any() and not use_markers:
        raise ScanError("Some photos do not fit together with the rest. This usually means the object or sheet moved "
                        "during the scan. Please scan again without touching either.")
    cov, st = _summary(P, r)
    stats = dict(used=len(photos), given=n_in, points=len(P.X), point_rms=r["point_rms"], markers=use_markers,
                 dropped=[(p.path.name, p.why) for p in dropped], **st)
    for p, c in zip(photos, cams):
        p.R, p.t = rodrigues(c[:3]), c[3:6].copy()
    sol = Solution(photos, P, cov, stats)
    level(sol)
    return sol
