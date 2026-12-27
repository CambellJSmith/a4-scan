"""Texture matching between photos."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import pixels_to_rays


def extract(green, limit=7000):
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=0.012, edgeThreshold=12)
    kp, de = sift.detectAndCompute(green, None)
    if de is None or len(kp) < 2:
        return np.zeros((0, 2)), np.zeros((0, 128), np.float32)
    xy = np.array([k.pt for k in kp])
    de = de.astype(np.float32)
    de = np.sqrt(de / (de.sum(1, keepdims=True) + 1e-9))        # RootSIFT
    return xy, de


def match(d1, d2, ratio=0.82):
    """Mutual nearest neighbours passing the ratio test."""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    s = d1 @ d2.T
    j = np.argmax(s, 1)
    i = np.arange(len(d1))
    b1 = s[i, j]
    back = np.argmax(s, 0)
    s[i, j] = -1
    b2 = s.max(1)
    e1, e2 = np.sqrt(np.maximum(2 - 2 * b1, 0)), np.sqrt(np.maximum(2 - 2 * b2, 1e-12))
    ok = (back[j] == i) & (e1 < ratio * e2)
    return np.column_stack([i[ok], j[ok]])


def epipolar_error(R1, t1, R2, t2, x1, x2, f):
    """Sampson distance in pixels for undistorted normalised points."""
    R = R2 @ R1.T
    t = t2 - R @ t1
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    E = tx @ R
    a = np.column_stack([x1, np.ones(len(x1))])
    b = np.column_stack([x2, np.ones(len(x2))])
    l2, l1 = a @ E.T, b @ E
    num = np.abs((b * l2).sum(1))
    den = np.sqrt(l2[:, 0] ** 2 + l2[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2) + 1e-15
    return num / den * f


class Tracks:
    """Union-find over (image, keypoint); a track may hold one keypoint per image."""

    def __init__(self, counts):
        self.off = np.concatenate([[0], np.cumsum(counts)])
        self.par = np.arange(self.off[-1])

    def find(self, a):
        while self.par[a] != a:
            self.par[a] = self.par[self.par[a]]
            a = self.par[a]
        return a

    def add(self, i, j, pairs):
        for a, b in pairs:
            ra, rb = self.find(self.off[i] + a), self.find(self.off[j] + b)
            if ra != rb:
                self.par[rb] = ra

    def build(self, min_len=3):
        root = np.array([self.find(a) for a in range(len(self.par))])
        order = np.argsort(root, kind="stable")
        img = np.searchsorted(self.off, order, side="right") - 1
        rs = root[order]
        out = []
        cut = np.nonzero(np.diff(rs))[0] + 1
        for seg_i, seg_o in zip(np.split(img, cut), np.split(order, cut)):
            if len(seg_i) < min_len:
                continue
            u, n = np.unique(seg_i, return_counts=True)
            good = np.isin(seg_i, u[n == 1])            # ambiguous repeats are dropped
            if good.sum() >= min_len:
                out.append((seg_i[good], seg_o[good] - self.off[seg_i[good]]))
        return out


def triangulate(Rs, ts, rays):
    """Linear least-squares intersection of viewing rays (normalised coordinates)."""
    A = []
    for R, t, x in zip(Rs, ts, rays):
        P = np.column_stack([R, t])
        A += [x[0] * P[2] - P[0], x[1] * P[2] - P[1]]
    A = np.array(A)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    M, b = A[:, :3], -A[:, 3]
    return np.linalg.lstsq(M, b, rcond=None)[0]


def rays_of(intr, xy):
    return pixels_to_rays(np.asarray(intr, float), np.asarray(xy, float).reshape(-1, 2))
