"""Camera model and small geometric helpers.

Conventions
-----------
World: millimetres. The top face of the A4 sheet is z = 0, z points up, the
origin is the centre of the sheet, x runs along the 297 mm side.
Camera: x_cam = R @ X + t, x right, y down, z forward.
Intrinsics vector: [f, cx, cy, k1, k2, k3, p1, p2], f and c in pixels.
Pixel centres are at integer coordinates (OpenCV convention).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

A4_W = 297.0
A4_H = 210.0
N_INTR = 8


@njit(cache=True, fastmath=True)
def distort(x, y, k1, k2, k3, p1, p2):
    r2 = x * x + y * y
    rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


@njit(cache=True, fastmath=True)
def undistort_pt(xd, yd, k1, k2, k3, p1, p2):
    x, y = xd, yd
    for _ in range(12):
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / rad
        y = (yd - dy) / rad
    return x, y


@njit(cache=True)
def rodrigues(w):
    """Rotation vector -> matrix, stable near zero."""
    th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
    if th2 < 1e-16:
        a, b = 1.0 - th2 / 6.0, 0.5 - th2 / 24.0
    else:
        th = np.sqrt(th2)
        a, b = np.sin(th) / th, (1.0 - np.cos(th)) / th2
    R = np.empty((3, 3))
    x, y, z = w[0], w[1], w[2]
    R[0, 0] = 1 - b * (y * y + z * z)
    R[1, 1] = 1 - b * (x * x + z * z)
    R[2, 2] = 1 - b * (x * x + y * y)
    R[0, 1] = b * x * y - a * z
    R[1, 0] = b * x * y + a * z
    R[0, 2] = b * x * z + a * y
    R[2, 0] = b * x * z - a * y
    R[1, 2] = b * y * z - a * x
    R[2, 1] = b * y * z + a * x
    return R


@njit(cache=True, parallel=True)
def project_points(R, t, intr, X):
    """Project Nx3 world points. Returns Nx2 pixels and N depths."""
    n = X.shape[0]
    out = np.empty((n, 2))
    z = np.empty(n)
    f, cx, cy = intr[0], intr[1], intr[2]
    for i in prange(n):
        xc = R[0, 0] * X[i, 0] + R[0, 1] * X[i, 1] + R[0, 2] * X[i, 2] + t[0]
        yc = R[1, 0] * X[i, 0] + R[1, 1] * X[i, 1] + R[1, 2] * X[i, 2] + t[1]
        zc = R[2, 0] * X[i, 0] + R[2, 1] * X[i, 1] + R[2, 2] * X[i, 2] + t[2]
        z[i] = zc
        if zc <= 1e-6:
            out[i, 0] = np.nan
            out[i, 1] = np.nan
            continue
        xd, yd = distort(xc / zc, yc / zc, intr[3], intr[4], intr[5], intr[6], intr[7])
        out[i, 0] = f * xd + cx
        out[i, 1] = f * yd + cy
    return out, z


@njit(cache=True, parallel=True)
def pixels_to_rays(intr, uv):
    """Undistorted normalised camera coordinates (x, y) for Nx2 pixels."""
    n = uv.shape[0]
    out = np.empty((n, 2))
    for i in prange(n):
        x, y = undistort_pt((uv[i, 0] - intr[1]) / intr[0], (uv[i, 1] - intr[2]) / intr[0],
                            intr[3], intr[4], intr[5], intr[6], intr[7])
        out[i, 0] = x
        out[i, 1] = y
    return out


def camera_center(R, t):
    return -R.T @ t


def look_at(eye, target, up=(0, 0, 1.0), roll=0.0):
    """World->camera (R, t) for a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    c, s = np.cos(roll), np.sin(roll)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R
    return R, -R @ eye


def paper_corners(w=A4_W, h=A4_H):
    return np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                     [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], float)


def scaled_intr(intr, s):
    """Intrinsics for an image resized by factor s (pixel-centre correct)."""
    out = np.array(intr, float)
    out[0] *= s
    out[1] = (out[1] + 0.5) * s - 0.5
    out[2] = (out[2] + 0.5) * s - 0.5
    return out


def rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


SRGB_LUT = np.where(np.arange(256) / 255.0 <= 0.04045, np.arange(256) / 255.0 / 12.92,
                    ((np.arange(256) / 255.0 + 0.055) / 1.055) ** 2.4).astype(np.float32)
