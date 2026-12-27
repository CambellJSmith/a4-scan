import numpy as np
import pytest

from a4scan.geometry import camera_center, distort, look_at, pixels_to_rays, project_points, undistort_pt


def test_lens_model_inverts():
    k = (0.08, -0.12, 0.05, 0.0006, -0.0004)
    for x, y in [(0, 0), (0.5, -0.3), (-0.6, 0.35)]:
        u, v = undistort_pt(*distort(x, y, *k), *k)
        assert abs(u - x) < 1e-8 and abs(v - y) < 1e-8


def test_projection_and_rays_agree():
    R, t = look_at(np.array([200.0, -250, 300]), np.zeros(3))
    intr = np.array([2000, 1270, 730, 0.05, -0.08, 0.02, 3e-4, -2e-4])
    X = np.array([[10.0, 20, 0], [-60, 40, 30]])
    uv, z = project_points(R, t, intr, X)
    ray = np.column_stack([pixels_to_rays(intr, uv), np.ones(2)]) @ R
    C = camera_center(R, t)
    for r, x in zip(ray, X):
        r = r / np.linalg.norm(r)
        assert np.linalg.norm(np.cross(r, x - C)) < 1e-4


@pytest.mark.parametrize("shape,want", [("ball", -2 / 30), ("can", -1 / 30), ("flat", 0.0)])
def test_curvature_of_known_shapes(shape, want):
    """The measuring patches are bent by this, so it decides whether round things come out too thin."""
    from a4scan.dense import curvature
    rng = np.random.default_rng(1)
    a, b = rng.uniform(-0.5, 0.5, (2, 12000))
    R = 30.0
    if shape == "ball":
        n = np.column_stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
        X = R * n
    elif shape == "can":
        n = np.column_stack([np.cos(a), np.sin(a), 0 * a])
        X = R * n + np.outer(R * b, [0, 0, 1])
    else:
        n = np.tile([1.0, 0, 0], (len(a), 1))
        X = np.column_stack([0 * a, R * a, R * b])
    X = X + n * rng.normal(0, 0.01, (len(a), 1))
    P = np.column_stack([X, n, np.full(len(a), 0.01)])
    c = curvature(P, 2.0)
    inner = (np.abs(a) < 0.4) & (np.abs(b) < 0.4)
    assert abs(np.median(c[inner, 0] + c[inner, 2]) - want) < 0.12 / R


def test_table_gives_the_ground_level_when_the_sheet_curls():
    from a4scan.solve import table_plane
    rng = np.random.default_rng(4)
    X = np.column_stack([rng.uniform(-300, 300, 4000), rng.uniform(-250, 250, 4000), np.zeros(4000)])
    X[:, 2] = 0.002 * X[:, 0] - 0.001 * X[:, 1] - 0.8 + rng.normal(0, 0.15, 4000)
    X[::9, 2] += rng.uniform(0, 8, len(X[::9]))          # other things lying about
    (a, b, c), sd = table_plane(X, 297.0, 210.0)
    assert abs(a - 0.002) < 2e-4 and abs(b + 0.001) < 2e-4 and abs(c + 0.8) < 0.04 and sd < 0.1
    assert table_plane(X[X[:, 0] > 0], 297.0, 210.0) is None        # table seen on one side only
    assert table_plane(X[:50], 297.0, 210.0) is None
