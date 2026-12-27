import numpy as np
import pytest

from a4scan import board, mesh, shapes, solid
from a4scan.measure import Cloud


def flat_found(rim, S, kind, th=1.6):
    S, kind = np.array(S, float), np.array(kind)
    xs, ys = np.arange(-24, 24, 0.06), np.arange(-19, 19, 0.06)
    rgb = np.full((len(ys), len(xs), 3), 0.1, np.float32)
    form = np.array([board.Layout.form_of(s) for s in S])
    inside = np.full(len(S), -1)
    for i in np.nonzero(kind == shapes.HOLE)[0]:
        for j in np.nonzero(kind == shapes.PAD)[0]:
            if board.distance(S[i:i + 1, :2], S[j])[0] < 0:
                inside[i] = j
    return board.Found(np.eye(3), np.array([10.0, -5, th]), th, rim, S, kind, form, np.full((len(S), 3), 0.003), inside, 0.2,
                       board.Picture(xs, ys, rgb, rgb[..., 0]), np.zeros((0, 3)))


RIM = board.Rim(np.array([0, 0, 20, 15, 2, 0.0]), shapes.ROUNDED, 1.0, 0.004, 0.001, None, None)
S = [[-15, 10, 1.6, 1.6, 1.6, 0], [0, 0, 0.9, 0.9, 0.9, 0], [0, 0, 0.5, 0.5, 0.5, 0], [8, 0, 1.5, 0.95, 0.95, 0.3], [8, 0, 1.0, 0.5, 0.5, 0.3],
     [0, 8, 0.8, 0.3, 0, 0]]
KIND = [1, 0, 1, 0, 1, 0]


def test_plate_is_exact_and_closed():
    f = flat_found(RIM, S, KIND)
    V, F, C, m, c, Q, used = board.build(f)
    assert used.sum() == 3 and mesh.is_watertight(F)
    true = (40 * 30 - (4 - np.pi) * 4 - np.pi * (1.6 ** 2 + 0.5 ** 2) - (np.pi * 0.25 + 2 * 0.5 * 2 * 0.5)) * 1.6
    assert mesh.volume(V, F) == pytest.approx(true, rel=2e-4)
    assert V[:, 2].min() == 0 and V[:, 2].max() == pytest.approx(1.6)
    r = np.linalg.norm(V[:, :2] - [10, -5], axis=1)         # nothing may be left inside the drilled hole
    assert r.min() == pytest.approx(0.5, abs=0.002)
    size = Cloud(Q, 0.2).overall()
    assert size["length"]["mm"] == pytest.approx(40, abs=0.01) and size["width"]["mm"] == pytest.approx(30, abs=0.01)
    assert size["height"]["mm"] == pytest.approx(1.6, abs=0.005)


def test_tools_use_the_exact_shapes():
    f = flat_found(RIM, S, KIND)
    V, F, C, m, c, Q, used = board.build(f)
    cl = Cloud(Q, 0.2, exact=board.table(f, used))
    at = lambda x, y, z=1.6: np.array([10 + x, -5 + y, z])
    big = cl.round_at(at(-15 + 1.6, 10, 0.8))
    assert big["kind"] == "hole diameter" and big["mm"] == pytest.approx(3.2, abs=1e-6) and big["u95"] < 0.1
    assert cl.round_at(at(0.7, 0))["mm"] == pytest.approx(1.8, abs=1e-6)            # the ring
    assert cl.round_at(at(0.52, 0))["mm"] == pytest.approx(1.0, abs=1e-6)           # the hole in it
    d = cl.between(at(-15 + 1.7, 10), at(0.52, 0))
    assert d["kind"] == "centre to centre" and d["mm"] == pytest.approx(np.hypot(15, 10), abs=1e-6)
    w = cl.between(at(-0.7, 8), at(0.7, 8))
    assert w["kind"] == "length" and w["mm"] == pytest.approx(1.6, abs=1e-6) and "0.60" in w["note"]
    e = cl.between(at(-15 + 1.7, 10), at(-20, 0, 0.8))
    assert e["kind"] == "centre to edge" and e["mm"] == pytest.approx(5, abs=0.01)
    assert cl.height_at(at(4, 4))["mm"] == pytest.approx(1.6, abs=0.005)


def test_free_outline_keeps_straight_sides_and_corners():
    L = np.array([[0, 0], [30, 0], [30, 12], [14, 12], [14, 25], [0, 25.0]])
    P = board._even(solid.divide(L, 0.6), 0.6) + np.random.default_rng(1).normal(0, 0.005, (1, 2))
    P = P + np.random.default_rng(2).normal(0, 0.006, P.shape)
    out = board._straight(P, 0.035)
    assert abs(solid.area(out)) == pytest.approx(30 * 12 + 14 * 13, rel=1e-3)
    assert all(np.linalg.norm(out - q, axis=1).min() < 0.06 for q in L)


@pytest.mark.parametrize("s", [[0, 0, 0.5, 0.5, 0.5, 0], [0, 0, 1.0, 0.4, 0.4, 0.7], [0, 0, 0.7, 0.15, 0, 0.2], [0, 0, 0.8, 0.6, 0.2, 1.0]])
def test_soft_outline_covers_the_right_area(s):
    s = np.array(s, float)
    x = np.arange(-2, 2, 0.02)
    J = np.array([1.0, 0, 0, 1.0])
    c, k = np.cos(s[5]), np.sin(s[5])
    t = sum(shapes._soft(a, b, s, c, k, J, 0.12) for a in x for b in x) * 0.02 ** 2
    assert t == pytest.approx(abs(solid.area(solid.ring(s))), rel=0.012)


def test_around_follows_the_outline():
    for s in ([1, 2, 5, 3, 1, 0.4], [0, 0, 2, 2, 2, 0], [0, 0, 6, 4, 0, 1.0]):
        E = board.around(np.array(s, float), 0.3, 1.0 if s[4] == 0 else 0)
        assert np.abs(board.distance(E[:, :2], np.array(s, float))).max() < 1e-9
        assert np.allclose(board.distance(E[:, :2] + 0.01 * E[:, 2:4], np.array(s, float)), 0.01, atol=1e-3)


def test_plate_is_closed():
    """Slanted straight sides are full of points that are almost, but not quite, on one line."""
    rng = np.random.default_rng(3)
    for i in range(24):
        a, L, W = rng.uniform(0, np.pi), rng.uniform(10, 50), rng.uniform(8, 30)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        o = solid.ring(np.array([0, 0, L / 2, W / 2, rng.choice([0, 1.0, 3.0]), a]), most=0.4)
        if i % 2:
            q = np.array([[0, 0], [L, 0], [L, W], [0.7 * L, W], [0.7 * L, 0.8 * W], [0.4 * L, 0.8 * W], [0.4 * L, W], [0, W]])
            o = solid.divide((q - [L / 2, W / 2]) @ R, 0.4)
        cuts = [solid.ring(np.array([*(np.array([x * L, y * W]) @ R), r, r, r, 0.0])) for x, y, r in ((0, 0, 1.0), (-0.3, -0.2, 0.15), (0.3, -0.2, 0.5))]
        V, F, _, _ = solid.plate(o, cuts, 1.6, spacing=0.5)
        assert mesh.is_watertight(F)
        true = 1.6 * (abs(solid.area(o)) - sum(abs(solid.area(h)) for h in cuts))
        assert abs(mesh.volume(V, F) - true) < 1e-3 * true
