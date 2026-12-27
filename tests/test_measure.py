"""Measuring on perfect shapes with known noise: the answer must be right and inside its own ±."""
import numpy as np
import pytest

from a4scan import mesh
from a4scan.measure import Cloud
from a4scan.pipeline import NOMINAL_SD, scale_from_refs

GSD = 0.2


def box(l, w, h, n=30000, noise=0.02, yaw=0.0, seed=0):
    r = np.random.default_rng(seed)
    P, N = [], []
    for ax, s, area in ((0, 1, w * h), (0, -1, w * h), (1, 1, l * h), (1, -1, l * h), (2, 1, l * w)):
        k = int(n * area / (2 * w * h + 2 * l * h + l * w))
        p = (r.random((k, 3)) - 0.5) * [l, w, h]
        p[:, ax] = s * [l, w, h][ax] / 2
        m = np.zeros((k, 3))
        m[:, ax] = s
        P.append(p + m * r.normal(0, noise, (k, 1)))
        N.append(m)
    P, N = np.vstack(P) + [0, 0, h / 2], np.vstack(N)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.column_stack([P @ R.T, N @ R.T, np.full(len(P), 0.02)])


def round_shape(kind, d, h=60, n=20000, noise=0.02, seed=1):
    r = np.random.default_rng(seed)
    if kind == "ball":
        N = r.normal(size=(n, 3))
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        N = N[N[:, 2] > -0.4]
        P = N * (d / 2 + r.normal(0, noise, (len(N), 1))) + [0, 0, d / 2]
    else:
        a = r.random(n) * 2 * np.pi
        N = np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
        P = N * (d / 2 + r.normal(0, noise, (n, 1)))
        P[:, 2] = r.random(n) * h
    return np.column_stack([P, N, np.full(len(P), 0.02)])


def inside(m, true):
    assert abs(m["mm"] - true) <= m["u95"], m


@pytest.mark.parametrize("yaw", [0.0, 0.4, 1.3])
def test_overall_size_of_a_box(yaw):
    s = Cloud(box(80, 50, 40, yaw=yaw), GSD, 1.0, 0.0002).overall()
    inside(s["length"], 80)
    inside(s["width"], 50)
    inside(s["height"], 40)
    assert s["length"]["u95"] < 0.12


def test_face_to_face_and_height():
    c = Cloud(box(80, 50, 40), GSD, 1.0, 0.0002)
    m = c.between([40, 3, 20], [-40, -5, 22])
    assert m["kind"] == "face to face"
    inside(m, 80)
    inside(c.height_at([5, 5, 40]), 40)
    assert c.height_at([40, 0, 20]) is None


@pytest.mark.parametrize("kind,d", [("cylinder", 60), ("cylinder", 12), ("ball", 40)])
def test_diameters(kind, d):
    Q = round_shape(kind, d)
    m = Cloud(Q, GSD, 1.0, 0.0002).round_at(Q[np.argmin(abs(Q[:, 2] - d / 2)), :3])
    assert m["kind"] == f"{kind} diameter"
    inside(m, d)


def test_flat_box_has_no_diameter():
    assert Cloud(box(80, 50, 40), GSD).round_at([40, 0, 20]) is None


def test_scale_uncertainty_is_part_of_every_dimension():
    a = Cloud(box(80, 50, 40), GSD, 1.0, 0.0).overall()["length"]
    b = Cloud(box(80, 50, 40), GSD, 1.0, 0.002).overall()["length"]
    assert b["u95"] == pytest.approx(np.hypot(a["u95"], 2 * 80 * 0.002), rel=0.02)


REPORT = dict(sheet_solved=[297.0, 210.0], scale_rel_sd=0.0, gsd_mm=0.2)


def test_unmeasured_sheet_is_not_trusted_too_much():
    s, sd, _, warn = scale_from_refs(REPORT, {})
    assert s == 1 and sd >= NOMINAL_SD / np.hypot(297, 210) and not warn


def test_warning_about_skipping_the_sheet_size_is_true():
    """The start page and the README name a figure before there is a scan to take it from."""
    from pathlib import Path
    root = Path(__file__).parents[1]
    sd = scale_from_refs(REPORT, {})[1]
    for f in ("src/a4scan/web/index.html", "README.md"):
        text = (root / f).read_text(encoding="utf-8")
        assert f"±{200 * sd:.2f} %" in text and f"±{2 * sd * 50:.2f} mm on a 50 mm object" in text


def test_measured_sheet_sets_scale():
    s, sd, _, warn = scale_from_refs(REPORT, {"sheet": dict(w=298.0, h=210.7, sd=0.1)})
    assert s == pytest.approx(1.00336, abs=2e-4) and sd < 5e-4 and not warn


def test_wrong_sheet_size_is_reported():
    assert scale_from_refs(REPORT, {"sheet": dict(w=297.0, h=213.0, sd=0.1)})[3]


def test_references_that_disagree_widen_the_uncertainty():
    ok = {"known": [dict(solved=80, true=80.02, sd=0.02, u_fit=0.02), dict(solved=50, true=50.01, sd=0.02, u_fit=0.02)]}
    bad = {"known": [dict(solved=80, true=80.0, sd=0.02, u_fit=0.02), dict(solved=50, true=50.6, sd=0.02, u_fit=0.02)]}
    a, b = scale_from_refs(REPORT, ok), scale_from_refs(REPORT, bad)
    assert not a[3] and b[3] and b[1] > 5 * a[1]


def test_reading_that_does_not_fit_the_sheet_is_questioned():
    wrong = scale_from_refs(REPORT, {"known": [dict(solved=80, true=85.0, sd=0.03, u_fit=0.03)]})
    right = scale_from_refs(REPORT, {"known": [dict(solved=80, true=80.3, sd=0.03, u_fit=0.03)]})
    assert wrong[3] and abs(wrong[0] - 1) <= 2.1 * wrong[1]       # the +/- still reaches the sheet's own answer
    assert not right[3] and right[1] < 1e-3


def test_mesh_is_closed_and_exports_in_millimetres():
    Q = np.column_stack([box(40, 30, 20, n=40000), np.zeros((0 + len(box(40, 30, 20, n=40000)), 3))])
    r = np.random.default_rng(3)
    base = np.column_stack([(r.random((4000, 2)) - 0.5) * [39.5, 29.5], np.zeros((4000, 3)), -np.ones(4000)])
    V, F, measured, contact = mesh.surface(Q, base, 0.4)
    assert mesh.is_watertight(F)
    assert mesh.volume(V, F) == pytest.approx(24000, rel=0.02)
    assert contact.any() and measured.any()
    b = mesh.to_stl(V, F)
    n = int(np.frombuffer(b[80:84], "<u4")[0])
    rec = np.frombuffer(b[84:], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    assert n == len(F) == len(rec)
    assert np.ptp(rec["v"].reshape(-1, 3), axis=0) == pytest.approx([40, 30, 20], abs=0.4)
    assert b'unit="millimeter"' in __import__("zipfile").ZipFile(__import__("io").BytesIO(mesh.to_3mf(V, F))).read("3D/3dmodel.model")[:400]


def test_overall_size_with_an_l_shaped_end_face():
    """The side of an angle bracket: fitting a bent patch over the empty corner once added 0.6 mm."""
    a, b = box(90, 60, 8, n=20000), box(8, 60, 60, n=20000, seed=5)
    b[:, 0] -= 41
    a = a[~((a[:, 0] < -37) & (a[:, 5] > 0.5))]
    b = b[~((b[:, 3] > 0.5) & (b[:, 2] < 8))]
    s = Cloud(np.vstack([a, b]), GSD, 1.0, 0.0002).overall()
    inside(s["length"], 90)
    inside(s["width"], 60)
    inside(s["height"], 60)


def test_across_a_round_side_is_its_diameter():
    c = Cloud(round_shape("cylinder", 60), GSD, 1.0, 0.0002)
    m = c.between([30, 0, 30], [-30, 0, 25])
    assert m["kind"] == "cylinder diameter"
    inside(m, 60)


def test_flat_lid_is_not_a_giant_ball():
    r = np.random.default_rng(2)
    p = r.normal(size=(9000, 2))
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * 30 * np.sqrt(r.random((9000, 1)))
    lid = np.column_stack([p, 60 + r.normal(0, 0.02, 9000), r.normal(0, 0.01, (9000, 2)), np.ones(9000), np.full(9000, 0.02)])
    Q = np.vstack([round_shape("cylinder", 60), lid])
    c = Cloud(Q, GSD, 1.0, 0.0002)
    for x in ([0, 0, 60], [8, 0, 60], [-10, 15, 60], [3, -22, 60]):
        assert c.round_at(x) is None
        inside(c.height_at(x), 60)


def test_exported_model_is_no_larger_than_the_stated_size():
    Q = box(40, 30, 20, n=40000, yaw=0.5)
    base = np.zeros((0, 6))
    V, F, *_ = mesh.surface(Q, base, 0.4)
    size = Cloud(Q, GSD).overall()
    V = mesh.clamp(V, Q, base, size)
    for d, k in zip([*size["frame"], [0, 0, 1]], ("length", "width", "height")):
        assert np.ptp(V @ np.array(d)) == pytest.approx(size[k]["mm"], abs=0.15)


def test_missing_underside_is_reported_only_when_it_is_missing():
    from a4scan.pipeline import checks
    rep = dict(REPORT, edge_rms_px=0.2, point_rms_px=0.4, photos_used=40, photos_given=40, azimuth=list(range(0, 360, 20)),
               measured_share=0.97, curl_mm=0.0)
    find = lambda low: [c["text"] for c in checks(rep, 1e-3, "x", low) if c["name"] == "Underside"]
    assert not find(0.0) and "12.8 mm" in find(12.8)[0]
