"""Finding the sheet in ray-traced photos whose camera position is known exactly."""
import json

import cv2
import numpy as np
import pytest

from a4scan.geometry import camera_center, look_at
from a4scan.live import Tracker, guess_intr
from a4scan.paper import ZOOMS, ZoomVote, detect_sheet, flip_pose
from a4scan.solve import F_GUESS
from a4scan.synth import Phone, render_dataset, scenes


@pytest.fixture(scope="module")
def shots(tmp_path_factory):
    d = tmp_path_factory.mktemp("shots")
    eyes = ([330, -190, 290], [-260, -240, 330], [60, 300, 380], [-300, 120, 250])
    poses = [look_at(np.array(e, float), np.array([4.0, -3, 10])) for e in eyes]
    render_dataset(scenes()["block"], d, ph=Phone(width=1280, height=720), poses=poses, spp=4, quiet=True)
    cams = json.loads((d / "truth.json").read_text())["cams"]
    return [(cv2.imread(str(d / f"img_{i:03d}.jpg"))[:, :, 1].copy(), np.array(c["R"]), np.array(c["t"]), c["intr"][0]) for i, c in enumerate(cams)]


def miss(R, t, Rt, tt):
    C = camera_center(Rt, tt)
    return min(np.linalg.norm(camera_center(R, t) - C), np.linalg.norm(camera_center(*flip_pose(R, t)) - C))


def test_sheet_gives_the_camera_position(shots):
    for g, R, t, f in shots:
        d = detect_sheet(g, guess_intr(1280, 720, f / 1280))
        assert d is not None and miss(d["R"], d["t"], R, t) < 5


@pytest.mark.parametrize("crop", [1.0, 0.8, 0.6])
def test_unknown_zoom_is_found_from_the_sheet(shots, crop):
    v = ZoomVote()
    w, h = int(1280 * crop), int(720 * crop)
    for g, _, _, f in shots:
        x, y = (1280 - w) // 2, (720 - h) // 2
        d = detect_sheet(g[y:y + h, x:x + w].copy(), guess_intr(w, h), zooms=ZOOMS)
        if d:
            v.add(d)
    assert v.n >= 2
    assert v.best()[0] * F_GUESS * w == pytest.approx(np.mean([s[3] for s in shots]), rel=0.04)


def test_live_tracker_asks_for_a_photo_once_per_angle(shots):
    tr = Tracker()
    for g, R, t, _ in shots:
        tr.pose = None
        answers = [tr.frame(g) for _ in range(8)]
        assert answers[-1]["found"]
        assert miss(*tr.pose, R, t) < 25
    v = tr.photo(shots[-1][0], "0001.jpg")
    assert v["ok"] and v["cell"] in tr.done
    tr.last_shot = 0
    assert not any(tr.frame(shots[-1][0])["capture"] for _ in range(3))


def test_no_sheet_no_answer():
    assert detect_sheet(np.random.default_rng(0).integers(60, 90, (720, 1280), np.uint8), guess_intr(1280, 720)) is None


def test_each_camera_has_its_own_zoom():
    from a4scan.live import Tracker
    t = Tracker()
    wide, square = np.zeros((540, 960), np.uint8), np.zeros((720, 960), np.uint8)
    a = t.focal("one", "frame", wide)
    assert t.focal("one", "frame", wide) is a
    assert t.focal("one", "frame", wide.T) is a             # the same camera, held upright
    others = [t.focal("two", "frame", wide), t.focal("one", "photo", wide), t.focal("one", "frame", square)]
    assert all(o is not a for o in others)
    for i in range(100):
        t.focal(str(i), "frame", wide)
    assert len(t.zoom) <= 16
