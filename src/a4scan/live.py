"""Live guidance while the phone is moving: where it is, what is still missing, when to shoot."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .geometry import SRGB_LUT, camera_center, paper_corners, project_points, scaled_intr
from .paper import ZOOMS, ZoomVote, _edge_res, clean_samples, detect_sheet, fit_pose_to_edges, flip_pose, sample_edges, sheet_params
from .geometry import rotvec
from .solve import F_GUESS

# elevation band (degrees), number of directions around the object
BANDS = [(16, 38, 14), (38, 58, 12), (58, 82, 8)]


def cells():
    out = []
    for b, (lo, hi, n) in enumerate(BANDS):
        out += [(b, k, (lo + hi) / 2, 360 / n * k) for k in range(n)]
    return out


CELLS = cells()


def guess_intr(w, h, f_rel=F_GUESS):
    return np.array([f_rel * max(w, h), w / 2 - 0.5, h / 2 - 0.5, 0, 0, 0, 0, 0], float)


def view_angles(R, t):
    c = camera_center(R, t)
    return (float(np.degrees(np.arctan2(c[1], c[0])) % 360),
            float(np.degrees(np.arcsin(np.clip(c[2] / np.linalg.norm(c), -1, 1)))), float(np.linalg.norm(c)))


def cell_of(az, el):
    for i, (b, k, _, a) in enumerate(CELLS):
        lo, hi, n = BANDS[b]
        if lo <= el < hi and abs((az - a + 180) % 360 - 180) <= 180 / n:
            return i
    return None


def track(green, R, t, intr, hw):
    """Follow the sheet from a nearby known pose. None when it is lost."""
    q = sheet_params(297.0, 210.0)
    for w in (hw, max(8.0, hw * 0.45)):
        S = clean_samples(sample_edges(green, SRGB_LUT, R, t, intr, q, 30, w))
        if len(S) < 30:
            return None
        R, t, rms, inl = fit_pose_to_edges(S, R, t, intr, q, iters=8)
    r = np.abs(_edge_res(rotvec(R), t, intr, q, S)) < max(3 * rms, 1.5)
    per = [r[S[:, 0] == e].sum() / 30 for e in range(4)]
    if sum(p > 0.25 for p in per) < 3 or np.mean(per) < 0.45 or rms > 0.006 * max(green.shape):
        return None
    return R, t, float(np.median(S[r, 6])) if r.any() else 9.0, S[r]


class Focal:
    """Learns how strongly this camera zooms from the perspective of the sheet itself.

    Phones differ by 30 %, and video is often cropped, so preview and stills each get one."""

    def __init__(self):
        self.a = self.b = 0.0
        self.start = 0.0
        self.vote = ZoomVote()
        self.sure = False

    @property
    def rel(self):
        # the first estimate counts like one fair look at the sheet
        return F_GUESS * float(np.exp((self.a + self.start) / (self.b + 1.0)))

    def find(self, green):
        """Detection that also tries other zooms, until a few looks agree on one."""
        h, w = green.shape
        d = detect_sheet(green, guess_intr(w, h), zooms=ZOOMS)
        if d is not None and d["inliers"] > 0.4:
            self.vote.add(d)
            z, lead = self.vote.best()
            self.start = float(np.log(z))
            self.sure = self.vote.n >= 3 and lead > 1.5 or self.vote.n >= 8
        return d

    def learn(self, S, R, t, intr, size):
        q = sheet_params(297.0, 210.0)
        x = np.array([-0.16, 0.0, 0.16])
        now = np.log(intr[0] / (F_GUESS * size))
        for _ in range(2):
            y = []
            for d in x:
                i = intr.copy()
                i[0] *= np.exp(d)
                Rf, tf, *_ = fit_pose_to_edges(S, R, t * [1, 1, np.exp(d)], i, q, iters=10)
                y.append(float(np.mean(np.minimum(_edge_res(rotvec(Rf), tf, i, q, S) ** 2, 400.0))))
            c = np.polyfit(x, y, 2)
            if c[0] <= 0:
                return
            m = float(np.clip(-c[1] / (2 * c[0]), -0.3, 0.3))
            x = m + np.array([-0.05, 0.0, 0.05])
        # weight: how much the outline would be off (in units of 0.2 % of the picture) if f were 5 % wrong
        w = min(c[0] * 0.05 ** 2 / (0.002 * size) ** 2, 4.0)
        self.a, self.b = 0.97 * self.a + w * (now + m), 0.97 * self.b + w


class Tracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pose = None            # last (R, t)
        self.last_seen = 0.0
        self.segment = 0            # increases whenever continuity was lost
        self.prev = None
        self.still = 0
        self.done = {}              # cell -> photo name
        self.poses = {}             # photo name -> (R, t, segment)
        self.last_shot = 0.0
        self.count = 0
        self.zoom = {}              # (camera, kind of picture, shape) -> Focal

    def focal(self, cam, kind, green):
        """Zoom knowledge for this camera. Another phone, or other pictures from the same one, start afresh."""
        key = (cam[:16], kind, round(max(green.shape) / min(green.shape), 1))
        if key not in self.zoom:
            while len(self.zoom) > 15:
                self.zoom.pop(next(iter(self.zoom)))
            self.zoom[key] = Focal()
        return self.zoom[key]

    # ---------------------------------------------------------- preview frames
    def frame(self, green, cam=""):
        h, w = green.shape
        zoom = self.focal(cam, "frame", green)
        intr = guess_intr(w, h, zoom.rel)
        now = time.time()
        p = None
        if self.pose is not None and now - self.last_seen < 1.5:
            p = track(green, *self.pose, intr, 0.028 * max(w, h))
        if p is None or not zoom.sure:
            d = detect_sheet(green, intr) if zoom.sure else zoom.find(green)
            if d is not None and d["inliers"] > 0.4:
                R, t = d["R"], d["t"]
                if not zoom.sure:
                    intr = guess_intr(w, h, F_GUESS * d["zoom"])
                if self.pose is not None:
                    a = camera_center(*self.pose)
                    c0, c1 = camera_center(R, t), camera_center(*flip_pose(R, t))
                    if np.linalg.norm(c1 - a) < np.linalg.norm(c0 - a):
                        R, t = flip_pose(R, t)
                    if now - self.last_seen > 2.0:
                        self.segment += 1       # could have walked round meanwhile
                p = (R, t, 1.0)
        if p is None:
            self.still = 0
            self.prev = None
            return dict(found=False, advice="Point the camera at the sheet so all four corners show", capture=False,
                        **self.progress())
        R, t = p[:2]
        self.pose, self.last_seen = (R, t), now
        self.count += 1
        if len(p) > 3 and zoom.sure and self.count % 4 == 0:
            zoom.learn(p[3], R, t, intr, max(w, h))
        c, _ = project_points(R, t, intr, paper_corners())
        az, el, dist = view_angles(R, t)
        inside = ((c > 0.01 * np.array([w, h])) & (c < 0.99 * np.array([w, h]))).all(1)
        move = 1.0 if self.prev is None else float(np.abs(c - self.prev).max() / max(w, h))
        self.prev = c
        self.still = self.still + 1 if move < 0.010 else 0
        size = max(np.ptp(c[:, 0]) / w, np.ptp(c[:, 1]) / h)
        cell = cell_of(az, el)
        shoot, advice = False, ""
        if inside.sum() < 3 or (inside.sum() < 4 and size > 0.98):
            advice = "Move back a little, the sheet's corners are cut off"
        elif size < 0.5:
            advice = "Move closer"
        elif el < BANDS[0][0]:
            advice = "Raise the phone a little"
        elif not zoom.sure:
            advice = "Looking at the sheet. Keep it in view"
        elif cell is not None and cell not in self.done:
            if self.still >= 1 and now - self.last_shot > 0.6:
                shoot, advice = True, "Got it"
                self.last_shot = now
            else:
                advice = "Hold still"
        else:
            advice = self.next_move(az, el)
        return dict(found=True, corners=(c / [w, h]).round(4).tolist(), advice=advice, capture=shoot,
                    az=round(az, 1), el=round(el, 1), cell=cell, **self.progress())

    def next_move(self, az, el):
        """Plain direction to the nearest viewpoint that is still missing."""
        best = None
        for i, (b, k, e, a) in enumerate(CELLS):
            if i in self.done:
                continue
            da = (a - az + 180) % 360 - 180
            cost = abs(da) + 1.6 * max(0, abs(e - el) - 9)
            if best is None or cost < best[0]:
                best = (cost, da, e - el)
        if best is None:
            return "All angles covered. Tap Finish"
        _, da, de = best
        if abs(de) > 11 and abs(da) < 30:
            return "Raise the phone and look down more" if de > 0 else "Lower the phone"
        return "Move to your right" if da > 0 else "Move to your left"

    def progress(self):
        return dict(done=sorted(self.done), total=len(CELLS), photos=len(self.poses))

    @staticmethod
    def _still_zoom(green, zoom):
        """Stills often show more than the video does, so their zoom is found separately."""
        s = 960 / max(green.shape)
        d = zoom.find(cv2.resize(green, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else green)
        return None if d is None else float(np.exp(zoom.start))

    # ---------------------------------------------------------- full photos
    def photo(self, green, name, cam=""):
        """Judge a full-size photo. Returns dict(ok, reason, blur, cell)."""
        h, w = green.shape
        zoom = self.focal(cam, "photo", green)
        first = None if zoom.sure else self._still_zoom(green, zoom)
        intr = guess_intr(w, h, zoom.rel if zoom.sure or first is None else F_GUESS * first)
        p = None
        if self.pose is not None:
            s = 960 / max(h, w)
            small = cv2.resize(green, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else green
            si = scaled_intr(intr, min(s, 1.0))
            c = track(small, *self.pose, si, 40.0)
            if c is not None:
                p = track(green, c[0], c[1], intr, max(8.0, 3.0 / min(s, 1.0) + 5))
        if p is None:
            d = detect_sheet(green, intr)
            if d is None or d["inliers"] < 0.4:
                return dict(ok=False, reason="The sheet was not clearly visible")
            R, t = d["R"], d["t"]
            if self.pose is not None:
                a = camera_center(*self.pose)
                if np.linalg.norm(camera_center(*flip_pose(R, t)) - a) < np.linalg.norm(camera_center(R, t) - a):
                    R, t = flip_pose(R, t)
            p = track(green, R, t, intr, 10.0) or (R, t, 9.0)
        R, t, blur = p[:3]
        if len(p) > 3 and zoom.sure:
            zoom.learn(p[3], R, t, intr, max(w, h))
        rel = blur * 2560 / max(h, w)
        if rel > 3.2:
            return dict(ok=False, reason="Blurred. Hold still a moment longer", blur=round(blur, 2))
        az, el, _ = view_angles(R, t)
        cell = cell_of(az, el)
        if cell is not None:
            self.done.setdefault(cell, name)
        self.poses[name] = (R.tolist(), t.tolist(), self.segment)
        return dict(ok=True, blur=round(blur, 2), cell=cell)
