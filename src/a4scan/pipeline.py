"""Photos in, measured model out."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import board, dense, mesh
from .geometry import camera_center
from .measure import Cloud
from .solve import ScanError, level, load, polish, solve_cameras

WORK_WIDTH = 1600           # stereo resolution; refinement always uses the original photos
NOMINAL_SD = 1.0            # mm; ISO 216 allows 2 mm either way, which is taken as the 95 % limit
SHEET_PRIOR = 0.5           # mm; how closely the camera solve expects A4 proportions


def polished(sol, ties):
    """Cameras solved again from surface patches, or the old ones if that does not clearly hold up."""
    if len(ties[1]) < 40 * len(sol.photos):
        return sol
    new = polish(sol, *ties)
    a, b = sol.stats, new.stats
    return new if b["edge_rms"] < 1.1 * a["edge_rms"] + 0.02 and b["tie_rms"] < 0.6 else sol


def process(paths, out: Path, hints=None, progress=lambda f, m: None, work_width=WORK_WIDTH):
    """Reconstruct a scan into `out`. Raises ScanError with advice when it cannot."""
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if len(paths) < 12:
        raise ScanError(f"Only {len(paths)} photos. At least 12 are needed, and 30 to 60 give the best accuracy.")
    progress(0.02, "Reading photos")
    photos, groups = load(paths, hints)
    steps = {"n": 0}

    def log(m):
        steps["n"] += 1
        progress(min(0.02 + 0.06 * steps["n"], 0.32), m)

    sol = solve_cameras(photos, groups, sheet_sigma=(SHEET_PRIOR, SHEET_PRIOR), log=log)
    st = sol.stats
    if st["edge_rms"] > 1.2 or st["point_rms"] > 2.0:
        raise ScanError("The photos do not fit together well enough to measure from. This usually means the object or "
                        "sheet moved during the scan, or many photos are blurred.")
    centers = np.array([camera_center(*sol.pose(i)) for i in range(len(sol.photos))])
    width = max(p.green.shape[1] for p in sol.photos)
    focal = np.median([sol.intr(i)[0] for i in range(len(sol.photos))])
    scale = min(1.0, work_width / width)
    progress(0.34, "Separating the object from the sheet")
    flat = board.measure(sol, lambda f: progress(0.34 + 0.5 * f, "Measuring the surface" if f > 0.05 else "Separating the object from the sheet"))
    if flat is not None:
        sol = flat.layout.sol               # its cameras are better by now
        st, centers = sol.stats, np.array([camera_center(*sol.pose(i)) for i in range(len(sol.photos))])
        if flat.parts:                      # most of the time is behind us
            step = progress
            progress = lambda f, m: step(0.84 + 0.16 * max(f - 0.38, 0.0) / 0.62, m)
    if flat is not None and not flat.parts:
        progress(0.90, "Building the model")
        V, F, C, measured, contact, Q, used = board.build(flat)
        return save(out, t0, sol, Q, V, F, C, measured, contact, flat.gsd, flat.pic.xs[1] - flat.pic.xs[0], progress, board.table(flat, used))
    X = sol.problem.X
    views = dense.make_views(sol, scale)
    reg = dense.masks(views, st["sheet"], X)
    # small objects cover few pixels, so give them the full resolution
    span = np.linalg.norm(reg.hi - reg.lo)
    dist = np.median(np.linalg.norm(centers - (reg.lo + reg.hi) / 2, axis=1))
    want = float(np.clip(480 / (span / dist * focal), scale, 1.0))
    if want > 1.25 * scale:
        scale = want
        views = dense.make_views(sol, scale)
        reg = dense.masks(views, st["sheet"], X)
    gsd = float(dist / focal)
    progress(0.40, "Measuring the surface")
    maps = dense.depth_maps(views, reg, progress=lambda f: progress(0.40 + 0.35 * f, "Measuring the surface"))
    progress(0.76, "Cross-checking photos against each other")
    P, D = dense.fuse(views, maps, reg)
    P = P[P[:, 2] > 0.2]
    if len(P) < 300:
        raise ScanError("Almost no surface could be measured. Plain, shiny or see-through objects give the cameras "
                        "nothing to match: dust the object with scan spray or dry shampoo, or add bits of patterned tape.")
    dense.forget_ground_under(views, reg, P)
    P = P[dense.carve(P, views)]
    cell = float(np.clip(max(2.0 * gsd, span / 420), 0.15, 1.2))
    P = dense.thin(P, cell)
    progress(0.80, "Refining on the full-size photos")
    Q = dense.refine(P, sol, views, D, gsd)
    if len(Q) > 100:
        Q = mesh.clean(Q[dense.carve(Q, views)], cell)
    if len(Q) < 200:
        raise ScanError("Too little of the surface could be measured reliably. Add texture to the object (scan spray, "
                        "dry shampoo, patterned tape), use brighter even light, and move more slowly.")
    # The surface found so far allows two better answers: cameras solved from finely aligned
    # patches of it, and patches that follow its bends.
    progress(0.84, "Fine-tuning the camera positions")
    sol = polished(sol, dense.ties(Q, sol, views, D, gsd))
    move = level(sol)
    if move:
        A, s = move
        Q[:, :3], Q[:, 3:6] = Q[:, :3] @ A.T + s, Q[:, 3:6] @ A.T
        for v in views:
            v.R = v.R @ A.T
            v.t = v.t - v.R @ s
    st, centers = sol.stats, np.array([camera_center(*sol.pose(i)) for i in range(len(sol.photos))])
    progress(0.86, "Refining once more")
    Q2 = dense.refine(Q, sol, views, D, gsd, curved=True)
    if len(Q2) > 0.8 * len(Q):
        Q = mesh.clean(Q2[dense.carve(Q2, views)], cell)
    progress(0.90, "Building the model")
    if flat is not None:
        Q, base = board.trim(flat, Q, sol)
    else:
        base = mesh.footprint(Q, reg, cell)
    V, F, measured, contact = mesh.surface(Q, base, cell)
    V = mesh.clamp(V, Q, base, Cloud(Q, gsd).overall())
    C = mesh.colors(V, mesh.vertex_normals(V, F), sol, views, D)
    exact = None
    if flat is not None:
        V, F, C, measured, contact, Q, exact = board.join(board.again(flat, V, F), V, F, C, measured, contact, Q)
    return save(out, t0, sol, Q, V, F, C, measured, contact, gsd, cell, progress, exact)


def save(out, t0, sol, Q, V, F, C, measured, contact, gsd, cell, progress, exact=None):
    st, centers = sol.stats, np.array([camera_center(*sol.pose(i)) for i in range(len(sol.photos))])
    A = mesh.face_area(V, F)
    fm = measured[F].all(1)
    fc = contact[F].any(1) & ~fm
    exposed = A[~fc].sum()
    report = dict(
        version=1, seconds=round(time.time() - t0, 1), photos_given=st["given"], photos_used=st["used"],
        dropped=st["dropped"], points=int(len(Q)), gsd_mm=float(gsd), cell_mm=float(cell),
        edge_rms_px=st["edge_rms"], point_rms_px=st["point_rms"], sheet_solved=list(st["sheet"]),
        sheet_sd=list(st["sheet_sd"]), scale_rel_sd=st["scale_rel_sd"], curl_mm=st["curl_max"], level=st["level"], level_sd=st["level_sd"], markers=st["markers"],
        measured_share=float(A[fm].sum() / max(exposed, 1e-9)), watertight=mesh.is_watertight(F),
        volume_mm3=mesh.volume(V, F), focal_px=st["focal"],
        elevation=[float(x) for x in np.degrees(np.arcsin(centers[:, 2] / np.linalg.norm(centers, axis=1)))],
        azimuth=[float(x) for x in np.degrees(np.arctan2(centers[:, 1], centers[:, 0]))])
    np.savez_compressed(out / "scan.npz", Q=Q.astype(np.float32), V=V.astype(np.float32), F=F.astype(np.int32), C=C,
                        measured=measured, contact=contact, centers=centers)
    (out / "exact.npz").unlink(missing_ok=True)
    if exact is not None:
        np.savez_compressed(out / "exact.npz", **exact)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    progress(1.0, "Done")
    return report


# ---------------------------------------------------------------- scale references
def scale_from_refs(report, refs):
    """Combine everything known about true size.

    refs: {"sheet": {"w","h","sd"}} the sheet measured with a ruler or caliper, and/or
          {"known": [{"solved","true","sd","u_fit"}]} caliper readings on the object.
    Returns scale, relative 1-sigma, source text, and warnings."""
    q0, q1 = report["sheet_solved"]
    warn = []
    known = refs.get("known") or []
    sheet = refs.get("sheet")
    est = []
    if known:
        for k in known:
            s = k["true"] / k["solved"]
            sd = np.hypot(k["sd"], k["u_fit"]) / k["true"]
            est.append((s, max(sd, 1e-5), "your caliper reading"))
    if sheet:
        w, h, sd = sheet["w"], sheet["h"], max(sheet["sd"], 0.02)
        s = (w * q0 + h * q1) / (q0 * q0 + q1 * q1)
        est.append((s, sd / np.hypot(q0, q1), "your measured sheet"))
        miss = max(abs(w - s * q0), abs(h - s * q1))
        if miss > 3 * sd + 0.25:
            warn.append(f"The sheet size you entered does not match the shape seen in the photos (off by {miss:.1f} mm). "
                        "Please measure it again.")
    if not est:
        ratio = (q0 / q1) / (297 / 210) - 1
        if abs(ratio) > 0.006:
            warn.append(f"This sheet is not exactly A4: its proportions are off by {abs(ratio) * 100:.1f} %. "
                        "Measure the sheet and enter its size.")
        return 1.0, float(max(report["scale_rel_sd"], NOMINAL_SD / np.hypot(297, 210))), "standard A4 size (not measured)", warn
    w = np.array([1 / e[1] ** 2 for e in est])
    v = np.array([e[0] for e in est])
    s = float((w * v).sum() / w.sum())
    sd = float(np.sqrt(1 / w.sum()))
    if len(est) > 1:
        chi = np.sqrt(((v - s) ** 2 * w).sum() / (len(est) - 1))
        if chi > 2:
            warn.append("Your size references disagree with each other by more than their stated accuracy.")
            sd *= chi
    # A4 may be off by 2 mm at most, so a reading that needs more than that is suspect
    if known and not sheet and abs(s - 1) > 0.007 + 2 * sd:
        warn.append(f"Your reading does not fit the sheet: it would make the paper {q0 * s:.0f} × {q1 * s:.0f} mm instead of 297 × 210 mm. "
                    "Check the reading and that you measured the same place, or measure the sheet as well.")
        sd = max(sd, abs(s - 1) / 2)
    # what the photos themselves add: how sharply the sheet outline was located
    sd = float(np.hypot(sd, 0.05 * report["gsd_mm"] / np.hypot(q0, q1) * 2))
    return s, sd, " and ".join(sorted({e[2] for e in est})), warn


def checks(report, scale_sd, source, below=0.0):
    """Plain-language quality checks. level: ok | warn | bad"""
    r, out = report, []

    def add(name, level, text):
        out.append(dict(name=name, level=level, text=text))

    e = r["edge_rms_px"]
    add("Sheet fit", "ok" if e < 0.5 else "warn" if e < 0.9 else "bad",
        f"The sheet outline matches the photos to {e:.2f} px, about {e * r['gsd_mm']:.2f} mm.")
    p = r["point_rms_px"]
    add("Photo agreement", "ok" if p < 1.2 else "warn" if p < 1.7 else "bad",
        f"Tracked details line up to {p:.2f} px across {r['photos_used']} photos.")
    n = r["photos_used"]
    add("Photo count", "ok" if n >= 25 else "warn" if n >= 16 else "bad", f"{n} of {r['photos_given']} photos were usable.")
    az = np.sort(np.asarray(r["azimuth"]) % 360)
    gap = max(np.diff(az).max(initial=0), az[0] + 360 - az[-1]) if len(az) else 360
    add("All-round view", "ok" if gap < 40 else "warn" if gap < 75 else "bad", f"Largest gap between viewpoints is {gap:.0f}°.")
    m = r["measured_share"]
    add("Surface measured", "ok" if m > 0.93 else "warn" if m > 0.75 else "bad",
        f"{m * 100:.0f} % of the visible surface was measured directly. The rest is filled in and must not be used for dimensions.")
    if below > 1.0:
        add("Underside", "warn", f"The underside curves away and no photo could see it. The saved model ends {below:.1f} mm above the sheet there, "
                                 "so it is that much shorter than the height shown. The height itself is right.")
    if r["curl_mm"] > 0.8:
        add("Flat sheet", "warn", f"The sheet curls up by about {r['curl_mm']:.1f} mm. " + (
            "Heights are taken from the table around it instead." if r.get("level") == "table" else
            "Heights are less certain because of it.") + " Tape it flat for best results.")
    u = 2 * scale_sd * 100
    add("Scale", "ok" if u < 0.12 else "warn", f"Size comes from {source}: ±{u:.2f} mm per 100 mm."
        + ("" if u < 0.12 else " Measure the sheet or one part of the object to tighten this."))
    return out


class Result:
    """A finished scan, loaded for viewing, measuring and export."""

    def __init__(self, folder: Path):
        self.dir = Path(folder)
        self.report = json.loads((self.dir / "report.json").read_text())
        z = np.load(self.dir / "scan.npz")
        self.Q, self.V, self.F, self.C = z["Q"].astype(float), z["V"].astype(float), z["F"].astype(np.int64), z["C"]
        self.measured, self.contact = z["measured"], z["contact"]
        f = self.dir / "exact.npz"
        self.exact = dict(np.load(f)) if f.exists() else None
        self.refs = {}
        f = self.dir / "refs.json"
        if f.exists():
            self.refs = json.loads(f.read_text())
        self.update()

    def update(self):
        self.scale, self.scale_sd, self.source, self.warnings = scale_from_refs(self.report, self.refs)
        self.cloud = Cloud(self.Q, self.report["gsd_mm"], self.scale, self.scale_sd, self.report.get("level_sd", 0.0), self.exact)
        self.size = self.cloud.overall()

    def set_refs(self, refs):
        self.refs = refs
        (self.dir / "refs.json").write_text(json.dumps(refs))
        self.update()

    def summary(self):
        ch = checks(self.report, self.scale_sd, self.source, float(self.V[:, 2].min()) * self.scale)
        lv = [c["level"] for c in ch]
        verdict = "bad" if "bad" in lv else "warn" if "warn" in lv or self.warnings else "ok"
        return dict(size={k: self.size[k] for k in ("length", "width", "height")}, box=self.size["box"],
                    frame=self.size["frame"], scale=self.scale, scale_sd=self.scale_sd, source=self.source,
                    warnings=self.warnings, checks=ch, verdict=verdict, report=self.report, refs=self.refs,
                    volume_cm3=self.report["volume_mm3"] * self.scale ** 3 / 1000, triangles=int(len(self.F)))

    def export(self, kind):
        # length along x, width along y, standing on z = 0, centred
        a, b = np.array(self.size["frame"])
        if np.cross(a, b)[2] < 0:
            b = -b
        V = self.V @ np.column_stack([a, b, [0, 0, 1.0]]) * self.scale
        V = V - np.r_[(V.max(0) + V.min(0))[:2] / 2, 0]
        if kind == "stl":
            return mesh.to_stl(V, self.F)
        if kind == "obj":
            return mesh.to_obj(V, self.F, self.C)
        if kind == "3mf":
            return mesh.to_3mf(V, self.F)
        return mesh.to_ply(V, self.F, self.C)
