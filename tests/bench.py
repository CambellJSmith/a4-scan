"""Accuracy benchmark: run the whole pipeline on ray-traced photos of objects whose size is
known exactly and compare every reported dimension, and its stated +/-, with the truth.

    python tests/make_bench.py        # once, renders the photos
    python tests/bench.py [names] [--keep: only re-measure] [--cache: reuse solve and stereo]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from a4scan.pipeline import Result, process
from a4scan.solve import ScanError
from a4scan.synth import surface_distance

ROOT = Path(__file__).resolve().parents[1] / "bench_out"
# which overall size to compare with which true dimension
OVERALL = {"can": {"height": "height"}, "ball": {"height": "diameter"}}


def align(P, truth, photos, centers):
    """Undo the half-turn a blank sheet allows, using camera positions only (no fitting)."""
    T = truth["cams"]
    names = sorted(int(p.stem.split("_")[1]) for p in photos)
    C = np.array([-np.array(T[k]["R"]).T @ np.array(T[k]["t"]) for k in names])
    f = np.diag([-1, -1, 1.0])
    d = lambda A: np.mean([np.linalg.norm(C - a, axis=1).min() for a in A])
    return P @ f if d(centers @ f) < d(centers) else P


def use_cache(folder):
    """Development aid: reuse the camera solve and stereo of a previous run."""
    import pickle

    from a4scan import dense, pipeline

    def wrap(fn, tag):
        def g(*a, **k):
            f = folder / f"{tag}.pkl"
            if f.exists():
                return pickle.loads(f.read_bytes())
            r = fn(*a, **k)
            f.write_bytes(pickle.dumps(r))
            return r
        return g
    folder.mkdir(parents=True, exist_ok=True)
    real = getattr(use_cache, "real", None) or (pipeline.solve_cameras, dense.depth_maps)
    use_cache.real = real
    pipeline.solve_cameras, dense.depth_maps = wrap(real[0], "solve"), wrap(real[1], "maps")


def flat_shapes(res, truth, photos, centers):
    """Holes and pads of a circuit board: every true one against what the measuring tools report for it."""
    b = truth["board"]
    c, s = np.cos(b["yaw"]), np.sin(b["yaw"])
    T = np.array([[*q[:6], h] for h, k in enumerate(("pads", "holes")) for q in b[k]], float)
    P = np.column_stack([b["at"][0] + c * T[:, 0] - s * T[:, 1], b["at"][1] + s * T[:, 0] + c * T[:, 1], np.full(len(T), b["size"][2])])
    P = align(P, truth, photos, centers)
    E = res.cloud.exact
    row = dict(shapes=len(T), found=0, extra=0, rows=[])
    if E is None:
        print("   no pads or holes at all")
        return row
    at, used = np.array([E.centre(k) for k in range(len(E.S))]), set()
    for t, p in zip(T, P):
        d = np.linalg.norm((at - p)[:, :2], axis=1) + 9.0 * (E.hole != (t[6] > 0))
        k = int(d.argmin())
        if d[k] > max(0.25, 0.5 * min(t[2:4])) or k in used:
            row["rows"].append(dict(hole=bool(t[6]), size=2 * min(t[2:4]), missed=True))
            continue
        used.add(k)
        f = res.scale
        for true, got, u in zip(sorted(2 * t[2:4]), sorted(2 * E.S[k, 2:4] * f), 2 * E.u[k][np.argsort(E.S[k, 2:4])]):
            v = res.cloud.value(got / f, [u])
            row["rows"].append(dict(hole=bool(t[6]), size=float(true), err=float(got - true), u95=v["u95"], place=float(d[k] % 9), inside=bool(abs(got - true) <= v["u95"])))
    row["found"], row["extra"] = len(used), len(E.S) - len(used)
    print(f"   found {row['found']} of {len(T)} pads and holes, {row['extra']} that do not exist")
    got = [q for q in row["rows"] if "err" in q]
    for hole in (False, True):
        for lo, hi in ((0, 0.45), (0.45, 0.75), (0.75, 1.5), (1.5, 99)):
            q = [g for g in got if g["hole"] == hole and lo <= g["size"] < hi]
            if q:
                e = np.array([g["err"] for g in q])
                print(f"   {'holes' if hole else 'pads '} {lo:4.2f}-{hi:5.2f} mm: {len(q):3d} sizes, error mean {e.mean():+.3f} worst {np.abs(e).max():.3f}, "
                      f"stated ±{np.median([g['u95'] for g in q]):.3f}, inside {sum(g['inside'] for g in q)}/{len(q)}; place worst {max(g['place'] for g in q):.3f}")
    return row


def run(name, keep=False):
    src, out = ROOT / "data" / name, ROOT / "result" / name
    truth = json.loads((src / "truth.json").read_text())
    photos = sorted(src.glob("img_*.jpg"))
    t = time.time()
    if "--cache" in sys.argv:
        use_cache(ROOT / "cache" / name)
    if not (keep and (out / "report.json").exists()):
        try:
            process(photos, out, progress=lambda f, m: print(f"   {time.time() - t:5.0f}s {f * 100:3.0f}% {m}", flush=True))
        except ScanError as e:
            print(f"{name}: refused: {e}\n")
            return dict(name=name, refused=str(e))
    res = Result(out)
    centers = np.load(out / "scan.npz")["centers"]
    row = dict(name=name, seconds=res.report["seconds"], used=res.report["photos_used"], dims=[])
    rng = np.random.default_rng(sum(map(ord, name)))
    w, h = truth["sheet"]
    for label, refs in (("unmeasured A4", {}),
                        ("sheet measured to 0.1 mm", {"sheet": {"w": w + rng.normal(0, .1), "h": h + rng.normal(0, .1), "sd": .1}})):
        res.set_refs(refs)
        s = res.summary()
        got = {}
        dims = dict(truth["dims"])
        if dims.get("length", 1) < dims.get("width", 0):         # the longer side is the length
            dims["length"], dims["width"] = dims["width"], dims["length"]
        for k, true in dims.items():
            if k == "diameter":
                p = res.Q[np.argmin(np.abs(res.Q[:, 2] - res.Q[:, 2].max() * 0.5)), :3]
                m = res.cloud.round_at(p)
                if m:
                    got["diameter"] = (m, true)
            elif k == "thickness":
                if not truth["prims"]:
                    got[k] = (s["size"]["height"], true)
            else:
                got[k] = (s["size"][k], true)
        if name in OVERALL:
            for a, b in OVERALL[name].items():
                got[f"overall {a}"] = (s["size"][a], truth["dims"][b])
            if name in ("can", "ball"):
                got["overall length"] = (s["size"]["length"], truth["dims"]["diameter"])
                got["overall width"] = (s["size"]["width"], truth["dims"]["diameter"])
        print(f"{name} [{label}] scale {res.scale:.5f} ±{200 * res.scale_sd:.3f}%  verdict {s['verdict']}")
        for k, (m, true) in got.items():
            e = m["mm"] - true
            ok = abs(e) <= m["u95"]
            print(f"   {k:16s} true {true:7.2f}  got {m['mm']:8.3f}  error {e:+.3f}  stated ±{m['u95']:.3f} (fit ±{m['u_fit']:.3f}) {'' if ok else '  <-- outside'}")
            row["dims"].append(dict(mode=label, dim=k, true=true, got=m["mm"], err=e, u95=m["u95"], inside=bool(ok)))
        for c in s["checks"]:
            if c["level"] != "ok" and not refs:
                print(f"   check {c['level']}: {c['name']}: {c['text']}")
        for x in s["warnings"]:
            print("   warning:", x)
    if "board" in truth:
        r = res.report
        row.update(board=flat_shapes(res, truth, photos, centers), watertight=r["watertight"], verdict=s["verdict"])
        print(f"   volume {r['volume_mm3']:.0f} mm3" if "volume_mm3" in r else "   ", f"watertight {r['watertight']}, {r['photos_used']}/{r['photos_given']} photos, {r['seconds']:.0f}s\n", flush=True)
        return row
    prims = np.array(truth["prims"], float)
    e = surface_distance(prims, align(res.Q[:, :3], truth, photos, centers) * res.scale)
    V = res.V[res.measured]
    ev = surface_distance(prims, align(V, truth, photos, centers) * res.scale)
    r = res.report
    row.update(point_err=[float(x) for x in np.percentile(e, [50, 90, 99])], mesh_err=[float(x) for x in np.percentile(ev, [50, 90, 99])],
               measured_share=r["measured_share"], watertight=r["watertight"], verdict=s["verdict"])
    print(f"   points {len(e)}: error median {row['point_err'][0]:.3f} p90 {row['point_err'][1]:.3f} p99 {row['point_err'][2]:.3f} mm")
    print(f"   mesh   {len(ev)}: error median {row['mesh_err'][0]:.3f} p90 {row['mesh_err'][1]:.3f} p99 {row['mesh_err'][2]:.3f} mm; "
          f"measured {r['measured_share'] * 100:.0f}%, watertight {r['watertight']}, {r['photos_used']}/{r['photos_given']} photos, {r['seconds']:.0f}s\n", flush=True)
    return row


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    names = args or sorted(p.parent.name for p in (ROOT / "data").glob("*/truth.json"))
    rows = []
    for n in names:
        try:
            rows.append(run(n, "--keep" in sys.argv))
        except Exception as e:
            import traceback
            traceback.print_exc()
            rows.append(dict(name=n, crashed=repr(e)))
    (ROOT / "summary.json").write_text(json.dumps(rows, indent=1))
    d = [x for r in rows for x in r.get("dims", [])]
    if d:
        for mode in sorted({x["mode"] for x in d}):
            k = [x for x in d if x["mode"] == mode]
            e = np.abs([x["err"] for x in k])
            print(f"{mode}: {len(k)} dimensions, error median {np.median(e):.3f} max {e.max():.3f} mm, "
                  f"{sum(x['inside'] for x in k)}/{len(k)} inside the stated ±")
