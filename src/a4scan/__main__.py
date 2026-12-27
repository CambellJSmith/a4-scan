"""Command line: `a4scan` starts the app, `a4scan process FOLDER` reconstructs a folder of photos."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def cmd_process(a):
    from .pipeline import Result, process
    from .solve import ScanError
    d = Path(a.folder)
    src = d / "photos" if (d / "photos").is_dir() else d
    photos = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    hints = None
    if (d / "meta.json").exists():
        import numpy as np
        poses = json.loads((d / "meta.json").read_text()).get("poses", {})
        seg = [v[2] for v in poses.values()]
        main = max(set(seg), key=seg.count) if seg else 0      # orientation is only certain within one unbroken pass
        hints = [(np.array(poses[p.name][0]), np.array(poses[p.name][1]))
                 if p.name in poses and poses[p.name][2] == main else None for p in photos]

    def progress(f, m):
        print(json.dumps(dict(progress=round(f, 3), message=m)) if a.json else f"{f * 100:3.0f}% {m}", flush=True)

    try:
        process(photos, d, hints, progress)
    except ScanError as e:
        print(json.dumps(dict(error=str(e))) if a.json else f"\nCould not finish: {e}", flush=True)
        return 2
    except MemoryError:
        m = "This PC ran out of memory. Close other programs or use fewer photos."
        print(json.dumps(dict(error=m)) if a.json else m, flush=True)
        return 3
    if not a.json:
        s = Result(d).summary()
        for k, v in s["size"].items():
            print(f"{k:7s} {v['mm']:8.2f} mm  " + ("not reliable, see the checks" if s["verdict"] == "bad" else f"± {v['u95']:.2f}"))
        for c in s["checks"]:
            print(f"[{c['level']:4s}] {c['name']}: {c['text']}")
    return 0


def main():
    p = argparse.ArgumentParser(prog="a4scan", description="Measured 3D scans from a phone and a sheet of A4 paper.")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("serve", help="start the app (default)")
    for q in (p, s):
        q.add_argument("--dir", default=str(Path.home() / "A4 Scans"), help="where scans are saved")
        q.add_argument("--port", type=int, help="port for the phone (default: one the firewall already allows, else 8443)")
        q.add_argument("--ui-port", type=int, default=8765)
        q.add_argument("--no-browser", action="store_true")
    r = sub.add_parser("process", help="reconstruct a folder of photos")
    r.add_argument("folder")
    r.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.cmd == "process":
        sys.exit(cmd_process(a))
    from .server import App
    try:
        asyncio.run(App(a.dir, a.port, a.ui_port, not a.no_browser).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
