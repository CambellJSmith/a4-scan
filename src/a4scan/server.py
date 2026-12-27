"""Two small web servers in one process.

* PC interface: 127.0.0.1 only.
* Phone page: reachable from the network, but every address starts with a random token and
  it can do nothing except send pictures to the current scan.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import secrets
import shutil
import ssl
import sys
import threading
import time
import webbrowser
from importlib import resources
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

from . import net
from .live import BANDS, CELLS, Tracker

WEB = resources.files("a4scan") / "web"
MAX_PHOTO = 40 * 2 ** 20
CSP = ("default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


def decode_green(data, reduced=False):
    a = np.frombuffer(data, np.uint8)
    im = cv2.imdecode(a, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None or min(im.shape[:2]) < (200 if reduced else 700):
        return None
    return im[:, :, 1].copy()


def is_photo(data):
    return data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"


class Scan:
    """One folder: photos/, meta.json, and the results once processed."""

    def __init__(self, root: Path, name=None):
        self.id = name or time.strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = root / self.id
        (self.dir / "photos").mkdir(parents=True, exist_ok=True)
        self.tracker = Tracker()
        self.counter = 0            # photos received
        self.stored = 0             # photos kept
        self.seen = set()
        self.rejected = 0
        self.stage, self.progress, self.message, self.error = "capture", 0.0, "", None
        self.lock = threading.Lock()

    def photos(self):
        return sorted(p for p in (self.dir / "photos").iterdir() if p.suffix.lower() in (".jpg", ".png"))

    def add(self, data, live, cam=""):
        """Check and store one photo. Returns the verdict sent back to the phone."""
        if len(data) > MAX_PHOTO or not is_photo(data):
            return dict(ok=False, reason="Only JPEG or PNG photos can be used")
        g = decode_green(data)
        if g is None:
            return dict(ok=False, reason="The photo is unreadable or too small")
        digest = hashlib.sha256(data).digest()
        with self.lock:
            if digest in self.seen:
                return dict(ok=False, reason="This photo was already added")
            self.counter += 1
            name = f"{self.counter:04d}{'.jpg' if data[:3] == b'\xff\xd8\xff' else '.png'}"
            if live:
                v = self.tracker.photo(g, name, cam)
                if not v["ok"]:
                    self.rejected += 1
                    return v
            else:
                v = dict(ok=True)
            (self.dir / "photos" / name).write_bytes(data)
            self.stored += 1
            self.seen.add(digest)
            if live:
                self.save_meta()
        return v

    def save_meta(self):
        (self.dir / "meta.json").write_text(json.dumps(dict(poses=self.tracker.poses)))

    def info(self):
        t = self.tracker
        return dict(id=self.id, stage=self.stage, progress=self.progress, message=self.message, error=self.error,
                    photos=len(self.photos()), rejected=self.rejected, done=sorted(t.done), total=len(CELLS))


class App:
    def __init__(self, root: Path, port=None, ui_port=8765, open_browser=True):
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.token = secrets.token_urlsafe(16)
        self.want_port, self.ui_port, self.open_browser = port, ui_port, open_browser
        self.scan: Scan | None = None
        self.job = None
        self.built: Scan | None = None      # the scan last sent to processing
        self.results = {}
        self.tunnel = None
        self.phone_seen = 0.0
        self.phone_name = ""
        self.version = 0
        self.warm = False

    # ------------------------------------------------------------ helpers
    def current(self) -> Scan:
        if self.scan is None or self.scan.stage != "capture":
            self.scan = Scan(self.root)
        return self.scan

    def scans(self):
        """Names of the finished scans in the scan folder, newest first. People may rename the folders."""
        return [d.name for d in sorted(self.root.iterdir(), reverse=True)
                if not d.name.startswith(".") and (d / "report.json").exists()]

    def result(self, sid):
        from .pipeline import Result
        if sid not in self.scans():             # also keeps out any path to somewhere else
            raise web.HTTPNotFound()
        if sid not in self.results:
            try:
                self.results = {sid: Result(self.root / sid)}      # keep only one in memory
            except Exception as e:
                print(f"Scan {sid} cannot be read: {e}", file=sys.stderr)
                raise web.HTTPUnprocessableEntity(text="This scan is damaged") from None
        return self.results[sid]

    def links(self):
        out = [dict(kind=a["kind"], ip=a["ip"], url=f"https://{a['ip']}:{self.port}/p/{self.token}/") for a in self.addrs]
        t = self.tunnel
        return dict(local=out, vpn=self.vpn, firewall=self.advice, port=self.port,
                    remote=None if t is None else dict(url=f"{t.url}/p/{self.token}/" if t.url else None,
                                                       error=t.error, provider=t.provider, notice=t.notice),
                    phone=dict(connected=time.time() - self.phone_seen < 8, name=self.phone_name))

    # ------------------------------------------------------------ processing
    async def process(self, scan: Scan):
        scan.stage, scan.progress, scan.message, scan.error = "processing", 0.0, "Starting", None
        self.built = scan
        cmd = [sys.executable, "-m", "a4scan", "process", str(scan.dir), "--json"]
        last = ""
        try:
            self.job = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                            stderr=asyncio.subprocess.STDOUT, limit=2 ** 20)
            async for raw in self.job.stdout:
                line = raw.decode(errors="replace").strip()
                last = line or last
                if line.startswith("{"):
                    try:
                        m = json.loads(line)
                    except ValueError:
                        continue
                    if "progress" in m:
                        scan.progress, scan.message = m["progress"], m["message"]
                    if "error" in m:
                        scan.error = m["error"]
            code = await self.job.wait()
        except OSError as e:
            code, last = 1, str(e)
        self.job = None
        if scan.stage == "capture":             # cancelled
            return
        if code == 0:
            scan.stage, scan.progress = "done", 1.0
            self.results.pop(scan.id, None)
        else:
            scan.stage = "failed"
            scan.error = scan.error or f"Processing stopped unexpectedly: {last[:300]}"

    # ------------------------------------------------------------ phone side
    def phone_app(self):
        base = f"/p/{self.token}"

        @web.middleware
        async def guard(req, handler):
            if not secrets.compare_digest(req.path.encode()[:len(base) + 1], (base + "/").encode()):
                raise web.HTTPNotFound()
            if not req.path.endswith("/speed"):
                self.phone_seen = time.time()
            r = await handler(req)
            r.headers.update({"Cache-Control": "no-store", "Content-Security-Policy": CSP,
                              "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})
            return r

        async def page(req):
            ua = req.headers.get("User-Agent", "")
            self.phone_name = "iPhone" if "iPhone" in ua else "iPad" if "iPad" in ua else "Android phone" if "Android" in ua else "Browser"
            return web.Response(text=(WEB / "phone.html").read_text(), content_type="text/html")

        async def script(req):
            return web.Response(text=(WEB / "phone.js").read_text(), content_type="text/javascript")

        async def status(req):
            s = self.scan
            b = self.built
            return web.json_response(dict(scan=s.info() if s else None, built=b.info() if b else None,
                                          busy=self.job is not None, bands=BANDS))

        async def frame(req):
            data = await req.read()
            if self.job:
                return web.json_response(dict(busy=True))
            s = self.current()
            if not is_photo(data):
                raise web.HTTPBadRequest()
            g = await asyncio.to_thread(decode_green, data, True)
            if g is None:
                raise web.HTTPBadRequest()

            def work():
                with s.lock:
                    return dict(s.tracker.frame(g, req.query.get("cam", "")), photos=s.stored)
            return web.json_response(await asyncio.to_thread(work))

        async def photo(req):
            data = await req.read()
            if self.job:
                return web.json_response(dict(ok=False, busy=True, reason="The PC is still working on the last scan"))
            s = self.current()
            v = await asyncio.to_thread(s.add, data, req.query.get("live") == "1", req.query.get("cam", ""))
            return web.json_response(dict(v, scan=s.info()))

        async def speed(req):
            return web.Response(text=str(len(await req.read())))

        async def finish(req):
            s = self.scan
            if s and s.stage == "capture" and self.job is None:
                if len(s.photos()) < 12:
                    return web.json_response(dict(ok=False, reason="At least 12 photos are needed"))
                asyncio.create_task(self.process(s))
            return web.json_response(dict(ok=True, id=s.id if s else None))

        a = web.Application(middlewares=[guard], client_max_size=MAX_PHOTO + 4096)
        a.add_routes([web.get(base + "/", page), web.get(base + "/phone.js", script), web.get(base + "/status", status),
                      web.post(base + "/frame", frame), web.post(base + "/photo", photo), web.post(base + "/finish", finish), web.post(base + "/speed", speed)])
        return a

    # ------------------------------------------------------------ PC side
    def ui_app(self):
        hosts = {f"127.0.0.1:{self.ui_port}", f"localhost:{self.ui_port}"}

        @web.middleware
        async def guard(req, handler):
            # other web pages open in the same browser must not be able to drive this
            if req.host not in hosts:
                raise web.HTTPForbidden(text="wrong host")
            if req.method != "GET" and req.headers.get("Origin") not in {f"http://{h}" for h in hosts}:
                raise web.HTTPForbidden(text="wrong origin")
            r = await handler(req)
            r.headers.setdefault("Cache-Control", "no-store")
            r.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff"})
            return r

        def static(name, kind):
            async def h(req):
                return web.Response(body=(WEB / name).read_bytes(), content_type=kind)
            return h

        async def state(req):
            return web.json_response(dict(links=self.links(), scan=self.scan.info() if self.scan else None,
                                          built=self.built.info() if self.built else None,
                                          scans=self.scans()[:60], folder=str(self.root), bands=BANDS, warm=self.warm))

        async def qr(req):
            import segno
            u = req.query.get("u", "")
            allowed = [l["url"] for l in self.links()["local"]]
            rem = self.links()["remote"]
            if rem and rem["url"]:
                allowed.append(rem["url"])
            if u not in allowed:
                raise web.HTTPBadRequest()
            b = io.BytesIO()
            segno.make(u, error="m").save(b, kind="svg", scale=6, border=3, dark="#111", light="#fff")
            return web.Response(body=b.getvalue(), content_type="image/svg+xml")

        async def remote(req):
            on = (await req.json()).get("on")
            if on and self.tunnel is None:
                self.tunnel = net.Tunnel(self.relay_port, self.token)
            elif not on and self.tunnel:
                t, self.tunnel = self.tunnel, None
                await asyncio.to_thread(t.stop)
            return web.json_response(self.links())

        async def new(req):
            if self.job:
                raise web.HTTPConflict(text="A scan is still being processed")
            if self.scan and not self.scan.photos():
                shutil.rmtree(self.scan.dir, ignore_errors=True)
            self.scan = Scan(self.root)
            return web.json_response(self.scan.info())

        async def upload(req):
            if self.job:
                return web.json_response(dict(ok=False, reason="a scan is still being built"))
            s = self.current()
            v = await asyncio.to_thread(s.add, await req.read(), False)
            return web.json_response(dict(v, scan=s.info()))

        async def start(req):
            s = self.scan
            if not s or self.job:
                raise web.HTTPConflict(text="Nothing to process")
            asyncio.create_task(self.process(s))
            return web.json_response(dict(ok=True))

        async def cancel(req):
            if self.job and self.built:
                self.built.stage, self.built.message = "capture", ""
                self.job.terminate()
            return web.json_response(dict(ok=True))

        async def summary(req):
            r = await asyncio.to_thread(self.result, req.match_info["id"])
            return web.json_response(await asyncio.to_thread(r.summary))

        async def geometry(req):
            r = await asyncio.to_thread(self.result, req.match_info["id"])
            flag = np.where(r.measured, 1, np.where(r.contact, 2, 0)).astype(np.uint8)
            head = np.array([len(r.V), len(r.F)], np.uint32)
            body = (head.tobytes() + r.V.astype("<f4").tobytes() + r.F.astype("<u4").tobytes()
                    + r.C.astype(np.uint8).tobytes() + flag.tobytes())
            return web.Response(body=body, content_type="application/octet-stream")

        async def measure(req):
            r = await asyncio.to_thread(self.result, req.match_info["id"])
            q = await req.json()
            pts = [np.array(p, float) for p in q["points"]]
            if any(p.shape != (3,) or not np.isfinite(p).all() for p in pts):
                raise web.HTTPBadRequest()
            c = r.cloud
            f = {"distance": lambda: c.between(*pts[:2]), "diameter": lambda: c.round_at(pts[0]),
                 "height": lambda: c.height_at(pts[0])}[q["kind"]]
            m = await asyncio.to_thread(f)
            return web.json_response(m or dict(error={
                "diameter": "No round shape found there. Click on the curved side of a cylinder or ball.",
                "height": "No flat, level face found there."}.get(q["kind"], "Nothing measured there.")))

        async def refs(req):
            r = await asyncio.to_thread(self.result, req.match_info["id"])
            q = await req.json()
            out = {}
            if q.get("sheet"):
                s = {k: float(q["sheet"][k]) for k in ("w", "h", "sd")}
                if s["w"] < s["h"]:
                    s["w"], s["h"] = s["h"], s["w"]
                if not (280 < s["w"] < 315 and 195 < s["h"] < 225 and 0 < s["sd"] < 5):
                    return web.json_response(dict(error="That is not close to an A4 sheet (297 × 210 mm)."))
                out["sheet"] = s
            known = []
            for k in q.get("known") or []:
                what = str(k.get("what", ""))[:60]
                k = {n: float(k[n]) for n in ("solved", "true", "sd", "u_fit")}
                if not (k["solved"] > 1 and 0.9 < k["true"] / k["solved"] < 1.1 and 0 < k["sd"] < 5):
                    return web.json_response(dict(error="That differs from the scan by more than 10 %. Check that you measured the same place, in millimetres."))
                k["what"] = what
                known.append(k)
            if known:
                out["known"] = known
            await asyncio.to_thread(r.set_refs, out)
            return web.json_response(await asyncio.to_thread(r.summary))

        async def export(req):
            kind = req.match_info["kind"]
            if kind not in ("stl", "obj", "ply", "3mf"):
                raise web.HTTPNotFound()
            r = await asyncio.to_thread(self.result, req.match_info["id"])
            b = await asyncio.to_thread(r.export, kind)
            return web.Response(body=b, content_type="application/octet-stream", headers={
                "Content-Disposition": f'attachment; filename="scan_{re.sub(r"[^A-Za-z0-9 ._()-]", "_", req.match_info["id"])}.{kind}"'})

        async def sheet(req):
            from .sheet import sheet_pdf
            return web.Response(body=sheet_pdf(), content_type="application/pdf",
                                headers={"Content-Disposition": 'attachment; filename="a4scan_marker_sheet.pdf"'})

        a = web.Application(middlewares=[guard], client_max_size=MAX_PHOTO + 4096)
        a.add_routes([
            web.get("/", static("index.html", "text/html")), web.get("/app.js", static("app.js", "text/javascript")),
            web.get("/three.js", static("three.module.min.js", "text/javascript")),
            web.get("/api/state", state), web.get("/api/qr.svg", qr), web.post("/api/remote", remote),
            web.post("/api/new", new), web.post("/api/upload", upload), web.post("/api/start", start),
            web.post("/api/cancel", cancel), web.get("/api/scan/{id}", summary), web.get("/api/scan/{id}/geometry", geometry),
            web.post("/api/scan/{id}/measure", measure), web.post("/api/scan/{id}/refs", refs),
            web.get("/api/scan/{id}/export.{kind}", export), web.get("/sheet.pdf", sheet)])
        return a

    # ------------------------------------------------------------ run
    def _warmup(self):
        """Compile the live tracker before the phone needs it."""
        try:
            from .live import guess_intr, track
            g = np.full((540, 960), 40, np.uint8)
            g[120:420, 270:694] = 215
            Tracker().frame(g)
            track(g, np.diag([1.0, -1, -1]), np.array([0, 0, 510.0]), guess_intr(960, 540), 20.0)
        finally:
            self.warm = True

    async def run(self):
        self.addrs, self.vpn = net.addresses()
        if self.want_port:
            self.port, self.advice = self.want_port, None
        else:
            self.port, self.advice = await asyncio.to_thread(net.choose_port)
        while not net._free(self.ui_port):
            self.ui_port += 1
        cf, kf = await asyncio.to_thread(net.certificate, [a["ip"] for a in self.addrs])
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(cf, kf)
        runners = []
        phone = web.AppRunner(self.phone_app(), access_log=None)
        ui = web.AppRunner(self.ui_app(), access_log=None)
        for r in (phone, ui):
            await r.setup()
            runners.append(r)
        try:
            await web.TCPSite(phone, "0.0.0.0", self.port, ssl_context=ctx).start()
        except OSError:
            for r in runners:
                await r.cleanup()
            raise SystemExit(f"Port {self.port} is already used by another program. Choose another with --port, "
                             "or leave --port out to have one picked for you.") from None
        relay = web.TCPSite(phone, "127.0.0.1", 0)          # plain http for the tunnel program on this PC only
        await relay.start()
        self.relay_port = relay._server.sockets[0].getsockname()[1]
        await web.TCPSite(ui, "127.0.0.1", self.ui_port).start()
        url = f"http://127.0.0.1:{self.ui_port}/"
        print(f"A4 Scan is running. Open {url}\nScans are saved in {self.root}\nPress Ctrl+C to stop.", flush=True)
        threading.Thread(target=self._warmup, daemon=True).start()
        if self.open_browser:
            webbrowser.open(url)
        try:
            while True:
                await asyncio.sleep(3600)
        finally:
            if self.job:
                self.job.terminate()
            if self.tunnel:
                self.tunnel.stop()
            for r in runners:
                await r.cleanup()
