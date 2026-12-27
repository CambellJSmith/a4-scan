"""Who may talk to the two servers, and what they accept."""
import asyncio

import cv2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from a4scan.server import App


def run(tmp_path, side, fn):
    async def go():
        app = App(tmp_path, open_browser=False)
        app.addrs, app.vpn, app.advice, app.port = [dict(kind="wifi", ip="192.0.2.5")], False, None, 8443
        async with TestClient(TestServer(app.phone_app() if side == "phone" else app.ui_app())) as c:
            if side == "ui":
                app_host = f"127.0.0.1:{app.ui_port}"
                await fn(app, c, {"Host": app_host, "Origin": f"http://{app_host}"})
            else:
                await fn(app, c, f"/p/{app.token}/")
    asyncio.run(go())


def jpeg(w=1280, h=720):
    im = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
    return cv2.imencode(".jpg", im)[1].tobytes()


def test_phone_needs_the_token(tmp_path):
    async def f(app, c, base):
        for path in ("/", "/p/", "/p/wrong/", "/p/wrong/status", "/api/state"):
            assert (await c.get(path)).status == 404
        r = await c.get(base)
        assert r.status == 200 and "script-src 'self'" in r.headers["Content-Security-Policy"]
    run(tmp_path, "phone", f)


def test_phone_can_only_send_pictures(tmp_path):
    async def f(app, c, base):
        r = await (await c.post(base + "photo", data=b"#!/bin/sh")).json()
        assert not r["ok"]
        assert (await c.post(base + "frame", data=b"nonsense")).status == 400
        r = await (await c.post(base + "photo", data=jpeg())).json()
        assert r["ok"] and r["scan"]["photos"] == 1
        r = await (await c.post(base + "finish")).json()
        assert not r["ok"] and "12" in r["reason"]
        assert [p.name for p in app.scan.photos()] == ["0001.jpg"]
    run(tmp_path, "phone", f)


def test_pc_page_refuses_other_sites(tmp_path):
    async def f(app, c, good):
        assert (await c.get("/api/state", headers={"Host": "evil.example"})).status == 403
        assert (await c.post("/api/new", headers={"Host": good["Host"]})).status == 403
        assert (await c.post("/api/new", headers={**good, "Origin": "https://evil.example"})).status == 403
        assert (await c.post("/api/new", headers=good)).status == 200
        assert (await c.get("/api/state", headers=good)).status == 200
    run(tmp_path, "ui", f)


def test_scan_names_cannot_leave_the_folder(tmp_path):
    async def f(app, c, good):
        for name in ("..", "%2e%2e", "..%2f..%2fetc", "nothing"):
            assert (await c.get(f"/api/scan/{name}", headers=good)).status in (404, 405)
        assert (await c.get("/api/qr.svg?u=https://evil.example/", headers=good)).status == 400
    run(tmp_path, "ui", f)


def test_renamed_scan_folders_open(tmp_path):
    """Everything the page lists must open, whatever people call the folder, and nothing outside it."""
    from aiohttp import web

    s = App.__new__(App)
    s.root, s.results = tmp_path / "scans", {}
    for name in ("2026-12-27 gear box (2)", "Gehäuse #3", ".hidden"):
        (s.root / name).mkdir(parents=True)
        (s.root / name / "report.json").write_text("{}")
    (tmp_path / "report.json").write_text("{}")
    assert s.scans() == ["Gehäuse #3", "2026-12-27 gear box (2)"]
    for name in s.scans():
        s.results = {name: "opened"}
        assert s.result(name) == "opened"
    for name in ("..", ".", "../scans", ".hidden", "nothing", ""):
        with pytest.raises(web.HTTPNotFound):
            s.result(name)
