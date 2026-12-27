"""Optional printed A4 sheet.

A blank A4 sheet is enough. When both the table and the object are plain there is
little for the solver to hold on to, and this pattern fixes that. The pattern is
only used as identifiable texture: its printed size is never trusted (printers
rescale pages), so scale still comes from the sheet's cut edges or your own
measurement of it.
"""
from __future__ import annotations

import cv2
import numpy as np

W, H = 297.0, 210.0
SIZE, PITCH, RINGS = 14.0, 18.0, 2
DICT = cv2.aruco.DICT_4X4_250


def markers():
    """List of (id, x, y): top-left corner in mm from the top-left of the page."""
    nx, ny = int((W - 20) // PITCH), int((H - 20) // PITCH)
    x0 = (W - (nx - 1) * PITCH - SIZE) / 2
    y0 = (H - (ny - 1) * PITCH - SIZE) / 2
    out, i = [], 0
    for r in range(ny):
        for c in range(nx):
            if min(r, c, ny - 1 - r, nx - 1 - c) < RINGS:
                out.append((i, x0 + c * PITCH, y0 + r * PITCH))
                i += 1
    return out


def black_rects():
    """All black rectangles (x, y, w, h) in mm, origin top-left."""
    d = cv2.aruco.getPredefinedDictionary(DICT)
    rects = []
    for mid, x, y in markers():
        bits = cv2.aruco.generateImageMarker(d, mid, 6, borderBits=1)
        s = SIZE / 6
        for r in range(6):
            c = 0
            while c < 6:
                if bits[r, c] == 0:
                    e = c
                    while e < 6 and bits[r, e] == 0:
                        e += 1
                    rects.append((x + c * s, y + r * s, (e - c) * s, s))
                    c = e
                else:
                    c += 1
    return rects


def marker_corners_world():
    """id -> 4x3 nominal corner positions in world mm (z = 0, y up the page)."""
    out = {}
    for mid, x, y in markers():
        c = np.array([[x, y], [x + SIZE, y], [x + SIZE, y + SIZE], [x, y + SIZE]])
        out[mid] = np.column_stack([c[:, 0] - W / 2, H / 2 - c[:, 1], np.zeros(4)])
    return out


def sheet_image(px_per_mm=12):
    img = np.full((int(round(H * px_per_mm)), int(round(W * px_per_mm))), 255, np.uint8)
    for x, y, w, h in black_rects():
        a, b = int(round(x * px_per_mm)), int(round(y * px_per_mm))
        c, d = int(round((x + w) * px_per_mm)), int(round((y + h) * px_per_mm))
        img[b:d, a:c] = 0
    return img


def sheet_pdf() -> bytes:
    k = 72 / 25.4
    ops = ["0 g"]
    for x, y, w, h in black_rects():
        # tiny overlap so viewers do not draw hairline gaps between rows
        ops.append(f"{x * k:.4f} {(H - y - h) * k - 0.01:.4f} {w * k:.4f} {h * k + 0.02:.4f} re")
    ops.append("f")
    body = "\n".join(ops).encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W * k:.4f} {H * k:.4f}] /Contents 4 0 R /Resources << >> >>".encode(),
            b"<< /Length " + str(len(body)).encode() + b" >>\nstream\n" + body + b"\nendstream"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    return out + f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
