"""A stand-in for the XIAO glasses camera: serves synthetic IR eye video as an MJPEG HTTP stream,
the same kind of stream firmware/xiao_eye_cam serves, so the whole eye path can be practised and
tested before the hardware arrives.

    python -m eyetrack.nearir.fake_stream --fps 30 --size 400x296       # then, in another terminal:
    eyetrack check-camera --camera http://127.0.0.1:8081/stream --camera-type ir --ir-method fast

The eye looks around (slow drift, a saccade every second, a blink every ~4 s). JPEG quality and
frame rate mimic an OV2640, so this also shows how compression and low fps affect the tracker.
"""

from __future__ import annotations

import argparse
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from .render import EyeCamera, EyeState, render

BOUNDARY = "frame"


def eye_state(t: float) -> EyeState:
    k = int(t)                                    # a new fixation target each second (saccade)
    rng = np.random.default_rng(k)
    gx, gy = rng.uniform(-12, 12), rng.uniform(-8, 8)
    lid = 0.0 if (t % 4.0) < 0.12 else 1.0         # 120 ms blink every 4 s
    return EyeState(gx + 0.3 * math.sin(2 * t), gy, pupil_mm=4.0 + 0.3 * math.sin(0.5 * t), lid_open=lid)


def make_handler(fps: float, size: tuple[int, int], quality: int):
    w, h = size
    cam = EyeCamera(width=w, height=h, px_per_mm=9.0 * w / 320, eye_cx=w / 2, eye_cy=h * 128 / 240)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):          # keep the terminal quiet
            pass

        def do_GET(self):
            if self.path != "/stream":
                self.send_error(404); return
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.end_headers()
            t0, i, rng = time.monotonic(), 0, np.random.default_rng(0)
            try:
                while True:
                    img, _ = render(cam, eye_state(i / fps), rng)
                    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                     f"Content-Length: {len(jpg)}\r\n\r\n".encode() + jpg.tobytes() + b"\r\n")
                    i += 1
                    time.sleep(max(0.0, t0 + i / fps - time.monotonic()))
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(port: int = 8081, fps: float = 30.0, size=(400, 296), quality: int = 80, host: str = "127.0.0.1"):
    srv = ThreadingHTTPServer((host, port), make_handler(fps, size, quality))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--size", default="400x296", help="WxH, e.g. 400x296 (OV2640 CIF) or 640x480")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality (the XIAO firmware uses ~12 on its 0-63 scale)")
    a = ap.parse_args()
    w, h = map(int, a.size.lower().split("x"))
    serve(a.port, a.fps, (w, h), a.quality)
    print(f"Fake glasses camera at http://127.0.0.1:{a.port}/stream ({w}x{h}, {a.fps:g} fps). Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
