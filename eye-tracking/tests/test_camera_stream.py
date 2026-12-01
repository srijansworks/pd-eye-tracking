"""Camera sources other than a local index (the ESP32 XIAO streams over the network).

No network camera here, so a video file stands in: OpenCV opens files and stream URLs
through the same non-AVFoundation path that a URL takes.
"""

import time

import cv2
import numpy as np

from eyetrack.camera import Camera, parse_camera


def test_parse_camera():
    assert parse_camera("0") == 0
    assert parse_camera(" 2 ") == 2
    assert parse_camera("http://192.168.4.1:81/stream") == "http://192.168.4.1:81/stream"


def test_camera_opens_a_non_index_source(tmp_path):
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    for i in range(20):
        w.write(np.full((120, 160, 3), i * 10, np.uint8))
    w.release()

    cam = Camera(path).start()
    got, deadline = [], time.monotonic() + 3
    while len(got) < 5 and time.monotonic() < deadline:
        got += cam.frames()
        time.sleep(0.01)
    cam.stop()
    assert len(got) >= 5
    assert got[0].image.shape[:2] == (120, 160)
    assert all(b.t >= a.t for a, b in zip(got, got[1:]))


def test_fake_glasses_stream_through_url_camera_and_ir_tracker():
    """Same path as the XIAO: MJPEG over HTTP -> Camera(url) -> near-IR pupil tracker."""
    import socket
    from eyetrack.nearir.fake_stream import serve
    from eyetrack.nearir.tracker import NearIRTracker

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = serve(port, fps=30, size=(400, 296))
    try:
        cam = Camera(f"http://127.0.0.1:{port}/stream").start()
        frames, deadline = [], time.monotonic() + 10
        while len(frames) < 45 and time.monotonic() < deadline:
            frames += cam.frames()
            time.sleep(0.01)
        cam.stop()
    finally:
        srv.shutdown()
    assert len(frames) >= 45
    assert frames[0].image.shape[:2] == (296, 400)
    fps = (len(frames) - 1) / (frames[-1].t - frames[0].t)
    assert 20 < fps < 40
    tr = NearIRTracker(method="classic")
    found = [tr.process(f.image, f.t).blink_score == 0 for f in frames]
    assert sum(found) / len(found) > 0.8
