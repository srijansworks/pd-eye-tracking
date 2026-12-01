"""A stand-in for the M5StickS3 wrist band: sends the firmware's UDP packets from this laptop, so the wrist
recorder, guided protocol and visit report can be practised before the hardware arrives.

    python -m pdml.fake_stick                     # left band with a 5 Hz tremor + healthy right band
    python -m pdml.wrist_protocol --out recordings/practice/wrist --quick     # in another terminal

Packets match firmware/m5stick_wrist: 10 lines `S,<wrist>,<seq>,<device_ms>,ax,ay,az,gx,gy,gz` per packet,
accel in g WITH gravity (like the real IMU), gyro in deg/s, 100 Hz in real time, its own device clock.
Assumed noise (not measured on our stick): accel 2 mg rms, gyro 0.2 deg/s rms + 0.5 deg/s bias per axis.
"""

from __future__ import annotations

import argparse
import socket
import threading
import time

import numpy as np


def stream(port: int, wrist: str, stop: threading.Event, host: str = "127.0.0.1", tremor_hz: float = 0.0,
           tremor_g: float = 0.0, loss: float = 0.0, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    up = rng.normal(size=3); up[2] = abs(up[2]) + 2; up /= np.linalg.norm(up)    # band tilted on the wrist
    bias = rng.normal(0, 0.5, 3)
    axis = np.array([0.3, 1.0, 0.5]) / np.linalg.norm([0.3, 1.0, 0.5])
    w, tremor_rad = 2 * np.pi * tremor_hz, np.deg2rad(1.0) if tremor_g else 0.0     # 1 degree of rocking
    dev0 = float(rng.integers(5_000, 60_000))                 # device clock: ms since the stick booted
    seq, t0 = 0, time.monotonic()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        while not stop.is_set():
            lines = []
            for i in range(seq, seq + 10):
                t = i / 100.0
                # tremor = the wrist rocking about `axis` (gravity tilts with it, consistent with the gyro)
                # plus a small linear shake
                th = tremor_rad * np.sin(w * t)
                a = up - th * np.cross(axis, up) + tremor_g * np.sin(w * t) * np.array([1.0, 0.6, 0.3]) \
                    + rng.normal(0, 0.002, 3)
                g = np.rad2deg(tremor_rad * w * np.cos(w * t) * axis) + bias + rng.normal(0, 0.2, 3)
                lines.append(f"S,{wrist},{i},{int(dev0 + i * 10)},{a[0]:.5f},{a[1]:.5f},{a[2]:.5f},"
                             f"{g[0]:.4f},{g[1]:.4f},{g[2]:.4f}")
            if rng.random() >= loss:
                s.sendto(("\n".join(lines) + "\n").encode(), (host, port))
            seq += 10
            time.sleep(max(0.0, t0 + seq / 100 - time.monotonic()))


def start(port: int = 5005, host: str = "127.0.0.1", tremor_side: str | None = "left", loss: float = 0.0):
    """Both bands in background threads. Returns the stop Event."""
    stop = threading.Event()
    for i, w in enumerate(("left", "right")):
        tremor = (5.0, 0.03) if w == tremor_side else (0.0, 0.0)
        threading.Thread(target=stream, args=(port, w, stop, host, *tremor, loss, i), daemon=True).start()
    return stop


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--tremor", choices=["left", "right", "none"], default="left", help="which band shakes at 5 Hz")
    ap.add_argument("--loss", type=float, default=0.02, help="fraction of packets dropped, like Wi-Fi")
    a = ap.parse_args()
    stop = start(a.port, a.host, None if a.tremor == "none" else a.tremor, a.loss)
    print(f"Fake left + right bands -> udp://{a.host}:{a.port} (tremor: {a.tremor}). Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
