"""Record the M5StickS3 wrist stream (firmware/m5stick_wrist) on the laptop.

    python -m pdml.wrist_stream --out recordings/wrist01 --seconds 120

Writes <out>/samples.csv (one row per IMU sample, device clock) and <out>/meta.json with the
clock offset that maps device time onto this laptop's UTC clock, which is also the eye
recording's clock when both run on the same laptop. That replaces the manual sync tap.

Clock offset: each packet arrives some (variable) Wi-Fi delay after its newest sample was
taken, so host_time - device_time = offset + delay. The packet with the SMALLEST difference
had the least delay; its difference is the best offset estimate (error = that packet's
delay, usually a few ms on a quiet network). Reported as offset_ms and offset_spread_ms.
"""

from __future__ import annotations

import argparse
import csv
import json
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

COLUMNS = ["kind", "wrist", "seq", "device_ms", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]


class OffsetEstimator:
    """Device-ms -> host-UTC-ms offset from (host arrival, newest device timestamp) pairs.
    shortcut: ignores clock drift (ESP32 crystals ~ +-20 ppm = ~2 ms over 2 min); fit a line if sessions get long."""

    def __init__(self):
        self.diffs: list[float] = []

    def add(self, host_ms: float, device_ms: float) -> None:
        self.diffs.append(host_ms - device_ms)

    def offset_ms(self) -> float | None:
        return min(self.diffs) if self.diffs else None

    def spread_ms(self) -> float | None:
        if len(self.diffs) < 2:
            return None
        s = sorted(self.diffs)
        return s[len(s) // 2] - s[0]     # median minus best = typical Wi-Fi delay


def parse_packet(data: bytes) -> list[list[str]]:
    rows = []
    for line in data.decode("ascii", "replace").splitlines():
        parts = line.strip().split(",")
        if parts and parts[0] == "S" and len(parts) == 10:
            rows.append(parts)
        elif parts and parts[0] == "E" and len(parts) >= 5:
            rows.append(parts[:4] + [parts[4]] + [""] * 5)
    return rows


def record(out: Path, seconds: float, port: int = 5005, stop: threading.Event | None = None,
           progress: dict | None = None) -> dict:
    """Record until `seconds` pass or `stop` is set. One or two sticks (left/right) can share the port;
    each gets its own clock offset. `progress['samples']` is updated live (for the guided protocol)."""
    out.mkdir(parents=True, exist_ok=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.5)
    est: dict[str, OffsetEstimator] = {}
    counts: dict[str, int] = {}
    started = datetime.now(timezone.utc)
    progress = progress if progress is not None else {}
    print(f"Listening on UDP {port} (up to {seconds:.0f} s, Ctrl-C to stop early)...")
    t_end = time.monotonic() + seconds
    with open(out / "samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        try:
            while time.monotonic() < t_end and not (stop and stop.is_set()):
                try:
                    data, _ = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                host_ms = time.time() * 1000.0
                rows = parse_packet(data)
                samples = [r for r in rows if r[0] == "S"]
                if samples:
                    wr = samples[0][1]
                    est.setdefault(wr, OffsetEstimator()).add(host_ms, max(float(r[3]) for r in samples))
                    counts[wr] = counts.get(wr, 0) + len(samples)
                    progress["samples"] = sum(counts.values())
                    progress["wrists"] = sorted(counts)
                w.writerows(rows)
        except KeyboardInterrupt:
            pass
    sock.close()
    meta = {"started_at_utc": started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "clock_source": "udp_min_delay",
            "wrists": {wr: {"samples": counts[wr], "offset_ms": e.offset_ms(), "offset_spread_ms": e.spread_ms()}
                       for wr, e in est.items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{sum(counts.values())} samples from {sorted(counts) or 'no stick'} saved to {out}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--port", type=int, default=5005)
    a = ap.parse_args()
    record(a.out, a.seconds, a.port)
