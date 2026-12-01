"""Wrist stick pipeline without the stick: fake UDP packets -> recorder -> batch -> JSON Schema."""

import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from pdml.wrist_batch import build_batches, unit_of
from pdml.wrist_stream import OffsetEstimator, parse_packet, record

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "schema" / "measurement-batch.v1.schema.json"


def fake_packets(seconds=6.0, tremor_hz=5.0, drop_every=97, wrist="left"):
    """Packets as the firmware sends them: 10 samples each, accel in g (with gravity), gyro in deg/s."""
    rng = np.random.default_rng(0)
    lines = []
    for seq in range(int(seconds * 100)):
        ms = 1000 + seq * 10 + int(rng.integers(-1, 2))          # loop jitter on the device clock
        tt = seq / 100
        gx = 30 * np.sin(2 * np.pi * tremor_hz * tt) + rng.normal(0, 1)   # deg/s
        ax = 0.05 * np.sin(2 * np.pi * tremor_hz * tt)
        if seq % drop_every == 0 and seq:
            continue                                                       # lost on Wi-Fi
        lines.append(f"S,{wrist},{seq},{ms},{ax:.4f},0.0100,1.0000,{gx:.3f},0.500,-0.200")
        if seq == 300:
            lines.append(f"E,{wrist},{seq},{ms},button")
    return ["\n".join(lines[i:i + 10]) + "\n" for i in range(0, len(lines), 10)]


def test_parse_packet_and_offset():
    rows = parse_packet(b"S,left,1,1010,0.1,0.2,1.0,3,4,5\nE,left,1,1012,button\ngarbage\n")
    assert [r[0] for r in rows] == ["S", "E"] and len(rows[1]) == 10
    est = OffsetEstimator()
    for delay in (30, 4, 12, 50):
        est.add(5000 + delay, 1000)       # true offset 4000 ms + Wi-Fi delay
    assert est.offset_ms() == 4004 and est.spread_ms() == 26


def test_udp_record_to_schema_valid_batch(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:   # free port
        probe.bind(("127.0.0.1", 0)); port = probe.getsockname()[1]

    def send():
        time.sleep(0.3)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for i, pk in enumerate(fake_packets()):
                s.sendto(pk.encode(), ("127.0.0.1", port))
                if i == 5:
                    s.sendto(pk.encode(), ("127.0.0.1", port))   # duplicated packet
                time.sleep(0.002)

    th = threading.Thread(target=send); th.start()
    meta = record(tmp_path / "w", seconds=2.5, port=port)
    th.join()
    assert meta["wrists"]["left"]["offset_ms"] is not None

    [b] = build_batches(tmp_path / "w", task="rest", session_id="00000000-0000-0000-0000-000000000000")
    jsonschema.validate(b, json.loads(SCHEMA.read_text()))
    m = {x["name"]: x for x in b["measurements"]}
    assert abs(m["gyro_peak_freq"]["value"] - 5.0) <= 0.5
    assert m["gyro_peak_freq"]["unit"] == "Hz" and m["acc_rms"]["unit"] == "g"
    q = b["recording"]["quality"]
    assert q["dropped_samples"] == 6 and q["expected_samples"] == 600     # duplicates removed, losses counted
    assert [e["kind"] for e in b["events"]] == ["task_start", "task_end", "marker"]
    # gyro arrived in deg/s; features must be in rad/s like PADS (30 deg/s sine -> rms ~0.37 rad/s)
    assert 0.25 < m["gyro_rms"]["value"] < 0.5


def test_units():
    assert unit_of("acc_power_tremor_3_7hz") == "log10 g^2"
    assert unit_of("gyro_relpower_low_1_3hz") == "ratio"
    assert unit_of("gyro_jerk_rms") == "rad/s/s"


def _write_rec(d, acc, gyro_rad, wrist="left"):
    import csv
    d.mkdir(parents=True)
    with open(d / "samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "wrist", "seq", "device_ms", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
        for i in range(len(acc)):
            g = np.rad2deg(gyro_rad[i])
            w.writerow(["S", wrist, i, 1000 + 10 * i, *[f"{v:.6f}" for v in acc[i]], *[f"{v:.5f}" for v in g]])
    (d / "meta.json").write_text(json.dumps({"wrists": {wrist: {"offset_ms": 0}}}))


def test_band_gravity_is_removed_before_features(tmp_path):
    """Real band data includes gravity turning with the wrist; the pipeline must hand the model gravity-free
    features (like PADS). Same movement with and without gravity -> same features."""
    from pdml.device_study import add_gravity
    from pdml.wrist_batch import segments
    t = np.arange(3000) / 100
    gyro = np.zeros((3000, 3)); gyro[:, 0] = 1.5 * np.sin(2 * np.pi * 1.2 * t)
    move = np.zeros((3000, 3)); move[:, 1] = 0.02 * np.sin(2 * np.pi * 5 * t)
    with_g = move + add_gravity(gyro[None], np.random.default_rng(1))[0]
    _write_rec(tmp_path / "g", with_g, gyro)
    _write_rec(tmp_path / "free", move, gyro)
    [a] = segments(tmp_path / "g", task="rest")
    [b] = segments(tmp_path / "free", task="rest")
    assert a["gravity_removed"] and not b["gravity_removed"]
    for k in ("acc_rms", "acc_power_low_1_3hz", "acc_peak_freq", "acc_relpower_tremor_3_7hz"):
        assert a["features"][k] == pytest.approx(b["features"][k], rel=0.05, abs=0.3), k
