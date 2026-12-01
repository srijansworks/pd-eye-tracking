"""Guided protocol -> per-task batches -> wrist model, with fake bands on both wrists (no hardware).

Also checks parity: a signal sent in the band's format (gyro in deg/s, jittery device clock) gives the
same features as wrist_features on the original arrays, the way PADS is processed."""

import json
import socket
import threading
import time

import numpy as np
import pytest

from pdml.model import make_model
from pdml.wrist_batch import build_batches, segments
from pdml.wrist_features import wrist_features
from pdml.wrist_model import predict
from pdml.wrist_protocol import Task, run

SCHEMA = __import__("pathlib").Path(__file__).resolve().parents[2] / "docs" / "schema" / "measurement-batch.v1.schema.json"
TASKS = [Task("relaxed", "Relaxed", 3.0, "rest"), Task("stretch_hold", "StretchHold", 3.0, "hold")]


def _signal(n, tremor_hz, amp, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 100
    acc = np.column_stack([amp * np.sin(2 * np.pi * tremor_hz * t)] * 3) + rng.normal(0, 0.002, (n, 3))
    gyro = np.column_stack([10 * amp * np.sin(2 * np.pi * tremor_hz * t)] * 3) + rng.normal(0, 0.01, (n, 3))
    return acc, gyro                                          # g, rad/s (PADS units)


def _band(port, wrist, acc, gyro, stop):
    """Stream like the firmware: 10 samples per packet, gyro in deg/s, ~100 Hz in real time."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        seq = 0
        t0 = time.monotonic()
        while not stop.is_set() and seq + 10 <= len(acc):
            lines = []
            for i in range(seq, seq + 10):
                g = np.rad2deg(gyro[i])
                lines.append(f"S,{wrist},{i},{int(1000 + i * 10)},{acc[i, 0]:.5f},{acc[i, 1]:.5f},{acc[i, 2]:.5f},"
                             f"{g[0]:.4f},{g[1]:.4f},{g[2]:.4f}")
            s.sendto(("\n".join(lines) + "\n").encode(), ("127.0.0.1", port))
            seq += 10
            time.sleep(max(0, t0 + seq / 100 - time.monotonic()))


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as p:
        p.bind(("127.0.0.1", 0)); return p.getsockname()[1]


@pytest.fixture(scope="module")
def visit(tmp_path_factory):
    out = tmp_path_factory.mktemp("visit") / "wrist"
    port, stop = _free_port(), threading.Event()
    n = 3000                                                  # 30 s of data per band
    sig = {"left": _signal(n, 5.0, 0.05, 1), "right": _signal(n, 5.0, 0.005, 2)}   # one-sided 5 Hz tremor
    bands = [threading.Thread(target=_band, args=(port, w, *sig[w], stop), daemon=True) for w in sig]
    for b in bands:
        b.start()
    proto = run(out, port, TASKS, ready_s=0.5, wait_for_stick_s=5)
    stop.set()
    return out, proto, sig


def test_protocol_records_both_bands_and_task_windows(visit):
    out, proto, _ = visit
    meta = json.loads((out / "meta.json").read_text())
    assert set(meta["wrists"]) == {"left", "right"}
    assert [t["task"] for t in proto["tasks"]] == ["relaxed", "stretch_hold"]
    segs = segments(out)
    assert {(g["wrist"], g["task"]) for g in segs if g["features"]} == {
        (w, t) for w in ("left", "right") for t in ("relaxed", "stretch_hold")}
    left = next(g for g in segs if g["wrist"] == "left" and g["task"] == "relaxed")
    assert abs(left["features"]["acc_peak_freq"] - 5.0) < 0.5


def test_batches_validate_one_per_band(visit):
    jsonschema = pytest.importorskip("jsonschema")
    out, _, _ = visit
    batches = build_batches(out, session_id="00000000-0000-0000-0000-000000000000")
    assert sorted(b["recording"]["device_info"]["placement"] for b in batches) == ["left wrist", "right wrist"]
    schema = json.loads(SCHEMA.read_text())
    for b in batches:
        jsonschema.validate(b, schema)
        assert {m["task"] for m in b["measurements"]} == {"relaxed", "stretch_hold"}
        assert b["recording"]["protocol"] == "wrist_pads_v1"


def test_band_format_matches_pads_processing(visit):
    """Same seconds of signal: features from the band pipeline == wrist_features on the raw PADS-unit arrays."""
    out, proto, sig = visit
    seg = next(g for g in segments(out) if g["wrist"] == "left" and g["task"] == "relaxed")
    meta = json.loads((out / "meta.json").read_text())
    off = meta["wrists"]["left"]["offset_ms"]
    i0 = int(round((seg["start_ms"] - off - 1000) / 10))
    n = int(round((seg["end_ms"] - seg["start_ms"]) / 10)) + 1
    acc, gyro = sig["left"]
    ref = wrist_features(acc[i0:i0 + n], gyro[i0:i0 + n], 100.0)
    for k in ("acc_peak_freq", "acc_power_tremor_3_7hz", "gyro_rms", "gyro_relpower_tremor_3_7hz"):
        assert seg["features"][k] == pytest.approx(ref[k], rel=0.02, abs=0.02), k


def test_predict_picks_two_wrist_model(visit, tmp_path):
    out, _, _ = visit
    import pickle
    from pdml.wrist_model import recording_features
    feats, mode, groups = recording_features(out)
    assert mode == "both" and groups == ["posture", "rest"]
    names = sorted(feats)
    rng = np.random.default_rng(0)                       # tiny stand-in model (real one: wrist_model train)
    X, y = rng.normal(size=(40, len(names) + 1)), np.r_[np.zeros(20), np.ones(20)].astype(int)
    with open(tmp_path / "wrist_both.pkl", "wb") as f:
        pickle.dump({"model": make_model("logreg").fit(X, y), "feature_names": names + ["action__acc_rms__mean"],
                     "kind": "logreg", "target": "PD_vs_healthy", "cv": {"auc": 0.88}}, f)
    r = predict(out, tmp_path)
    assert r["model"] == "wrist_both" and 0 <= r["probability"] <= 1
    assert r["feature_coverage"] < 1 and "action" in r["missing_groups"]


def test_noise_floor_step_is_recorded_and_reported(tmp_path, monkeypatch):
    import pdml.wrist_protocol as wp
    monkeypatch.setattr(wp, "NOISE_FLOOR", Task("noise_floor", "", 3.0, "flat on the table"))
    monkeypatch.setattr("builtins.input", lambda *_: "")
    port, stop = _free_port(), threading.Event()
    acc, gyro = _signal(1500, 5.0, 0.0, 3)                      # a still band: noise only
    th = threading.Thread(target=_band, args=(port, "left", acc, gyro, stop), daemon=True); th.start()
    proto = wp.run(tmp_path / "w", port, [Task("relaxed", "Relaxed", 3.0, "rest")], ready_s=0.3,
                   wait_for_stick_s=5, noise_floor=True)
    stop.set()
    assert [t["task"] for t in proto["tasks"]] == ["noise_floor", "relaxed"]
    [b] = build_batches(tmp_path / "w")
    q = b["recording"]["quality"]
    assert 0 < q["noise_floor_acc_rms_g"] < 0.01                 # ~2 mg white noise per axis in _signal
    from pdml.wrist_model import recording_features
    feats, mode, groups = recording_features(tmp_path / "w")
    assert groups == ["rest"]                                    # the noise floor never feeds the model
