"""A whole visit folder (eye batch + wrist protocol recording + phone CSV) -> one session + one report."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pdml import visit
from pdml.wrist_protocol import TASKS

ROOT = Path(__file__).resolve().parents[2]


def _wrist_recording(d: Path, seconds_scale=1.0):
    """Both bands, all PADS tasks, written directly in the recorder's format (no UDP)."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, windows, host0 = [], [], 1.7e12
    for w in ("left", "right"):
        seq, dev = 0, 1000.0
        for t in TASKS:
            n = int(t.seconds * 100)
            start = dev
            for i in range(n):
                a = rng.normal(0, 0.01, 3) + (0.03 * np.sin(2 * np.pi * 5 * i / 100) if w == "left" else 0)
                g = rng.normal(0, 0.5, 3)
                rows.append(["S", w, seq, f"{dev:.1f}", *[f"{v:.5f}" for v in a], *[f"{v:.4f}" for v in g]])
                seq += 1; dev += 10.0
            if w == "left":
                windows.append({"task": t.task, "pads_task": t.pads, "start_utc_ms": start + host0, "end_utc_ms": dev + host0})
            dev += 3000.0; seq += 300
    with open(d / "samples.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "wrist", "seq", "device_ms", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
        wr.writerows(rows)
    (d / "meta.json").write_text(json.dumps({"clock_source": "test", "wrists": {
        w: {"offset_ms": host0, "offset_spread_ms": 2} for w in ("left", "right")}}))
    (d / "protocol.json").write_text(json.dumps({"protocol": "wrist_pads_v1", "tasks": windows}))


@pytest.fixture
def visit_dir(tmp_path):
    if not (ROOT / "ml" / "models" / "wrist_both.pkl").exists():
        pytest.skip("run `python -m pdml.wrist_model train --data ../data/pads` first")
    v = tmp_path / "visit01"
    (v / "eye").mkdir(parents=True)
    shutil.copy(ROOT / "docs" / "examples" / "eye-batch.example.json", v / "eye" / "measurements.json")
    _wrist_recording(v / "wrist")
    from test_gait import _walk_csv
    (v / "gait").mkdir()
    _walk_csv(v / "gait" / "Accelerometer.csv")
    return v


def test_offline_report(visit_dir, capsys, monkeypatch):
    monkeypatch.setattr("pdml.wrist_model.MAX_OUT_OF_RANGE", 1.0)    # see the next test for the guard itself
    visit.main([str(visit_dir)])
    rep = json.loads((visit_dir / "report.json").read_text())
    assert rep["wrist"]["model"] == "wrist_both" and rep["wrist"]["feature_coverage"] == 1.0
    assert 0 <= rep["combined"]["probability"] <= 1 and "wrist" in rep["combined"]["sensors_used"]
    assert any(m["name"] == "gait_cadence" for m in rep["gait"]) and rep["missing"] == []
    assert "Wrist model wrist_both" in (visit_dir / "report.txt").read_text()


def test_wrist_unlike_pads_is_left_out_of_the_score(visit_dir):
    """These fake bands sit still through every task, nothing like a PADS person: no wrist probability is used."""
    visit.main([str(visit_dir)])
    rep = json.loads((visit_dir / "report.json").read_text())
    assert rep["wrist"]["usable"] is False and rep["wrist"]["out_of_range_fraction"] > 0.05
    assert "wrist" not in rep["combined"]["sensors_used"]
    assert "WRIST RESULT NOT USED" in (visit_dir / "report.txt").read_text()


def test_upload_puts_every_part_in_one_session(visit_dir, monkeypatch):
    import eyetrack.upload as up
    sent, created = [], []
    monkeypatch.setattr(up, "create_session", lambda code, proto: created.append((code, proto)) or "sess-1")
    monkeypatch.setattr(up, "upload_batch", lambda b: sent.append(b) or {"duplicate": False})
    visit.main([str(visit_dir), "--participant", "P01", "--upload"])
    kinds = sorted(b["recording"]["modality"] for b in sent)
    assert kinds == ["eye", "gait", "wrist", "wrist"] and {b["session_id"] for b in sent} == {"sess-1"}
    assert created == [("P01", "visit_v1")]
    visit.main([str(visit_dir), "--upload"])                    # re-run: reuses session.json, no new session
    assert len(created) == 1 and {b["session_id"] for b in sent} == {"sess-1"}
