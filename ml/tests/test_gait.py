"""Gait from a phone accelerometer CSV (Sensor Logger layout), on a synthetic walk with known cadence."""

import json
from pathlib import Path

import numpy as np
import pytest

from pdml.gait import build_batch, load_csv
from pdml.gait import synthetic_walk_csv as _walk_csv

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "schema" / "measurement-batch.v1.schema.json"


def test_load_detects_nanoseconds(tmp_path):
    _walk_csv(tmp_path / "a.csv", seconds=12)
    t, acc, epoch_ms = load_csv(tmp_path / "a.csv")
    assert 11 < t[-1] < 14 and acc.shape[1] == 3 and abs(epoch_ms - 1.7e12) < 1


def test_gait_measures_known_walk(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    steps = _walk_csv(tmp_path / "walk.csv", cadence=110, cv=0.03)
    b = build_batch(tmp_path / "walk.csv", session_id="00000000-0000-0000-0000-000000000000")
    jsonschema.validate(b, json.loads(SCHEMA.read_text()))
    m = {x["name"]: x["value"] for x in b["measurements"]}
    assert abs(m["gait_cadence"] - 110) < 5
    true_cv = np.std(steps, ddof=1) / np.mean(steps)
    assert abs(m["step_time_cv"] - true_cv) < 0.015
    assert m["stride_regularity"] > 0.5 and 0.5 < m["gait_symmetry_ratio"] <= 1.2
    assert b["recording"]["modality"] == "gait" and b["recording"]["clock"]["source"] == "phone_utc"


def test_irregular_walk_scores_less_regular(tmp_path):
    _walk_csv(tmp_path / "steady.csv", cv=0.02, seed=1)
    _walk_csv(tmp_path / "shuffle.csv", cv=0.12, seed=1)
    s = {x["name"]: x["value"] for x in build_batch(tmp_path / "steady.csv")["measurements"]}
    u = {x["name"]: x["value"] for x in build_batch(tmp_path / "shuffle.csv")["measurements"]}
    assert u["step_time_cv"] > s["step_time_cv"] and u["stride_regularity"] < s["stride_regularity"]
