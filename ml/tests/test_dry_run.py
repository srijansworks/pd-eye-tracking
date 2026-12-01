"""The no-hardware dress rehearsal (pdml.dry_run) keeps working: fake bands over real UDP -> protocol ->
batches -> wrist model -> report, plus the synthetic phone walk. Short tasks; the eye part runs in
`python -m pdml.dry_run` itself (~1 min) and is covered piece by piece in eye-tracking/tests."""

from pathlib import Path

import pytest

from pdml import dry_run, visit
from pdml.gait import synthetic_walk_csv
from pdml.wrist_protocol import Task

ROOT = Path(__file__).resolve().parents[2]


def test_dry_run_wrist_and_gait_pass_every_check(tmp_path):
    if not (ROOT / "ml" / "models" / "wrist_both.pkl").exists():
        pytest.skip("run `python -m pdml.wrist_model train --data ../data/pads` first")
    tasks = [Task("relaxed", "Relaxed", 4.0, "rest"), Task("stretch_hold", "StretchHold", 4.0, "hold")]
    dry_run.wrist_part(tmp_path / "wrist", tasks)
    (tmp_path / "gait").mkdir()
    synthetic_walk_csv(tmp_path / "gait" / "Accelerometer.csv")
    parts = visit.collect(tmp_path)
    res = visit.report(parts)
    results = dry_run.checks(tmp_path, parts, res, len(tasks))
    assert all(ok for ok, _ in results), [msg for ok, msg in results if not ok]
    assert {b["recording"]["is_synthetic"] for k, b in parts["batches"] if k == "wrist"} == {True}
