"""Near-eye IR (glasses camera) pipeline: pupil detector accuracy and end-to-end
measurements on synthetic IR video with exact ground truth."""

import json

import numpy as np
import pytest

from eyetrack import calibration, features
from eyetrack.export import build_batch
from eyetrack.nearir.pupil import PupilDetector
from eyetrack.nearir.render import EyeCamera, EyeState, render


def test_pupil_detector_subpixel_on_open_eyes():
    cam, rng, det = EyeCamera(), np.random.default_rng(7), PupilDetector()
    errs, derrs = [], []
    for _ in range(120):
        st = EyeState(rng.uniform(-18, 18), rng.uniform(-10, 10), rng.uniform(2.5, 6.5))
        img, tr = render(cam, st, rng)
        det.reset()
        p = det.detect(img)
        assert p.ok and p.confidence > 0.6
        errs.append(np.hypot(p.cx - tr["cx"], p.cy - tr["cy"]))
        derrs.append(abs(p.major - tr["major"]))
    assert np.median(errs) < 0.3 and np.max(errs) < 1.0     # pixels
    assert np.median(derrs) < 0.5


def test_closed_eye_is_not_a_pupil():
    cam, rng, det = EyeCamera(), np.random.default_rng(8), PupilDetector()
    accepted = 0
    for _ in range(40):
        img, tr = render(cam, EyeState(rng.uniform(-10, 10), 0, 4.0, lid_open=0.02), rng)
        det.reset()
        accepted += det.detect(img).ok
    assert accepted <= 2


def test_size_jump_is_rejected_in_video():
    cam, rng, det = EyeCamera(), np.random.default_rng(9), PupilDetector()
    for _ in range(10):
        det.detect(render(cam, EyeState(0, 0, 4.0), rng)[0])
    p = det.detect(render(cam, EyeState(0, 0, 7.0), rng)[0])  # +75% in one frame: impossible
    assert not p.ok


@pytest.mark.slow
def test_glasses_pipeline_end_to_end_60fps():
    from eyetrack.nearir.simulate import simulate_ir
    rec, stim, truth = simulate_ir(fps=60, seed=2)
    c = calibration.fit(rec, stim)
    assert c["rmse_x_deg"] < 0.3
    calibration.apply(rec, c)
    ms, q = features.compute(rec, stim)
    d = {m["name"]: m["value"] for m in ms}
    assert d["saccade_gain_median"] == pytest.approx(truth["saccade_gain"], abs=0.04)
    assert d["saccade_latency_median"] == pytest.approx(truth["latency_median_ms"], abs=20)
    assert d["pursuit_velocity_gain"] == pytest.approx(truth["pursuit_gain"], abs=0.08)
    assert d["pupil_diameter_median"] == pytest.approx(truth["pupil_mm_median"], abs=0.1)   # mm
    assert d["pupil_found_fraction"] > 0.95
    assert "nearir" in q["flags"]
    # Pupillary light reflex (eye_v3 'plr' block): latency to 10% of constriction
    # = 240 ms delay + 0.15 s * ln(1/0.9) ~ 256 ms; amplitude ~30% of a 4 mm pupil.
    assert d["plr_latency"] == pytest.approx(256, abs=35)
    assert d["plr_constriction_amplitude"] == pytest.approx(0.30, abs=0.06)
    assert 4.0 < d["plr_max_constriction_velocity"] < 10.0          # mm/s
    batch = build_batch(rec, ms, q, stim, session_id="00000000-0000-4000-8000-000000000002")
    json.dumps(batch, allow_nan=False)                          # API-safe JSON


def test_wrong_size_memory_recovers():
    """Real LPW video: early mistakes taught the size prior a wrong pupil size and it then
    rejected the true pupil for the whole recording. It must re-acquire within a few frames."""
    cam, rng, det = EyeCamera(), np.random.default_rng(10), PupilDetector()
    det.recent_major = [20.0] * 15                    # poisoned memory (true pupil ~54 px)
    oks = [det.detect(render(cam, EyeState(0, 0, 6.0), rng)[0]).ok for _ in range(6)]
    assert any(oks[:4]) and all(oks[4:])


def test_nn_cache_from_own_camera_size(tmp_path):
    """Own-camera videos (e.g. OV2640 at 400x296, not LPW's 640x480) land in the 160x120 cache
    with labels scaled per axis, and split by person folder."""
    import cv2
    import json
    from eyetrack.nearir.label import save_labels
    from eyetrack.nearir.nn_data import build

    W, H = 400, 296
    for person in ("p1", "p2", "p3"):
        d = tmp_path / "own" / person
        d.mkdir(parents=True)
        w = cv2.VideoWriter(str(d / "eye.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
        labs = []
        for i in range(8):
            img = np.full((H, W, 3), 180, np.uint8)
            cx, cy = 100 + 20 * i, 80 + 10 * i
            cv2.circle(img, (cx, cy), 12, (20, 20, 20), -1)
            w.write(img)
            labs.append((cx, cy) if i != 3 else (0, 0))   # frame 3 = "blink", must be skipped
        w.release()
        save_labels(d / "eye.txt", np.array(labs, float))

    summary = build(str(tmp_path / "own"), str(tmp_path / "cache"), train_step=1, eval_step=1,
                    test_people=["p3"], val_people=["p2"])
    assert summary["train"] == {"frames": 7, "people": ["p1"]}
    assert summary["test"]["people"] == ["p3"]
    X, y = np.load(tmp_path / "cache" / "train_X.npy"), np.load(tmp_path / "cache" / "train_y.npy")
    assert X.shape[1:] == (120, 160)
    assert np.allclose(y[0], (100 * 160 / W, 80 * 120 / H), atol=1e-3)
    assert json.loads((tmp_path / "cache" / "split.json").read_text())["val"]["people"] == ["p2"]


def test_ir_blinks_counted_from_confidence_dips_at_low_fps():
    """30 fps glasses camera: a 150 ms blink often never hides the pupil completely (pupil still 'found'),
    but the detector's confidence dips. Those dips must count as blinks (simulated OV2640 undercounted 28-59%)."""
    from eyetrack import events as ev
    fps, n = 30, 600
    t = np.arange(n) / fps
    conf = np.full(n, 0.97) + np.random.default_rng(0).normal(0, 0.01, n)
    blink_score = np.zeros(n)
    for b in (60, 200, 340, 480):              # four blinks: two frames of partial lid cover, pupil never lost
        conf[b:b + 2] = (0.55, 0.45)
    rec = {"ear": np.full(n, np.nan), "pupil_conf": conf}
    closed = ev.closed_eye_mask(blink_score, ev.openness(rec), np.ones(n))
    assert len(ev.detect_blinks(t, closed)) == 4
    rec_webcam = {"ear": np.full(n, 0.3), "pupil_conf": conf}
    assert ev.openness(rec_webcam) is rec_webcam["ear"]     # webcam path unchanged
