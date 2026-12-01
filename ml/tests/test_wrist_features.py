"""Wrist features recover a known tremor frequency and separate tremor from no tremor."""

import numpy as np
import pytest

from pdml.wrist_features import wrist_features


def synth(freq=5.0, amp=0.05, fs=100.0, seconds=10.24, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fs)
    acc = np.column_stack([amp * np.sin(2 * np.pi * freq * t), 0.3 * amp * np.sin(2 * np.pi * freq * t + 1),
                           np.ones_like(t)])                    # gravity on z
    acc += rng.normal(0, 0.005, acc.shape)
    gyro = np.gradient(acc, 1 / fs, axis=0) * 0.2 + rng.normal(0, 0.01, acc.shape)
    return acc, gyro


@pytest.mark.parametrize("f0", [4.5, 5.5, 9.0])
def test_peak_frequency_recovered(f0):
    acc, gyro = synth(freq=f0)
    d = wrist_features(acc, gyro)
    assert d["acc_peak_freq"] == pytest.approx(f0, abs=0.5)


def test_parkinsonian_band_power_higher_for_5hz_tremor():
    d_trem = wrist_features(*synth(freq=5.0, amp=0.05))
    d_none = wrist_features(*synth(freq=5.0, amp=0.0))
    assert d_trem["acc_relpower_tremor_3_7hz"] > 0.6
    assert d_trem["acc_power_tremor_3_7hz"] > d_none["acc_power_tremor_3_7hz"] + 1.5   # >30x power
    assert d_trem["acc_peak_prominence"] > 10 * d_none["acc_peak_prominence"]


def test_gravity_does_not_count_as_movement():
    acc, _ = synth(amp=0.0)
    assert wrist_features(acc, None)["acc_rms"] < 0.02


def test_remove_gravity_recovers_movement_while_the_wrist_turns():
    """Raw band data = movement + 1 g turning with the wrist. After remove_gravity the features match the
    gravity-free signal PADS was recorded as; without it the 1-3 Hz band is swamped."""
    from pdml.device_study import add_gravity
    from pdml.wrist_features import remove_gravity, wrist_features
    rng = np.random.default_rng(0)
    t = np.arange(2048) / 100
    gyro = np.zeros((1, 2048, 3))
    gyro[0, :, 0] = 2.0 * np.sin(2 * np.pi * 1.5 * t)          # wrist rolling back and forth
    gyro[0, :, 1] = 0.5 * np.sin(2 * np.pi * 0.7 * t)
    move = np.zeros((1, 2048, 3)); move[0, :, 2] = 0.02 * np.sin(2 * np.pi * 5 * t)   # 5 Hz tremor
    raw = move + add_gravity(gyro, rng)
    clean = wrist_features(move[0], gyro[0])
    naive = wrist_features(raw[0], gyro[0])
    fixed = wrist_features(remove_gravity(raw, gyro)[0], gyro[0])
    assert naive["acc_power_low_1_3hz"] - clean["acc_power_low_1_3hz"] > 5        # the problem
    assert abs(fixed["acc_power_low_1_3hz"] - clean["acc_power_low_1_3hz"]) < 0.5  # the fix
    assert fixed["acc_rms"] == pytest.approx(clean["acc_rms"], rel=0.02)
    assert fixed["acc_peak_freq"] == pytest.approx(5.0, abs=0.5)
