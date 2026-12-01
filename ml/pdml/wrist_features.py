"""Tremor and movement features from a wrist IMU (accelerometer + gyroscope).

Works on any wrist sensor: the PADS smartwatch dataset now, the team's own wrist
band later. Input: a (N, 3) accelerometer array in g and/or a (N, 3) gyroscope
array in rad/s, sampled at `fs` Hz (PADS: 100 Hz).

Why these features (textbook signal processing, nothing exotic):
* Parkinsonian rest tremor is typically ~4-6 Hz; essential tremor often 4-12 Hz
  and more during posture/action. So we measure power in frequency BANDS and
  where the dominant tremor peak sits.
* Gravity (constant ~1 g) is removed with a high-pass filter so only movement remains.
* PD usually starts on ONE side, so left/right ASYMMETRY is computed by the caller
  (pads.py) from per-wrist features.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

BANDS = {
    "low_1_3hz": (1.0, 3.5),
    "tremor_3_7hz": (3.5, 7.5),       # parkinsonian tremor range
    "high_7_12hz": (7.5, 12.0),       # essential / physiological tremor range
}


def _highpass(x: np.ndarray, fs: float, fc: float = 0.5) -> np.ndarray:
    b, a = signal.butter(2, fc / (fs / 2), btype="high")
    return signal.filtfilt(b, a, x, axis=0)


def _features_one(x: np.ndarray, fs: float, prefix: str) -> dict[str, float]:
    """Features for one 3-axis sensor."""
    x = np.asarray(x, float)
    x = _highpass(x - x.mean(axis=0), fs)
    mag = np.linalg.norm(x, axis=1)                       # orientation-independent
    # Use the axis-summed PSD so tremor along any axis counts.
    f, pxx = signal.welch(x, fs=fs, nperseg=min(256, len(x)), axis=0)
    p = pxx.sum(axis=1)
    band = (f >= 1.0) & (f <= 12.0)
    total = float(np.trapezoid(p[band], f[band])) + 1e-12
    out = {f"{prefix}_rms": float(np.sqrt(np.mean(mag ** 2)))}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        bp = float(np.trapezoid(p[m], f[m]))
        out[f"{prefix}_power_{name}"] = float(np.log10(bp + 1e-12))
        out[f"{prefix}_relpower_{name}"] = bp / total
    m = (f >= 3.0) & (f <= 12.0)
    k = int(np.argmax(p[m]))
    out[f"{prefix}_peak_freq"] = float(f[m][k])
    out[f"{prefix}_peak_prominence"] = float(p[m][k] / (np.median(p[band]) + 1e-12))
    pn = p[band] / (p[band].sum() + 1e-12)
    out[f"{prefix}_spectral_entropy"] = float(-(pn * np.log(pn + 1e-12)).sum() / np.log(len(pn)))
    jerk = np.diff(x, axis=0) * fs
    out[f"{prefix}_jerk_rms"] = float(np.sqrt(np.mean(np.sum(jerk ** 2, axis=1))))
    return out


def wrist_features(acc: np.ndarray | None, gyro: np.ndarray | None, fs: float = 100.0) -> dict[str, float]:
    out: dict[str, float] = {}
    if acc is not None:
        out.update(_features_one(acc, fs, "acc"))
    if gyro is not None:
        out.update(_features_one(gyro, fs, "gyro"))
    return out


def _gravity_pass(acc, gyro, g, k, dt):
    """One forward complementary-filter pass from starting direction g. -> (movement acc, final g)."""
    out = np.empty_like(acc)
    for t in range(acc.shape[-2]):
        g = (1 - k) * g + k * acc[..., t, :]               # drift correction toward the measured direction
        g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12
        out[..., t, :] = acc[..., t, :] - g                # gravity is 1 g
        # Carry the estimate to the next sample with this sample's rotation rate. A fixed world vector seen
        # from the turning sensor rotates the other way: exact rotation (Rodrigues).
        w = -gyro[..., t, :] * dt
        th = np.linalg.norm(w, axis=-1, keepdims=True)
        ax = w / np.maximum(th, 1e-12)
        g = g * np.cos(th) + np.cross(ax, g) * np.sin(th) + ax * np.sum(ax * g, axis=-1, keepdims=True) * (1 - np.cos(th))
    return out, g


def remove_gravity(acc: np.ndarray, gyro: np.ndarray, fs: float = 100.0, tau_s: float = 0.5) -> np.ndarray:
    """Raw accelerometer (includes gravity, in g) -> movement-only acceleration, like the Apple Watch
    'user acceleration' that PADS (and so the wrist model) was trained on.

    Complementary filter: the gravity direction is carried forward by the gyroscope (fast, but drifts) and
    pulled toward the accelerometer's direction with time constant tau_s (slow, but drift-free). A plain
    high-pass can't do this: when the wrist turns, gravity moves between axes at the speed of the movement
    (1-3 Hz), right inside the feature bands. To avoid a start-up error (the wrist may be moving in the first
    second), a backward pass first finds the gravity direction at the start, then the real forward pass runs.

    acc, gyro: (..., T, 3); gyro in rad/s. Works on one recording or a stack of equal-length recordings."""
    acc, gyro = np.asarray(acc, float), np.asarray(gyro, float)
    dt, k = 1.0 / fs, (1.0 / fs) / tau_s
    g = acc[..., : max(1, int(0.5 * fs)), :].mean(axis=-2)
    g /= np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12
    _, g = _gravity_pass(acc, gyro, g, k, dt)                                   # settle on the end direction
    _, g = _gravity_pass(acc[..., ::-1, :], -gyro[..., ::-1, :], g, k, dt)      # run back to the start
    return _gravity_pass(acc, gyro, g, k, dt)[0]
