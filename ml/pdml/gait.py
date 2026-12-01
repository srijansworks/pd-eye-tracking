"""Gait from a phone in a trouser pocket: accelerometer CSV -> gait measurements -> batch. RESEARCH ONLY.

No app of our own yet: record with any phone sensor-logging app that exports a CSV with a time column and
x/y/z accelerometer columns (e.g. "Sensor Logger", iOS/Android: Accelerometer.csv with time in ns).
Protocol: phone in the front trouser pocket, walk normally in a straight line for >= 30 s (or 2 x 10 m).

    python -m pdml.gait Accelerometer.csv --out recordings/visit01/gait [--session-id <id> --upload]

Measures (autocorrelation method, Moe-Nilssen & Helbostad 2004, J Biomech 37:121; orientation-free
because it uses the acceleration magnitude):
  gait_cadence        steps per minute                       PD: often normal or higher with shorter steps
  step_time_mean      s
  step_time_cv        step-to-step variability (SD/mean)      PD: higher (Hausdorff 2009)
  step_regularity     autocorrelation at one step (0-1)       PD: lower
  stride_regularity   autocorrelation at one stride (0-1)
  gait_symmetry_ratio step_regularity / stride_regularity     1 = left and right steps alike
There is no gait MODEL: these are measurements for the report, not a Parkinson's score.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import signal

FS = 100.0
TIME_COLS = ("time", "timestamp", "seconds_elapsed", "t")


def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray, float | None]:
    """-> (t seconds from start, acc[N,3], start epoch ms or None). Accepts ns / ms / s time columns."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} is empty")
    cols = {c.lower().strip(): c for c in rows[0]}
    tcol = next((cols[c] for c in TIME_COLS if c in cols), None)
    axes = [next((cols[c] for c in (a, f"acc_{a}", f"acc{a}", f"acceleration_{a}", f"{a}_acc") if c in cols), None)
            for a in "xyz"]
    if tcol is None or None in axes:
        raise SystemExit(f"Need a time column ({'/'.join(TIME_COLS)}) and x/y/z columns; found {list(rows[0])}")
    t = np.array([float(r[tcol]) for r in rows])
    acc = np.array([[float(r[a]) for a in axes] for r in rows])
    order = np.argsort(t)
    t, acc = t[order], acc[order]
    span = t[-1] - t[0]
    scale = 1e-9 if span > 1e8 else 1e-3 if span > 1e4 else 1.0      # ns, ms or s (a walk is < ~3 h)
    epoch_ms = t[0] * scale * 1000 if t[0] * scale > 1e9 else None     # absolute time if it looks like epoch
    return (t - t[0]) * scale, acc, epoch_ms


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - x.mean()
    n = len(x)
    ac = np.array([np.dot(x[:n - k], x[k:]) for k in range(max_lag + 1)])
    return ac / ac[0]


def gait_features(t: np.ndarray, acc: np.ndarray) -> dict[str, float]:
    grid = np.arange(0, t[-1], 1 / FS)
    if len(grid) < 10 * FS:
        raise SystemExit(f"Walk too short: {len(grid) / FS:.1f} s (need >= 10 s, ideally 30 s)")
    a = np.column_stack([np.interp(grid, t, acc[:, i]) for i in range(3)])
    mag = np.linalg.norm(a, axis=1)
    b, c = signal.butter(2, [0.5 / (FS / 2), 5.0 / (FS / 2)], btype="band")
    m = signal.filtfilt(b, c, mag)
    ac = _autocorr(m, int(2.5 * FS))
    # step = first autocorrelation peak in 0.3-0.8 s; stride = the peak near twice that.
    lo, hi = int(0.3 * FS), int(0.8 * FS)
    step_lag = lo + int(np.argmax(ac[lo:hi]))
    s_lo, s_hi = int(1.6 * step_lag), min(len(ac) - 1, int(2.4 * step_lag))
    stride_lag = s_lo + int(np.argmax(ac[s_lo:s_hi]))
    step_reg, stride_reg = float(ac[step_lag]), float(ac[stride_lag])
    # Individual steps: peaks at least ~0.7 step apart, for step-time variability.
    peaks, _ = signal.find_peaks(m, distance=max(1, int(0.7 * step_lag)), prominence=0.3 * np.std(m))
    st = np.diff(peaks) / FS
    st = st[(st > 0.5 * step_lag / FS) & (st < 1.5 * step_lag / FS)]     # drop turns / pauses
    step_time = stride_lag / FS / 2
    return {
        "gait_cadence": 60.0 / step_time,
        "step_time_mean": float(np.mean(st)) if len(st) > 3 else step_time,
        "step_time_cv": float(np.std(st, ddof=1) / np.mean(st)) if len(st) > 3 else float("nan"),
        "step_regularity": step_reg,
        "stride_regularity": stride_reg,
        "gait_symmetry_ratio": step_reg / stride_reg if stride_reg > 0 else float("nan"),
        "walk_duration": float(grid[-1]),
        "step_count": float(len(peaks)),
    }


UNITS = {"gait_cadence": "1/min", "step_time_mean": "s", "step_time_cv": "ratio", "step_regularity": "ratio",
         "stride_regularity": "ratio", "gait_symmetry_ratio": "ratio", "walk_duration": "s", "step_count": "count"}


def _iso(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000.0, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_batch(csv_path: Path, session_id: str | None = None, task: str = "walk",
                device: str = "phone in front trouser pocket") -> dict:
    t, acc, epoch_ms = load_csv(Path(csv_path))
    f = gait_features(t, acc)
    eff = (len(t) - 1) / t[-1]
    flags = ["undersampled"] if eff < 50 else []
    conf = 1.0 if f["stride_regularity"] > 0.4 else 0.5   # weak periodicity = probably not steady walking
    start = epoch_ms if epoch_ms is not None else datetime.now(timezone.utc).timestamp() * 1000 - t[-1] * 1000
    return {
        "schema_version": "1.0",
        "session_id": session_id,
        "recording": {
            "modality": "gait", "started_at": _iso(start), "ended_at": _iso(start + t[-1] * 1000),
            "sample_rate_hz": round(eff, 2), "protocol": "gait_walk_v1", "is_synthetic": False,
            "clock": {"source": "phone_utc" if epoch_ms is not None else "unknown", "offset_ms": 0, "sync_event": None},
            "device_info": {"model": "phone accelerometer (CSV export)", "placement": device},
            "quality": {"flags": flags, "effective_rate_hz": round(eff, 2)},
        },
        "measurements": [{"name": k, "value": round(float(v), 6), "unit": UNITS[k], "task": task,
                          "confidence": conf, "quality_flags": flags, "metadata": {}}
                         for k, v in f.items() if np.isfinite(v)],
        "events": [],
    }


def synthetic_walk_csv(path, cadence=110.0, cv=0.03, seconds=40, seed=0) -> np.ndarray:
    """A fake Sensor Logger Accelerometer.csv of steady walking (tests, dry run). -> true step times' diffs."""
    rng = np.random.default_rng(seed)
    step = 60.0 / cadence
    times = np.cumsum(rng.normal(step, cv * step, int(seconds / step) + 2))
    fs = 100
    t = np.arange(0, times[-1], 1 / fs)
    vert = np.zeros_like(t)
    for i, ts in enumerate(times):               # a heel-strike bump per step, left/right slightly different
        amp = 3.0 if i % 2 else 2.4
        vert += amp * np.exp(-0.5 * ((t - ts) / 0.06) ** 2)
    acc = np.column_stack([0.3 * vert, 9.81 + vert, 0.2 * np.sin(2 * np.pi * t / (2 * step))])
    R = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]])          # phone tilted in the pocket
    acc = acc @ R.T + rng.normal(0, 0.15, acc.shape)
    t_ns = (1.7e18 + t * 1e9).astype(np.int64)
    with open(path, "w") as f:
        f.write("time,seconds_elapsed,z,y,x\n")
        for i in range(len(t)):
            f.write(f"{t_ns[i]},{t[i]:.4f},{acc[i, 2]:.4f},{acc[i, 1]:.4f},{acc[i, 0]:.4f}\n")
    return np.diff(times[:-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--session-id")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args(argv)
    b = build_batch(a.csv, a.session_id)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "batch.json").write_text(json.dumps(b, indent=2))
    (a.out / "measurements.json").write_text(json.dumps({"measurements": b["measurements"]}, indent=2))
    for m in b["measurements"]:
        print(f"  {m['name']:22s} {m['value']:.3f} {m['unit']}")
    if a.upload:
        from eyetrack.upload import upload_batch
        print(upload_batch(b))


if __name__ == "__main__":
    main()
