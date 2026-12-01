"""Turn a recorded wrist stream into measurement batches for /api/v1/ingest (one batch per band).

    python -m pdml.wrist_batch recordings/visit01/wrist                 # after pdml.wrist_protocol
    python -m pdml.wrist_batch recordings/wrist01 --task rest           # a plain pdml.wrist_stream recording
    ... --session-id <id> --upload

Steps: drop duplicate packets, count lost samples from the sequence numbers, resample onto an exact
100 Hz grid on the band's own clock (Wi-Fi and the device loop make the spacing uneven), convert the
gyro from deg/s to rad/s (the units PADS and wrist_features use), cut out each task (protocol.json
from pdml.wrist_protocol, or the whole recording as one --task), compute wrist_features per task, and
wrap them in the shared batch format (docs/DATA_FORMAT.md). Raw samples stay on the laptop.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .wrist_features import remove_gravity, wrist_features

FS = 100.0
MIN_SAMPLES = 256          # wrist_features' Welch window; PADS skips shorter recordings too


def _iso(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000.0, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def load(rec_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, list[dict]], dict]:
    """-> ({wrist: samples[N, 8] = seq, device_ms, ax, ay, az, gx, gy, gz, sorted by seq, de-duplicated},
           {wrist: button events}, meta)."""
    meta = json.loads((rec_dir / "meta.json").read_text())
    rows: dict[str, dict[int, list[float]]] = defaultdict(dict)
    events: dict[str, list[dict]] = defaultdict(list)
    with open(rec_dir / "samples.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "S":
                rows[r["wrist"]][int(r["seq"])] = [float(r[k]) for k in (
                    "seq", "device_ms", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps")]
            elif r["kind"] == "E":
                events[r["wrist"]].append({"device_ms": float(r["device_ms"]), "label": r["ax_g"] or "button"})
    if not rows:
        raise SystemExit(f"No samples in {rec_dir / 'samples.csv'}")
    return {w: np.array([d[k] for k in sorted(d)]) for w, d in rows.items()}, events, meta


def resample(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (grid device_ms, acc[N,3] in g, gyro[N,3] in rad/s) on an exact 100 Hz grid."""
    dev = s[:, 1]
    grid = np.arange(dev[0], dev[-1] + 1e-6, 1000.0 / FS)   # include the last sample
    acc = np.column_stack([np.interp(grid, dev, s[:, i]) for i in (2, 3, 4)])
    gyro = np.deg2rad(np.column_stack([np.interp(grid, dev, s[:, i]) for i in (5, 6, 7)]))
    return grid, acc, gyro


def segments(rec_dir: Path, task: str | None = None) -> list[dict]:
    """Features per (wrist, task). Uses protocol.json if present, else the whole recording as `task`."""
    rec_dir = Path(rec_dir)
    data, _, meta = load(rec_dir)
    proto_file = rec_dir / "protocol.json"
    windows = json.loads(proto_file.read_text())["tasks"] if proto_file.exists() else None
    if windows is None and not task:
        raise SystemExit("No protocol.json here: pass --task (e.g. rest) to treat the whole recording as one task.")
    out = []
    for wrist, s in data.items():
        off = (meta.get("wrists", {}).get(wrist) or {}).get("offset_ms") or 0.0
        grid, acc, gyro = resample(s)
        # Raw band accel includes 1 g of gravity that moves between axes as the wrist turns; PADS (the model's
        # training data) is gravity-free. device_study.py: removing it cuts people whose score crosses 0.5
        # from 5.6% to 1.4%. Only when gravity is actually there (|acc| ~ 1 g), so gravity-free input is untouched.
        has_gravity = bool(0.7 < np.median(np.linalg.norm(acc, axis=1)) < 1.3)
        if has_gravity:
            acc = remove_gravity(acc, gyro, FS)
        spans = ([(w["task"], w.get("pads_task"), w["start_utc_ms"] - off, w["end_utc_ms"] - off) for w in windows]
                 if windows else [(task, None, s[0, 1], s[-1, 1] + 1)])
        for name, pads_task, a, b in spans:
            m = (grid >= a) & (grid < b)
            if m.sum() < MIN_SAMPLES:
                out.append({"wrist": wrist, "task": name, "pads_task": pads_task, "features": {},
                            "skipped": f"only {int(m.sum())} samples in this task"})
                continue
            # lost samples inside this task, from the sequence numbers
            inside = (s[:, 1] >= a) & (s[:, 1] < b)
            seq = s[inside, 0]
            expected = int(seq[-1] - seq[0] + 1) if len(seq) else 0
            out.append({"wrist": wrist, "task": name, "pads_task": pads_task, "gravity_removed": has_gravity,
                        "features": wrist_features(acc[m], gyro[m], FS),
                        "start_ms": float(grid[m][0] + off), "end_ms": float(grid[m][-1] + off),
                        "dropped": expected - len(seq), "expected": expected})
    return out


def unit_of(name: str) -> str:
    sensor = "g" if name.startswith("acc_") else "rad/s"
    if "_relpower_" in name or name.endswith("spectral_entropy"):
        return "ratio"
    if "_power_" in name:
        return f"log10 {sensor}^2"
    if name.endswith("peak_freq"):
        return "Hz"
    if name.endswith("peak_prominence"):
        return "1"
    if name.endswith("jerk_rms"):
        return f"{sensor}/s"
    return sensor                    # *_rms


def build_batches(rec_dir: Path, task: str | None = None, session_id: str | None = None) -> list[dict]:
    rec_dir = Path(rec_dir)
    data, events, meta = load(rec_dir)
    segs = segments(rec_dir, task)
    proto = rec_dir / "protocol.json"
    protocol = json.loads(proto.read_text()).get("protocol", "wrist_v1") if proto.exists() else "wrist_v1"
    batches = []
    for wrist, s in data.items():
        wm = meta.get("wrists", {}).get(wrist) or {}
        off = wm.get("offset_ms") or 0.0
        mine = [g for g in segs if g["wrist"] == wrist]
        measurements, task_events, skipped = [], [], []
        dropped = expected = 0
        for g in mine:
            if not g["features"]:
                skipped.append({"task": g["task"], "reason": g["skipped"]})
                continue
            loss = g["dropped"] / g["expected"] if g["expected"] else 1.0
            dropped += g["dropped"]; expected += g["expected"]
            flags = ["dropped_samples"] if loss > 0.02 else []
            conf = round(float(max(0.0, 1 - 5 * loss)), 3)   # 20% lost samples -> confidence 0
            measurements += [{"name": k, "value": round(float(v), 6), "unit": unit_of(k), "task": g["task"],
                              "confidence": conf, "quality_flags": flags,
                              "metadata": {"wrist": wrist, "pads_task": g["pads_task"]}}
                             for k, v in g["features"].items() if np.isfinite(v)]
            task_events += [{"t": _iso(g["start_ms"]), "kind": "task_start", "task": g["task"], "data": {}},
                            {"t": _iso(g["end_ms"]), "kind": "task_end", "task": g["task"], "data": {}}]
        floor = next((g for g in mine if g["task"] == "noise_floor" and g["features"]), None)
        t_dev = (s[-1, 1] - s[0, 1]) / 1000.0
        eff_fs = (len(s) - 1) / t_dev if t_dev > 0 else 0.0
        rec_flags = (["dropped_samples"] if expected and dropped / expected > 0.02 else []) + \
                    (["undersampled"] if eff_fs < 0.9 * FS else [])
        batches.append({
            "schema_version": "1.0",
            "session_id": session_id,
            "recording": {
                "modality": "wrist",
                "started_at": _iso(s[0, 1] + off),
                "ended_at": _iso(s[-1, 1] + off),
                "sample_rate_hz": FS,
                "protocol": protocol,
                "is_synthetic": bool(meta.get("is_synthetic", False)),
                "clock": {"source": meta.get("clock_source", "udp_min_delay"), "offset_ms": off, "sync_event": None},
                "device_info": {"model": "M5StickS3 (M5Unified IMU)", "firmware": "m5stick_wrist",
                                "placement": f"{wrist} wrist"},
                "quality": {"flags": rec_flags, "dropped_samples": dropped, "expected_samples": expected,
                            "effective_rate_hz": round(eff_fs, 2),
                            "clock_offset_spread_ms": wm.get("offset_spread_ms"), "skipped_tasks": skipped,
                            # band lying still: its own noise (see pdml.device_study for why this matters)
                            "gravity_removed": any(g.get("gravity_removed") for g in mine),
                            "noise_floor_acc_rms_g": floor["features"]["acc_rms"] if floor else None,
                            "noise_floor_gyro_rms_rad_s": floor["features"]["gyro_rms"] if floor else None},
            },
            "measurements": measurements,
            "events": task_events + [{"t": _iso(e["device_ms"] + off), "kind": "marker", "task": None,
                                      "data": {"source": e["label"]}} for e in events.get(wrist, [])],
        })
    return batches


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--task", help="only without protocol.json: name for the whole recording (rest, posture, ...)")
    ap.add_argument("--session-id")
    ap.add_argument("--upload", action="store_true", help="POST to /api/v1/ingest (needs eyetrack + its .env)")
    a = ap.parse_args(argv)
    batches = build_batches(a.dir, a.task, a.session_id)
    for b in batches:
        wrist = b["recording"]["device_info"]["placement"].split()[0]
        path = a.dir / f"batch_{wrist}.json"
        path.write_text(json.dumps(b, indent=2))
        print(f"{wrist}: {len(b['measurements'])} measurements -> {path}  quality {b['recording']['quality']}")
        if a.upload:
            from eyetrack.upload import upload_batch   # same venv as the eye pipeline
            print(upload_batch(b))


if __name__ == "__main__":
    main()
