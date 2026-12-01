"""Dress rehearsal of a whole visit with NO hardware: fake glasses, fake wrist bands, fake phone walk ->
the real pipeline -> one report (and optionally one upload). Run it after any change, before a real visit.

    python -m pdml.dry_run --out recordings/dryrun                  # ~3 min, quick wrist tasks
    python -m pdml.dry_run --out recordings/dryrun --full           # all 11 wrist tasks (~5 min)
    python -m pdml.dry_run --out recordings/dryrun --upload --participant SYN-101

What is real and what is faked:
  eye    simulated OV2640 glasses video (CIF 400x296, 30 fps, 16 mm, rolling shutter, JPEG) through the real
         near-IR tracker, calibration, features and batch export. Not the on-screen `eyetrack record`
         window: practise that by hand with `python -m eyetrack.nearir.fake_stream` (docs/SHEET1_HARDWARE.md).
  wrist  two fake M5StickS3 bands (pdml.fake_stick) sending real UDP packets, with gravity, noise, 2%
         packet loss and a 5 Hz tremor on the left; the real guided protocol, recorder, batches and model.
  gait   a synthetic phone CSV through the real gait pipeline.
Every batch is marked is_synthetic, so an upload is labelled as test data. Exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
from pathlib import Path

from . import fake_stick, visit
from .gait import synthetic_walk_csv
from .wrist_batch import segments
from .wrist_protocol import QUICK, TASKS, run

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "schema" / "measurement-batch.v1.schema.json"


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def eye_part(out: Path) -> None:
    from eyetrack.cli import analyze
    from eyetrack.nearir.hardware_study import CONDITIONS
    from eyetrack.nearir.render import EyeCamera
    from eyetrack.nearir.simulate import simulate_ir
    w, h, pp, fps, kw = CONDITIONS["cif_400x296_30fps_16mm"]          # the recommended glasses setting
    cam = EyeCamera(width=w, height=h, px_per_mm=pp, eye_cx=w / 2, eye_cy=h * 128 / 240)
    rec, _, _ = simulate_ir(fps=fps, seed=1, camera=cam, protocol="eye_v4", method="fast",
                            anti_error_rate=0.34, **kw)
    rec.save(out)
    analyze(out, plot=False)


def wrist_part(out: Path, tasks) -> None:
    port = _free_udp_port()
    stop = fake_stick.start(port, loss=0.02)
    try:
        run(out, port, tasks, ready_s=1.0, wait_for_stick_s=10, noise_floor=True, confirm=lambda _: None)
    finally:
        stop.set()
    meta = json.loads((out / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps({**meta, "is_synthetic": True}, indent=2))


def checks(out: Path, parts: dict, res: dict, n_tasks: int) -> list[tuple[bool, str]]:
    c: list[tuple[bool, str]] = []
    if parts["eye_measurements"] is not None:                    # None with --no-eye
        eye = {m["name"]: m for m in parts["eye_measurements"]}
        found = eye.get("pupil_found_fraction", {}).get("value", 0)
        c.append((len(eye) > 5 and found >= 0.9, f"eye: {len(eye)} measurements, pupil found in {found:.0%} of frames"))
    wrist = [b for k, b in parts["batches"] if k == "wrist"]
    c.append((len(wrist) == 2, f"wrist: {len(wrist)} band batches (expect left + right)"))
    meta = json.loads((out / "wrist" / "meta.json").read_text())
    offs = {w: m["offset_ms"] for w, m in meta["wrists"].items()}
    c.append((all(v is not None for v in offs.values()), f"wrist: clock offset found for {sorted(offs)}"))
    proto = json.loads((out / "wrist" / "protocol.json").read_text())["tasks"]
    c.append((len(proto) == n_tasks + 1, f"wrist: {len(proto)} task windows (noise floor + {n_tasks} tasks)"))
    for b in wrist:
        q, wr = b["recording"]["quality"], b["recording"]["device_info"]["placement"]
        c.append((q["gravity_removed"] and q["noise_floor_acc_rms_g"] is not None and not q["skipped_tasks"],
                  f"wrist {wr}: gravity removed {q['gravity_removed']}, noise floor "
                  f"{(q['noise_floor_acc_rms_g'] or 0) * 1000:.1f} mg, dropped "
                  f"{q['dropped_samples']}/{q['expected_samples']}, skipped {q['skipped_tasks'] or 'none'}"))
    peak = {g["wrist"]: g["features"]["acc_peak_freq"] for g in segments(out / "wrist")
            if g["task"] == "relaxed" and g["features"]}
    c.append((abs(peak.get("left", 0) - 5.0) < 0.5, f"wrist: fake 5 Hz left tremor measured at {peak.get('left', 0):.2f} Hz"))
    w = res.get("wrist") or {}
    # The fake bands sit perfectly still through the movement tasks, nothing like a PADS person, so the
    # out-of-range guard SHOULD reject them. Real volunteers should come out usable.
    c.append((w.get("model") == "wrist_both" and not w.get("usable", True),
              f"wrist model: {w.get('model')}, coverage {w.get('feature_coverage', 0):.0%}; out-of-range guard "
              f"rejects the fake bands ({w.get('out_of_range_fraction', 0):.0%} of features outside PADS)"))
    cad = {m["name"]: m["value"] for m in parts["gait"] or []}.get("gait_cadence", 0)
    c.append((abs(cad - 110) < 5, f"gait: cadence {cad:.1f} steps/min (fake walk = 110)"))
    comb = res.get("combined") or {}
    c.append((comb.get("probability") is not None or parts["eye_measurements"] is None, f"report: score from {'+'.join(comb.get('sensors_used') or []) or 'nothing'}"))
    try:
        import jsonschema
        schema = json.loads(SCHEMA.read_text())
        for _, b in parts["batches"]:
            jsonschema.validate({**b, "session_id": "00000000-0000-4000-8000-000000000000"}, schema)
        c.append((True, f"all {len(parts['batches'])} batches match measurement-batch.v1 schema"))
    except ImportError:
        c.append((True, "schema check skipped (pip install jsonschema)"))
    except Exception as e:                              # jsonschema.ValidationError
        c.append((False, f"schema: {str(e).splitlines()[0]}"))
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("recordings/dryrun"))
    ap.add_argument("--full", action="store_true", help="all 11 wrist tasks instead of the quick 4")
    ap.add_argument("--no-eye", action="store_true", help="skip the ~1 min eye simulation")
    ap.add_argument("--upload", action="store_true", help="also upload (needs a device key with modality 'other')")
    ap.add_argument("--participant", default="SYN-101")
    a = ap.parse_args(argv)
    if a.out.exists():
        shutil.rmtree(a.out)                            # always a fresh rehearsal
    tasks = TASKS if a.full else [t for t in TASKS if t.task in QUICK]
    if not a.no_eye:
        print("== eye: simulated glasses video -> tracker -> measurements")
        eye_part(a.out / "eye")
    print(f"== wrist: fake bands -> guided protocol ({len(tasks)} tasks)")
    wrist_part(a.out / "wrist", tasks)
    print("== gait: synthetic phone walk")
    (a.out / "gait").mkdir(parents=True)
    synthetic_walk_csv(a.out / "gait" / "Accelerometer.csv")

    parts = visit.collect(a.out)
    for _, b in parts["batches"]:
        b["recording"]["is_synthetic"] = True
    res = visit.report(parts)
    (a.out / "report.json").write_text(json.dumps(res, indent=2, default=str))
    (a.out / "batches").mkdir()
    for i, (kind, b) in enumerate(parts["batches"]):
        (a.out / "batches" / f"{i}_{kind}.json").write_text(json.dumps(b, indent=2))
    print("\n" + visit.render_visit(res))
    if a.upload:
        visit.upload(a.out, parts, a.participant, None)

    results = checks(a.out, parts, res, len(tasks))
    print("\nDry-run checks:")
    for ok, msg in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
    bad = sum(not ok for ok, _ in results)
    print(f"\n{'All checks passed' if not bad else f'{bad} check(s) FAILED'}. Files in {a.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
