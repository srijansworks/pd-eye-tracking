"""Guided wrist test: the PADS task sequence, recorded from one or two M5StickS3 bands.

    python -m pdml.wrist_protocol --out recordings/visit01/wrist [--say] [--quick]

The PADS-trained wrist model only means something if our recordings follow the same tasks for the
same length, so this script walks the wearer through them (on screen, and spoken with --say on a Mac)
and writes protocol.json with each task's start/end on the laptop clock. `pdml.wrist_batch` and
`pdml.wrist_model` then cut the stream into those tasks.

Task list and durations from the PADS files (Varghese et al., npj Parkinson's Disease 2024; 100 Hz,
2048 or 1024 samples per task). The INSTRUCTIONS are our reading of the task names: check them against
the paper's protocol before a real study.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .wrist_stream import record


@dataclass(frozen=True)
class Task:
    task: str          # our snake_case task name (batch 'task' field)
    pads: str          # PADS record name (selects the model's task group)
    seconds: float
    instruction: str


TASKS = [
    Task("relaxed", "Relaxed", 20.48, "Sit still with both hands resting on your thighs. Relax."),
    Task("relaxed_task", "RelaxedTask", 20.48, "Keep your hands resting. Count backwards out loud from 100 in steps of 7."),
    Task("stretch_hold", "StretchHold", 10.24, "Stretch both arms straight out in front of you, palms down, and hold."),
    Task("lift_hold", "LiftHold", 10.24, "Bend your elbows and hold both hands in front of your chest, fingers pointing at each other."),
    Task("hold_weight", "HoldWeight", 10.24, "Hold a full water bottle in each hand with arms stretched out in front."),
    Task("point_finger", "PointFinger", 10.24, "Point your index fingers at a spot in front of you and hold them there."),
    Task("drink_glas", "DrinkGlas", 10.24, "Pick up a glass, bring it to your mouth as if drinking, and put it down. Repeat."),
    Task("cross_arms", "CrossArms", 10.24, "Cross your arms over your chest, then uncross them. Repeat."),
    Task("touch_index", "TouchIndex", 10.24, "Touch your two index fingers together in front of you, then apart. Repeat."),
    Task("touch_nose", "TouchNose", 10.24, "Touch your nose with your index finger, then stretch the arm out. Repeat, both hands."),
    Task("entrainment", "Entrainment", 20.48, "Tap a steady rhythm on your thigh with one hand. Keep the other hand resting."),
]
QUICK = ("relaxed", "relaxed_task", "stretch_hold", "touch_nose")    # ~1 minute: rest, posture, action
# Before strapping on: the band lying still measures its own noise floor. The PADS model's resting features are a few
# mg; device_study.py shows sensor noise near that level costs accuracy, so every recording keeps this number.
NOISE_FLOOR = Task("noise_floor", "", 10.24, "Lay the wrist bands flat on the table and don't touch the table.")


def _say(text: str, on: bool) -> None:
    print(text, flush=True)
    if on:
        subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(out: Path, port: int = 5005, tasks=TASKS, ready_s: float = 4.0, speak: bool = False,
        wait_for_stick_s: float = 15.0, noise_floor: bool = False, confirm=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    stop, progress = threading.Event(), {"samples": 0}
    total = sum(t.seconds + ready_s for t in tasks) + wait_for_stick_s + 10
    th = threading.Thread(target=record, args=(out, total, port, stop, progress), daemon=True)
    th.start()
    t0 = time.monotonic()
    while progress["samples"] == 0 and time.monotonic() - t0 < wait_for_stick_s:
        time.sleep(0.2)
    if progress["samples"] == 0:
        stop.set(); th.join()
        raise SystemExit("No data from any wrist stick. Check it shows an IP address, is on the same Wi-Fi, "
                         "and that secrets.h has this laptop's IP.")
    _say(f"Wrist sensors found: {', '.join(progress.get('wrists', []))}.", speak)
    windows = []
    try:
        if noise_floor:
            _say(NOISE_FLOOR.instruction, speak)
            time.sleep(ready_s)
            start = time.time() * 1000.0
            time.sleep(NOISE_FLOOR.seconds)
            windows.append({"task": NOISE_FLOOR.task, "pads_task": "", "start_utc_ms": start, "end_utc_ms": time.time() * 1000.0})
            _say("Now strap the bands on, snug but comfortable.", speak)
            (confirm or input)("Press Enter when the bands are on... ")
        for i, t in enumerate(tasks, 1):
            _say(f"Task {i} of {len(tasks)}. {t.instruction}", speak)
            time.sleep(ready_s)
            _say("Start.", speak)
            start = time.time() * 1000.0
            time.sleep(t.seconds)
            end = time.time() * 1000.0
            _say("Stop. Relax.", speak)
            windows.append({"task": t.task, "pads_task": t.pads, "start_utc_ms": start, "end_utc_ms": end})
            (out / "protocol.json").write_text(json.dumps({"protocol": "wrist_pads_v1", "tasks": windows}, indent=2))
    finally:
        time.sleep(1.0)                 # let the last packets arrive
        stop.set()
        th.join()
    _say("Done. Thank you.", speak)
    return {"protocol": "wrist_pads_v1", "tasks": windows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--say", action="store_true", help="speak the instructions (macOS `say`)")
    ap.add_argument("--quick", action="store_true", help="4 tasks (~1 min) instead of all 11 (~3 min)")
    ap.add_argument("--no-noise-floor", action="store_true", help="skip the 10 s band-on-the-table noise measurement")
    a = ap.parse_args()
    ap_tasks = [t for t in TASKS if t.task in QUICK] if a.quick else TASKS
    run(a.out, a.port, ap_tasks, speak=a.say, noise_floor=not a.no_noise_floor)
