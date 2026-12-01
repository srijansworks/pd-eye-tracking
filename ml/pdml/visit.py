"""One visit = glasses + wrist band(s) + phone gait -> one session in the backend + one report. RESEARCH ONLY.

Record each part into one visit folder (any part may be missing), then run this:

    recordings/visit01/eye/      eyetrack record --out recordings/visit01/eye --camera http://<xiao>:81/stream --camera-type ir ...
    recordings/visit01/wrist/    python -m pdml.wrist_protocol --out recordings/visit01/wrist --say
    recordings/visit01/gait/     put the phone's Accelerometer.csv here

    python -m pdml.visit recordings/visit01                       # report only (offline)
    python -m pdml.visit recordings/visit01 --participant P01 --upload

Upload: every part goes into ONE session (created once, saved in session.json so re-running is a safe
retry). Needs a device key with modality 'other' (supabase/admin/add_visit_laptop_key.sql): an 'eye' key is
refused for wrist and gait data. Report: eye markers vs published values + the wrist model, fused (pdml.assess), plus gait
measurements as context. Written to report.json and report.txt in the visit folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .assess import assess, render


def collect(visit: Path) -> dict:
    """Find each part of the visit and build its batch(es). Missing parts are reported, not fatal."""
    parts: dict = {"batches": [], "missing": [], "eye_measurements": None, "wrist_dir": None, "gait": None}
    eye = visit / "eye" / "measurements.json"
    if eye.exists():
        b = json.loads(eye.read_text())
        parts["batches"].append(("eye", b))
        parts["eye_measurements"] = b["measurements"]
    else:
        parts["missing"].append("eye (run `eyetrack record --out <visit>/eye ...`)")
    wrist = visit / "wrist"
    if (wrist / "samples.csv").exists():
        from .wrist_batch import build_batches
        parts["batches"] += [("wrist", b) for b in build_batches(wrist)]
        parts["wrist_dir"] = wrist if (wrist / "protocol.json").exists() else None
    else:
        parts["missing"].append("wrist (run `python -m pdml.wrist_protocol --out <visit>/wrist`)")
    gait_csv = sorted((visit / "gait").glob("*.csv")) if (visit / "gait").is_dir() else []
    if gait_csv:
        from .gait import build_batch
        b = build_batch(gait_csv[0])
        parts["batches"].append(("gait", b))
        parts["gait"] = b["measurements"]
    else:
        parts["missing"].append("gait (put the phone's accelerometer CSV in <visit>/gait/)")
    return parts


def report(parts: dict) -> dict:
    wrist = None
    if parts["wrist_dir"] is not None:
        from .wrist_model import predict
        wrist = predict(parts["wrist_dir"])
    res = assess(parts["eye_measurements"] or [], wrist["probability"] if wrist and wrist["usable"] else None)
    res["wrist"] = wrist
    res["gait"] = parts["gait"]
    res["missing"] = parts["missing"]
    return res


def render_visit(res: dict) -> str:
    out = [render(res)]
    if res.get("wrist"):
        w = res["wrist"]
        out.append(f"\nWrist model {w['model']} (PADS CV AUC {w['cv_auc_on_pads']:.2f}): tasks {', '.join(w['task_groups'])}; "
                   f"feature coverage {w['feature_coverage']:.0%}" +
                   (f"; not recorded: {', '.join(w['missing_groups'])}" if w["missing_groups"] else ""))
        if not w["usable"]:
            out.append(f"  WRIST RESULT NOT USED: {w['out_of_range_fraction']:.0%} of features are far outside the PADS "
                       "training data (wrong task, loose band, or a bug). Check the recording and redo the wrist test.")
    if res.get("gait"):
        out.append("\nGait (context only, no gait model):")
        out += [f"  {m['name']:22s} {m['value']:.3g} {m['unit']}" for m in res["gait"]]
    if res.get("missing"):
        out.append("\nNot recorded in this visit: " + "; ".join(res["missing"]))
    return "\n".join(out)


def upload(visit: Path, parts: dict, participant: str | None, session_id: str | None) -> str:
    from eyetrack.upload import create_session, upload_batch   # same venv as the eye pipeline
    saved = visit / "session.json"
    if not session_id and saved.exists():
        session_id = json.loads(saved.read_text())["session_id"]
        print(f"Reusing session {session_id} from session.json")
    if not session_id:
        if not participant:
            raise SystemExit("Pass --participant (pseudonymous code, never a name) or --session-id.")
        session_id = create_session(participant, "visit_v1")
    saved.write_text(json.dumps({"session_id": session_id}, indent=2))
    for kind, b in parts["batches"]:
        b["session_id"] = session_id
        r = upload_batch(b)
        print(f"uploaded {kind}: {len(b['measurements'])} measurements {'(already there)' if r.get('duplicate') else ''}")
    return session_id


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("visit", type=Path)
    ap.add_argument("--participant", help="pseudonymous participant code (creates the session on first upload)")
    ap.add_argument("--session-id")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args(argv)
    parts = collect(a.visit)
    if not parts["batches"]:
        raise SystemExit(f"Nothing recorded in {a.visit} yet.")
    if a.upload:
        upload(a.visit, parts, a.participant, a.session_id)
    res = report(parts)
    (a.visit / "report.json").write_text(json.dumps(res, indent=2, default=str))
    text = render_visit(res)
    (a.visit / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
