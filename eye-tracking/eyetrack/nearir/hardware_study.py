"""Which eye measurements survive the OV2640 camera, and which FRAME_SIZE / mounting to use. Simulation.

    python -m eyetrack.nearir.hardware_study --seeds 2 --workers 3 [--out results/hardware_study.json]

Each condition runs the full eye_v4 protocol (prosaccades, antisaccades, pursuit, light reflex) through the
synthetic glasses camera with that camera's flaws, then the REAL tracker + feature code, and compares every
measurement with the simulation's ground truth.

Camera geometry: the 75 mm OV2640 has a 130 deg lens; at distance d from the eye the image is
2 * d * tan(65 deg) wide, so px per mm = width_px / that. The planned OV9281 design is the reference.
Not modelled: lens distortion, real eyelids/lashes, LED glare, Wi-Fi frame drops (see docs/SHEET1_HARDWARE.md).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def ppmm(width_px: int, dist_mm: float, fov_deg: float = 130.0) -> float:
    return width_px / (2 * dist_mm * math.tan(math.radians(fov_deg / 2)))


OV2640 = dict(jpeg_quality=70, contrast=0.75, noise=8.0)
CONDITIONS = {
    # name: (width, height, px_per_mm, fps, extra simulate_ir kwargs)
    "ov9281_plan_120fps": (320, 240, 9.0, 120, dict()),
    "cif_400x296_20fps_24mm": (400, 296, ppmm(400, 24), 20, dict(rolling_shutter_s=0.017, **OV2640)),
    "cif_400x296_30fps_24mm": (400, 296, ppmm(400, 24), 30, dict(rolling_shutter_s=0.017, **OV2640)),
    "cif_400x296_45fps_24mm": (400, 296, ppmm(400, 24), 45, dict(rolling_shutter_s=0.017, **OV2640)),
    "cif_400x296_30fps_16mm": (400, 296, ppmm(400, 16), 30, dict(rolling_shutter_s=0.017, **OV2640)),
    "vga_640x480_20fps_24mm": (640, 480, ppmm(640, 24), 20, dict(rolling_shutter_s=0.033, **OV2640)),
    "vga_640x480_30fps_24mm": (640, 480, ppmm(640, 24), 30, dict(rolling_shutter_s=0.033, **OV2640)),
}

# measurement -> (truth key or function, kind) ; kind 'abs' = absolute error, 'rel' = relative error
def _truth(name: str, tr: dict, duration_s: float):
    return {
        "antisaccade_error_rate": tr["anti_error_rate"],
        "antisaccade_latency_median": tr["anti_latency_median_ms"],
        "saccade_latency_median": tr["latency_median_ms"],
        "saccade_gain_median": tr["saccade_gain"],
        "saccade_peak_velocity_median": tr["peak_velocity_median_deg_s"],
        "pursuit_velocity_gain": tr["pursuit_gain"],
        "pupil_diameter_median": tr["pupil_mm_median"],
        "plr_latency": tr["plr_latency_ms"],
        "plr_constriction_amplitude": tr["plr_amplitude_mm"] / tr["pupil_mm_median"],
        "blink_rate": tr["n_blinks"] / (duration_s / 60),
    }.get(name)


def run_one(args) -> dict:
    name, seed, method = args
    from .. import calibration, features
    from .render import EyeCamera
    from .simulate import simulate_ir
    w, h, pp, fps, kw = CONDITIONS[name]
    cam = EyeCamera(width=w, height=h, px_per_mm=pp, eye_cx=w / 2, eye_cy=h * 128 / 240)
    t0 = time.time()
    rec, stim, truth = simulate_ir(fps=fps, seed=seed, camera=cam, protocol="eye_v4", method=method,
                                   anti_error_rate=0.34, **kw)
    calibration.apply(rec, calibration.fit(rec, stim))
    ms = {m["name"]: m for m in features.compute(rec, stim)[0]}
    dur = float(rec["t"][-1])
    row = {"condition": name, "seed": seed, "fps": fps, "px_per_mm": round(pp, 2),
           "pupil_px": round(truth["pupil_px_median"], 1), "seconds": round(time.time() - t0),
           "pupil_found_fraction": ms.get("pupil_found_fraction", {}).get("value"), "metrics": {}}
    for n in ("antisaccade_error_rate", "antisaccade_latency_median", "saccade_latency_median", "saccade_gain_median",
              "saccade_peak_velocity_median", "pursuit_velocity_gain", "pupil_diameter_median", "plr_latency",
              "plr_constriction_amplitude", "blink_rate"):
        m, tv = ms.get(n), _truth(n, truth, dur)
        row["metrics"][n] = {"measured": None if m is None else m["value"], "truth": tv,
                             "confidence": None if m is None else m["confidence"],
                             "flags": None if m is None else m["quality_flags"]}
    return row


def summarise(rows: list[dict]) -> dict:
    out = {}
    for name in CONDITIONS:
        rs = [r for r in rows if r["condition"] == name]
        if not rs:
            continue
        s = {"pupil_px": rs[0]["pupil_px"], "px_per_mm": rs[0]["px_per_mm"], "fps": rs[0]["fps"],
             "pupil_found_fraction": float(np.mean([r["pupil_found_fraction"] or 0 for r in rs]))}
        for n in rs[0]["metrics"]:
            errs = []
            for r in rs:
                mm = r["metrics"][n]
                if mm["measured"] is None or mm["truth"] is None:
                    continue
                e = mm["measured"] - mm["truth"]
                errs.append(e if n in ("antisaccade_error_rate", "saccade_gain_median", "pursuit_velocity_gain",
                                       "plr_constriction_amplitude") or n.endswith(("latency_median", "latency"))
                            else e / mm["truth"])
            s[n] = {"mean_error": float(np.mean(errs)) if errs else None,
                    "error_kind": "relative" if n in ("pupil_diameter_median", "blink_rate",
                                                      "saccade_peak_velocity_median") else "absolute",
                    "n_ok": len(errs), "n_runs": len(rs)}
        out[name] = s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--method", default="classic", choices=["classic", "hybrid", "fast"])
    ap.add_argument("--only", nargs="*", help="condition names (default: all)")
    ap.add_argument("--out", default="results/hardware_study.json")
    a = ap.parse_args(argv)
    jobs = [(c, s, a.method) for c in (a.only or CONDITIONS) for s in range(1, a.seeds + 1)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_one, jobs):
            rows.append(r)
            ae = r["metrics"]["antisaccade_error_rate"]
            print(f"{r['condition']:26s} seed {r['seed']}  pupil {r['pupil_px']:5.1f}px  found {r['pupil_found_fraction']}  "
                  f"anti-err {ae['measured']} (truth {ae['truth']:.2f})  {r['seconds']}s", flush=True)
    res = {"method": a.method, "runs": rows, "summary": summarise(rows)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res["summary"], indent=1, default=float))


if __name__ == "__main__":
    main()
