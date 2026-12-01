"""Wrist model: train on PADS once, then score our own band's recordings. RESEARCH ONLY.

    python -m pdml.wrist_model train --data ../data/pads            # writes models/wrist_single.pkl + wrist_both.pkl
    python -m pdml.wrist_model predict recordings/visit01/wrist      # after pdml.wrist_protocol

Two models, both Parkinson's vs healthy, picked by cross-validation (results/pads_wrist*.json):
  single  one band on either wrist   gradient boosting, CV AUC 0.85 [0.81-0.89]
  both    a band on each wrist       logistic regression, CV AUC 0.88 [0.84-0.92]
`predict` uses 'both' when the recording has a left AND a right band, otherwise 'single'.

Our band's features go through the SAME code as PADS (wrist_features -> pads.aggregate), cut into the
same tasks by pdml.wrist_protocol. Tasks that weren't recorded are filled with the training median by
the model pipeline, so a short protocol still scores, but with less information (see feature_coverage).

Caveats: trained on Apple Watch data from one clinic; a velcro-strapped M5StickS3 is a different sensor,
so the probability is NOT calibrated for our device. Model files inherit PADS' CC BY-NC-SA 4.0 licence.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from .model import make_model
from .pads import GROUP_OF, aggregate, build_table
from .wrist_batch import segments

MODELS = Path(__file__).resolve().parents[1] / "models"
Z_MAX = 5.0          # SDs from the PADS training mean before a feature counts as out of range (see predict)
MAX_OUT_OF_RANGE = 0.05   # more than this fraction out of range: recording unlike PADS, don't use its probability
CHOICE = {"single": ("random", "hgb", "results/pads_wrist_single.json", "wrist_hgb"),
          "both": ("both", "logreg", "results/pads_wrist.json", "wrist_logreg")}
DISCLAIMER = ("Research prototype. Trained on PADS (Apple Watch); not calibrated for our band; not a diagnosis.")


def train(data_dir: str, out_dir: Path = MODELS, limit: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for mode, (wrists, kind, res_file, res_key) in CHOICE.items():
        X, names, meta = build_table(data_dir, limit, wrists)
        cond = np.array([m["condition"] for m in meta])
        keep = (cond == "Parkinson's") | (cond == "Healthy")
        y = (cond[keep] == "Parkinson's").astype(int)
        model = make_model(kind).fit(X[keep], y)
        res = Path(__file__).resolve().parents[1] / res_file
        cv = (json.loads(res.read_text())["comparisons"]["PD_vs_healthy"].get(res_key) if res.exists() else None)
        art = {"model": model, "feature_names": names, "mode": mode, "kind": kind, "target": "PD_vs_healthy",
               "n_train": int(keep.sum()), "n_pd": int(y.sum()), "cv": cv,
               "trained_on": "PADS 1.0.0 (Varghese et al. 2024), CC BY-NC-SA 4.0"}
        path = out_dir / f"wrist_{mode}.pkl"
        with open(path, "wb") as f:
            pickle.dump(art, f)
        saved[mode] = str(path)
        print(f"{mode}: {kind} on {art['n_train']} people ({art['n_pd']} PD), {len(names)} features -> {path}")
    return saved


def recording_features(rec_dir: Path) -> tuple[dict[str, float], str, list[str]]:
    """-> (model features, 'single'|'both', task groups found). Same pipeline as PADS."""
    per = defaultdict(list)
    wrists, groups = set(), set()
    for g in segments(Path(rec_dir)):
        group = GROUP_OF.get(g.get("pads_task") or "")
        if not g["features"] or group is None:
            continue
        side = "Left" if g["wrist"].lower().startswith("l") else "Right"
        wrists.add(side); groups.add(group)
        for k, v in g["features"].items():
            per[(group, side, k)].append(v)
    if not per:
        raise SystemExit("No PADS tasks found: record with `python -m pdml.wrist_protocol` first.")
    mode = "both" if wrists == {"Left", "Right"} else "single"
    return aggregate(per, single=mode == "single"), mode, sorted(groups)


def predict(rec_dir: Path, models_dir: Path = MODELS) -> dict:
    feats, mode, groups = recording_features(rec_dir)
    path = models_dir / f"wrist_{mode}.pkl"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `python -m pdml.wrist_model train --data ../data/pads` first.")
    with open(path, "rb") as f:      # our own file, written by train(); never load model files from others
        art = pickle.load(f)
    names = art["feature_names"]
    x = np.array([[feats.get(n, np.nan) for n in names]], float)
    coverage = float(np.isfinite(x).mean())
    # A linear model extrapolates without limit: a feature far outside PADS (a bug, a loose band, a sensor
    # PADS never saw) can push p to 1e-50. Clip to Z_MAX SD of the training people and say which ones.
    # Trees (hgb) can't extrapolate, so the single-wrist model needs no clip.
    out_of_range = []
    sc = art["model"].named_steps.get("standardscaler")
    if sc is not None:
        z = (x[0] - sc.mean_) / sc.scale_
        far = np.isfinite(z) & (np.abs(z) > Z_MAX)
        out_of_range = [names[i] for i in np.flatnonzero(far)]
        x[0, far] = sc.mean_[far] + np.sign(z[far]) * Z_MAX * sc.scale_[far]
    # Clipping tames one or two wild features (9.6% of PADS people have any, median 3 of 310). Dozens out of
    # range means the recording itself is unlike PADS (wrong task, loose band, bug): any probability is noise.
    out_frac = len(out_of_range) / len(names)
    p = float(art["model"].predict_proba(x)[0, 1])
    return {"probability": p, "model": f"wrist_{mode}", "kind": art["kind"], "target": art["target"],
            "feature_coverage": round(coverage, 3), "task_groups": groups, "out_of_range_features": out_of_range,
            "out_of_range_fraction": round(out_frac, 3), "usable": out_frac <= MAX_OUT_OF_RANGE,
            "missing_groups": sorted(set(GROUP_OF.values()) - set(groups)),
            "cv_auc_on_pads": (art.get("cv") or {}).get("auc"), "research_only": True, "disclaimer": DISCLAIMER}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--limit", type=int)
    t.add_argument("--out", type=Path, default=MODELS)
    p = sub.add_parser("predict"); p.add_argument("dir", type=Path); p.add_argument("--models", type=Path, default=MODELS)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.data, a.out, a.limit)
    else:
        print(json.dumps(predict(a.dir, a.models), indent=2))


if __name__ == "__main__":
    main()
