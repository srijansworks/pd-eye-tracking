"""Does the PADS wrist model still work on data that looks like OUR band? Simulation on real patients.

    python -m pdml.device_study --data ../data/pads [--out results/device_study.json]

The deployed model is trained on Apple Watch data (PADS) and applied to the M5StickS3. This study keeps
that split: in every cross-validation fold the model is TRAINED on clean PADS people and TESTED on held-out
people whose recordings were turned into "M5StickS3-like" data. The drop in AUC is the expected cost of the
hardware difference; a fix that wins the AUC back belongs in the pipeline.

Differences simulated (assumptions, from datasheets / typical values, not measured on our stick):
  gravity   PADS accel is gravity-free ('user acceleration'); our raw accel includes 1 g whose direction
            follows the wrist's rotation (integrated from the real PADS gyro, random starting orientation)
  noise     white noise on top of the Apple Watch's own: accel 1 mg (about the BMI270-class datasheet at 100 Hz)
            or 2 mg rms, gyro 0.1 / 0.2 deg/s rms, plus a fixed 0.5 deg/s gyro bias per axis
  wifi      5% of 10-sample packets lost, +-1 ms timestamps, then the real wrist_batch resampling
  strap     a loose velcro strap: 2nd-order resonance at 20 Hz, Q 2
The fix tested: wrist_features.remove_gravity (complementary filter) on the band data before features.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .model import make_model
from .pads import FS, GROUP_OF, TASK_GROUPS, aggregate, find_root, load_patients, load_signal, pick_wrist
from .wrist_batch import resample
from .wrist_features import remove_gravity, wrist_features

CONDITIONS = {
    "clean": dict(),
    "gravity": dict(gravity=True),
    "gravity+fix": dict(gravity=True, fix=True),
    "noise_1mg": dict(noise=0.001),              # about the BMI270-class datasheet noise at 100 Hz
    "noise_2mg": dict(noise=0.002),              # 2x datasheet
    "wifi+strap": dict(wifi=True, strap=True),
    "realistic": dict(gravity=True, noise=0.002, wifi=True, strap=True),
    "realistic+fix": dict(gravity=True, noise=0.002, wifi=True, strap=True, fix=True),
}


def add_gravity(gyro: np.ndarray, rng) -> np.ndarray:
    """(N,T,3) gyro rad/s -> (N,T,3) gravity as the sensor would read it (+1 g 'up' in the sensor frame).
    Exact rotation per step (Rodrigues), from a random starting orientation."""
    n, T, _ = gyro.shape
    u = rng.normal(size=(n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    out = np.empty_like(gyro)
    for t in range(T):
        out[:, t] = u
        w = -gyro[:, t] / FS                           # world vector turns opposite to the sensor
        th = np.linalg.norm(w, axis=1, keepdims=True)
        k = w / np.maximum(th, 1e-12)
        u = u * np.cos(th) + np.cross(k, u) * np.sin(th) + k * np.sum(k * u, axis=1, keepdims=True) * (1 - np.cos(th))
    return out


def strap_filter(x: np.ndarray) -> np.ndarray:
    w0, q = 2 * np.pi * 20.0, 2.0
    b, a = signal.bilinear([w0 ** 2], [1, w0 / q, w0 ** 2], fs=FS)
    return signal.lfilter(b, a, x, axis=-2)


def band_like(acc: np.ndarray, gyro: np.ndarray, cond: dict, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stack of PADS recordings (N,T,3) -> list of (acc g, gyro rad/s) as our pipeline would produce them."""
    acc, gyro = acc.copy(), gyro.copy()
    if cond.get("gravity"):
        acc = acc + add_gravity(gyro, rng)
    if cond.get("strap"):
        acc, gyro = strap_filter(acc), strap_filter(gyro)
    if cond.get("noise"):
        r = cond["noise"] / 0.002                  # gyro noise scales with the accel setting
        acc = acc + rng.normal(0, cond["noise"], acc.shape)
        gyro = gyro + rng.normal(0, np.deg2rad(0.2 * r), gyro.shape) + rng.normal(0, np.deg2rad(0.5), (len(gyro), 1, 3))
    out = []
    for i in range(len(acc)):
        a, g = acc[i], gyro[i]
        if cond.get("wifi"):
            T = len(a)
            seq = np.arange(T)
            keep = np.repeat(rng.random(int(np.ceil(T / 10))) > 0.05, 10)[:T]
            dev = np.round(seq * 10.0 + rng.uniform(-1, 1, T))
            s = np.column_stack([seq, dev, a, np.rad2deg(g)])[keep]
            _, a, g = resample(s)                        # the real wrist_batch step (deg/s -> rad/s inside)
        out.append((a, g))
    if cond.get("fix"):
        out = [(remove_gravity(a, g, FS), g) for a, g in out]
    return out


def load_task(root: Path, pids: list[str], task: str):
    """-> {wrist: (pids, acc[N,T,3], gyro[N,T,3])} for one PADS task (all recordings of a task share a length)."""
    res = {}
    for wrist in ("Left", "Right"):
        ids, A, G = [], [], []
        for pid in pids:
            f = root / "movement" / "timeseries" / f"{pid}_{task}_{wrist}Wrist.txt"
            if not f.exists():
                continue
            a, g = load_signal(f)
            if len(a) < 256:
                continue
            ids.append(pid); A.append(a); G.append(g)
        if ids:
            T = min(len(a) for a in A)
            res[wrist] = (ids, np.stack([a[:T] for a in A]), np.stack([g[:T] for g in G]))
    return res


def build(root: Path, pids: list[str], seed: int = 0) -> dict[str, dict[str, dict]]:
    """-> per[condition][pid][(group, wrist, feature)] = list of values."""
    per = {c: defaultdict(lambda: defaultdict(list)) for c in CONDITIONS}
    tasks = [t for ts in TASK_GROUPS.values() for t in ts]
    for ti, task in enumerate(tasks):
        t0 = time.time()
        for wrist, (ids, A, G) in load_task(root, pids, task).items():
            for ci, (cname, cond) in enumerate(CONDITIONS.items()):
                rng = np.random.default_rng([seed, ti, ci, wrist == "Left"])
                for pid, (a, g) in zip(ids, band_like(A, G, cond, rng)):
                    for k, v in wrist_features(a, g, FS).items():
                        per[cname][pid][(GROUP_OF[task], wrist, k)].append(v)
        print(f"  {task:12s} done in {time.time() - t0:.0f}s", flush=True)
    return per


def shift_cv(X_train: np.ndarray, X_test: np.ndarray, y: np.ndarray, kind: str, repeats: int, seed: int = 0):
    """Train on clean rows, score the SAME held-out people's degraded rows."""
    ps, cnt = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X_train, y):
        m = make_model(kind).fit(X_train[tr], y[tr])
        ps[te] += m.predict_proba(X_test[te])[:, 1]; cnt[te] += 1
    p = ps / cnt
    rng = np.random.default_rng(seed)
    boots = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(500))
             if len(set(y[i])) == 2]
    return float(roc_auc_score(y, p)), (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/device_study.json")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rebuild", action="store_true", help="recompute features even if the cache exists")
    a = ap.parse_args(argv)
    root = find_root(a.data)
    pats = load_patients(root)
    pids = [p for p in sorted(pats) if pats[p]["condition"] in ("Parkinson's", "Healthy")][: a.limit]
    print(f"{len(pids)} people (PD vs healthy), {len(CONDITIONS)} conditions")
    cache = Path(a.out).with_suffix(".features.pkl")
    if cache.exists() and not a.rebuild:
        import pickle
        per = pickle.loads(cache.read_bytes())       # our own cache file from a previous run
    else:
        import pickle
        per = build(root, pids)
        cache.write_bytes(pickle.dumps({c: {p: dict(v) for p, v in d.items()} for c, d in per.items()}))
    y_all = {p: int(pats[p]["condition"] == "Parkinson's") for p in pids}
    results = {"conditions": {c: CONDITIONS[c] for c in CONDITIONS}, "models": {}}
    for mode, kind, reps in (("both", "logreg", 5), ("single", "hgb", 2)):
        rows = {}
        for c in CONDITIONS:
            feats = {}
            for p in pids:
                d = per[c][p]
                if mode == "single":
                    w = pick_wrist(p, "random")
                    d = {key: v for key, v in d.items() if key[1] == w}
                if d:
                    feats[p] = aggregate(d, single=mode == "single")
            rows[c] = feats
        ids = [p for p in pids if all(p in rows[c] for c in CONDITIONS)]
        names = sorted(set().union(*(rows["clean"][p] for p in ids)))
        X = {c: np.array([[rows[c][p].get(n, np.nan) for n in names] for p in ids]) for c in CONDITIONS}
        y = np.array([y_all[p] for p in ids])
        results["models"][mode] = {"kind": kind, "n": len(ids), "n_pd": int(y.sum()), "auc": {}}
        p_clean = None
        for c in CONDITIONS:
            auc, ci, p = shift_cv(X["clean"], X[c], y, kind, reps)
            p_clean = p if c == "clean" else p_clean
            # AUC only checks RANKING. A person's report shows a probability, so also check how far each
            # person's probability moves and how many land on the wrong side of 0.5.
            row = {"auc": auc, "ci": ci,
                   "balanced_accuracy_at_0_5": float(0.5 * ((p[y == 1] >= 0.5).mean() + (p[y == 0] < 0.5).mean())),
                   "mean_p_pd": float(p[y == 1].mean()), "mean_p_healthy": float(p[y == 0].mean()),
                   "median_abs_change_vs_clean": float(np.median(np.abs(p - p_clean))),
                   "flipped_vs_clean": float(np.mean((p >= 0.5) != (p_clean >= 0.5)))}
            results["models"][mode]["auc"][c] = row
            print(f"{mode:6s} {kind:6s} clean -> {c:14s} AUC {auc:.3f} [{ci[0]:.3f}-{ci[1]:.3f}]  bal.acc {row['balanced_accuracy_at_0_5']:.3f}  "
                  f"mean p PD {row['mean_p_pd']:.2f} healthy {row['mean_p_healthy']:.2f}  "
                  f"|dp| {row['median_abs_change_vs_clean']:.3f}  flipped {row['flipped_vs_clean']:.1%}", flush=True)
        # which features moved most under 'realistic' (median shift in clean-SD units)
        sd = np.nanstd(X["clean"], axis=0) + 1e-12
        for c in ("realistic", "realistic+fix"):
            shift = np.nanmedian((X[c] - X["clean"]) / sd, axis=0)
            top = np.argsort(-np.abs(np.nan_to_num(shift)))[:8]
            results["models"][mode][f"most_shifted_{c}"] = [(names[i], float(shift[i])) for i in top]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print("saved", a.out)


if __name__ == "__main__":
    main()
