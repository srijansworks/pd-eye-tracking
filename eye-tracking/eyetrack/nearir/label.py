"""Click the pupil centre on frames of your own eye video, to fine-tune the pupil network.

Writes LPW-format labels (<video>.txt next to <video>, one 'x y' per frame; '0 0' = not
labelled / pupil not visible), so `nn_data` and `eval_lpw` read your data unchanged.

    python -m eyetrack.nearir.label data/own/p1/eye01.avi --step 10

Keys: LEFT CLICK = pupil centre here (and go to the next frame), B = blink / pupil hidden,
N = skip, P = back, Q or ESC = save and quit. Re-running resumes from the saved labels.
Lay out one folder per person (data/own/p1, data/own/p2, ...) so train/test split by person.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .eval_lpw import load_labels


def save_labels(path: Path, labels: np.ndarray) -> None:
    path.write_text("".join(f"{x:.2f} {y:.2f}\n" for x, y in labels))


def run(video: Path, step: int = 10, zoom: float = 2.0) -> Path:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        raise SystemExit(f"Could not read frames from {video}")
    out = video.with_suffix(".txt")
    labels = np.zeros((n, 2))
    if out.exists():
        old = load_labels(out)[:n]
        labels[:len(old)] = old
    todo = list(range(0, n, step))
    k = next((j for j, i in enumerate(todo) if not labels[i].any()), len(todo))
    click: list[tuple[float, float]] = []
    win = "label pupil: click centre | B blink | N skip | P back | Q quit"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: click.append((x / zoom, y / zoom)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    while 0 <= k < len(todo):
        i = todo[k]
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        img = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        if labels[i].any():
            cv2.drawMarker(img, (int(labels[i, 0] * zoom), int(labels[i, 1] * zoom)), (0, 255, 0), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(img, f"frame {i}/{n - 1}  ({k + 1}/{len(todo)})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, img)
        click.clear()
        while True:
            key = cv2.waitKey(20) & 0xFF
            if click:
                labels[i] = click[-1]; k += 1; break
            if key in (ord("b"), ord("B")):
                labels[i] = 0; k += 1; break
            if key in (ord("n"), ord("N")):
                k += 1; break
            if key in (ord("p"), ord("P")):
                k = max(0, k - 1); break
            if key in (ord("q"), ord("Q"), 27):
                k = -1; break
        save_labels(out, labels)   # save after every frame so a crash loses nothing
    cap.release()
    cv2.destroyAllWindows()
    print(f"{int((labels > 0).all(axis=1).sum())} labelled frames -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--step", type=int, default=10, help="label every Nth frame (neighbouring frames look alike)")
    ap.add_argument("--zoom", type=float, default=2.0)
    a = ap.parse_args()
    run(a.video, a.step, a.zoom)
