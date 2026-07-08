from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score


def probability_to_score(probs: np.ndarray) -> np.ndarray:
    classes = np.arange(probs.shape[1], dtype=np.float32)
    return probs @ classes


def apply_thresholds(scores: np.ndarray, thresholds: list[float] | np.ndarray) -> np.ndarray:
    return np.digitize(scores, np.asarray(thresholds, dtype=np.float32)).astype(np.int64)


def optimize_qwk_thresholds(labels: np.ndarray, probs: np.ndarray, rounds: int = 6, step: float = 0.05) -> list[float]:
    scores = probability_to_score(probs)
    thresholds = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    best_qwk = cohen_kappa_score(labels, apply_thresholds(scores, thresholds), weights="quadratic")

    for _ in range(rounds):
        improved = False
        for idx in range(len(thresholds)):
            candidates = np.arange(thresholds[idx] - 0.5, thresholds[idx] + 0.5001, step)
            best_local = thresholds[idx]
            for candidate in candidates:
                trial = thresholds.copy()
                trial[idx] = candidate
                if trial[0] < 0.0 or trial[-1] > 4.0 or np.any(np.diff(trial) <= 0):
                    continue
                qwk = cohen_kappa_score(labels, apply_thresholds(scores, trial), weights="quadratic")
                if qwk > best_qwk:
                    best_qwk = qwk
                    best_local = candidate
                    improved = True
            thresholds[idx] = best_local
        if not improved:
            break
        step = max(step / 2.0, 0.005)
    return [float(x) for x in thresholds]


def save_thresholds(path: str | Path, thresholds: list[float], source: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"thresholds": thresholds, "source": source}, indent=2), encoding="utf-8")


def load_thresholds(path: str | Path) -> list[float]:
    return [float(x) for x in json.loads(Path(path).read_text(encoding="utf-8"))["thresholds"]]
