from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def macro_auc_roc(labels: np.ndarray, probs: np.ndarray, num_classes: int = 5) -> float | None:
    present = np.unique(labels)
    if present.size < 2:
        return None
    try:
        auc = roc_auc_score(
            labels,
            probs,
            multi_class="ovr",
            average="macro",
            labels=list(range(num_classes)),
        )
    except ValueError:
        return None
    return None if not np.isfinite(auc) else float(auc)


def expected_calibration_error(
    labels: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
    preds: np.ndarray | None = None,
) -> tuple[float, float, list[dict]]:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1) if preds is None else preds
    accuracies = predictions == labels
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins = []

    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > low) & (confidences <= high)
        if not np.any(mask):
            bins.append({"low": float(low), "high": float(high), "count": 0, "accuracy": 0.0, "confidence": 0.0})
            continue
        bin_acc = float(accuracies[mask].mean())
        bin_conf = float(confidences[mask].mean())
        gap = abs(bin_acc - bin_conf)
        weight = float(mask.mean())
        ece += weight * gap
        mce = max(mce, gap)
        bins.append(
            {
                "low": float(low),
                "high": float(high),
                "count": int(mask.sum()),
                "accuracy": bin_acc,
                "confidence": bin_conf,
            }
        )
    return float(ece), float(mce), bins


def brier_score(labels: np.ndarray, probs: np.ndarray, num_classes: int = 5) -> float:
    one_hot = np.eye(num_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def hazardous_error_analysis(labels: np.ndarray, preds: np.ndarray) -> dict:
    distance = np.abs(labels - preds)
    severe_mask = distance >= 3
    opposite_mask = ((labels == 0) & (preds >= 3)) | ((labels >= 3) & (preds == 0))
    return {
        "mean_ordinal_error": float(distance.mean()),
        "large_error_count_abs_ge_3": int(severe_mask.sum()),
        "large_error_rate_abs_ge_3": float(severe_mask.mean()),
        "opposite_extreme_error_count": int(opposite_mask.sum()),
        "opposite_extreme_error_rate": float(opposite_mask.mean()),
    }


def classification_metrics(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15, preds: np.ndarray | None = None) -> dict:
    preds = probs.argmax(axis=1) if preds is None else preds
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        preds,
        labels=[0, 1, 2, 3, 4],
        zero_division=0,
    )
    # Calibration reflects the confidence (max probability), which corresponds to
    # the argmax class. Always measure ECE against the argmax prediction so that
    # threshold-decoded predictions do not corrupt the calibration numbers.
    ece, mce, bins = expected_calibration_error(labels, probs, n_bins=n_bins, preds=None)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "macro_auc_roc": macro_auc_roc(labels, probs, num_classes=probs.shape[1]),
        "quadratic_weighted_kappa": float(cohen_kappa_score(labels, preds, weights="quadratic")),
        "ece": ece,
        "mce": mce,
        "brier_score": brier_score(labels, probs),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1, 2, 3, 4]).tolist(),
        "per_class": {
            str(i): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(5)
        },
        "hazardous_errors": hazardous_error_analysis(labels, preds),
        "reliability_bins": bins,
    }
