"""CRAD: Clinical Risk-Aware Decision layer + selective referral safety gate.

Novel block 1 — Risk-aware decisions:
    Instead of argmax (which treats all mistakes equally), predictions minimise
    *expected clinical cost*. The cost matrix is ordinal (squared grade
    distance) and asymmetric: under-grading (calling a sick eye healthier than
    it is) is penalised ``under_factor`` times more than over-grading, because a
    missed referable case can mean untreated vision loss while an unnecessary
    referral only costs a clinic visit.

Novel block 2 — Selective referral safety gate:
    Cases the model is not sure about are not silently predicted; they are
    flagged "refer to human grader". A case is referred when the calibrated
    confidence is below a threshold chosen on the validation set to meet a
    target accuracy on accepted cases, or when the DIST-ENS feature distance
    marks it out-of-distribution. The system then reports accuracy/sensitivity
    on the accepted cases together with the achieved coverage.
"""

from __future__ import annotations

import numpy as np


def clinical_cost_matrix(num_classes: int = 5, under_factor: float = 3.0) -> np.ndarray:
    """C[true, pred]: cost of predicting ``pred`` when the truth is ``true``.

    Squared ordinal distance, with under-grading scaled by ``under_factor``.
    """
    cost = np.zeros((num_classes, num_classes), dtype=np.float64)
    for true in range(num_classes):
        for pred in range(num_classes):
            base = float((true - pred) ** 2)
            cost[true, pred] = base * under_factor if pred < true else base
    return cost


def risk_aware_predictions(probs: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Choose the grade with minimum expected clinical cost per sample."""
    # expected_cost[n, k] = sum_j probs[n, j] * cost[j, k]
    expected_cost = probs @ cost
    return expected_cost.argmin(axis=1)


def fit_under_factor(
    probs_val: np.ndarray,
    labels_val: np.ndarray,
    candidates: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0),
    min_referable_sensitivity: float = 0.95,
) -> float:
    """Pick the smallest under-grading penalty that reaches the target
    referable-DR sensitivity on validation, breaking ties by accuracy."""
    num_classes = probs_val.shape[1]
    best_factor = candidates[0]
    best_key = (-1.0, -1.0)  # (meets target, accuracy)
    for factor in candidates:
        preds = risk_aware_predictions(probs_val, clinical_cost_matrix(num_classes, factor))
        referable = labels_val >= 2
        sens = (preds[referable] >= 2).mean() if referable.any() else 1.0
        acc = (preds == labels_val).mean()
        key = (1.0 if sens >= min_referable_sensitivity else 0.0, acc)
        if key > best_key:
            best_key = key
            best_factor = factor
    return float(best_factor)


def fit_referral_threshold(
    confidences_val: np.ndarray,
    correct_val: np.ndarray,
    target_accuracy: float = 0.90,
    max_referral_rate: float = 0.30,
) -> float:
    """Choose the smallest confidence threshold whose accepted-case accuracy on
    validation reaches ``target_accuracy`` without referring more than
    ``max_referral_rate`` of cases. Returns 0.0 if no threshold qualifies."""
    best = 0.0
    for tau in np.arange(0.0, 1.0, 0.01):
        accepted = confidences_val >= tau
        coverage = accepted.mean()
        if coverage < 1.0 - max_referral_rate:
            break
        acc = correct_val[accepted].mean() if accepted.any() else 0.0
        if acc >= target_accuracy:
            best = float(tau)
            break
    return best


def apply_safety_gate(
    confidences: np.ndarray,
    threshold: float,
    ood_flags: np.ndarray | None = None,
) -> np.ndarray:
    """Boolean mask of cases the system ACCEPTS (True) vs refers to a human."""
    accepted = confidences >= threshold
    if ood_flags is not None:
        accepted = accepted & ~ood_flags.astype(bool)
    return accepted


def gate_report(
    labels: np.ndarray,
    preds: np.ndarray,
    accepted: np.ndarray,
) -> dict:
    """Summary of performance on accepted cases and safety of referred cases."""
    accepted = accepted.astype(bool)
    coverage = float(accepted.mean())
    result: dict = {"coverage": coverage, "referral_rate": float(1.0 - coverage)}
    if accepted.any():
        acc_labels, acc_preds = labels[accepted], preds[accepted]
        referable = acc_labels >= 2
        result["accepted_accuracy"] = float((acc_preds == acc_labels).mean())
        result["accepted_referable_sensitivity"] = (
            float((acc_preds[referable] >= 2).mean()) if referable.any() else None
        )
        non_referable = ~referable
        result["accepted_referable_specificity"] = (
            float((acc_preds[non_referable] < 2).mean()) if non_referable.any() else None
        )
    if (~accepted).any():
        # Errors that the gate successfully caught and sent to a human instead.
        ref_labels, ref_preds = labels[~accepted], preds[~accepted]
        result["referred_case_error_rate"] = float((ref_preds != ref_labels).mean())
    return result
