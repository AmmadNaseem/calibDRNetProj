"""Print the evaluation results summary to the console.

Usage:
    python scripts/show_results.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config

VARIANTS = [
    ("CE (calibrated)", "ce_test_calibrated"),
    ("CE (thresholded)", "ce_test_calibrated_thresholded"),
    ("CORAL (calibrated)", "coral_test_calibrated"),
    ("CORAL (thresholded)", "coral_test_calibrated_thresholded"),
]
CLASS_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]


def referable_stats(metrics: dict) -> tuple[float, float]:
    cm = np.array(metrics["confusion_matrix"])
    sens = cm[2:, 2:].sum() / max(cm[2:, :].sum(), 1)
    spec = cm[:2, :2].sum() / max(cm[:2, :].sum(), 1)
    return float(sens), float(spec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    reports_dir = Path(cfg["paths"]["output_dir"]) / "reports"

    header = f"{'Model':<22}{'Acc':>8}{'QWK':>8}{'MacroF1':>9}{'AUC':>8}{'ECE':>8}{'Brier':>8}{'RefSens':>9}{'RefSpec':>9}"
    print(header)
    print("-" * len(header))
    loaded: dict[str, dict] = {}
    for label, name in VARIANTS:
        path = reports_dir / f"{name}_metrics.json"
        if not path.exists():
            print(f"{label:<22}{'(missing)':>8}")
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        loaded[label] = m
        sens, spec = referable_stats(m)
        print(
            f"{label:<22}"
            f"{m['accuracy']:>8.4f}"
            f"{m['quadratic_weighted_kappa']:>8.4f}"
            f"{m['macro_f1']:>9.4f}"
            f"{m['macro_auc_roc']:>8.4f}"
            f"{m['ece']:>8.4f}"
            f"{m['brier_score']:>8.4f}"
            f"{sens:>9.4f}"
            f"{spec:>9.4f}"
        )

    coral = loaded.get("CORAL (thresholded)")
    if coral:
        print("\nPer-grade results — CORAL (thresholded):")
        print(f"{'Grade':<18}{'Precision':>10}{'Recall':>8}{'F1':>8}{'Support':>9}")
        for i, cname in enumerate(CLASS_NAMES):
            s = coral["per_class"][str(i)]
            print(f"{cname:<18}{s['precision']:>10.3f}{s['recall']:>8.3f}{s['f1']:>8.3f}{int(s['support']):>9}")
        haz = coral.get("hazardous_errors", {})
        print(f"\nHazardous errors: mean ordinal error={haz.get('mean_ordinal_error', 0):.3f}, "
              f"|err|>=3 count={haz.get('large_error_count_abs_ge_3', 0)}, "
              f"opposite-extreme={haz.get('opposite_extreme_error_count', 0)}")

    # CRAD novel blocks: risk-aware decisions + referral safety gate.
    for mode, label in [("coral", "CORAL"), ("ce", "CE")]:
        path = reports_dir / f"{mode}_clinical_safety_metrics.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        ra, gate = r["risk_aware"], r["safety_gate"]
        print(f"\nCRAD ({label}): risk-aware acc={ra['accuracy']:.4f} qwk={ra['quadratic_weighted_kappa']:.4f} "
              f"f1={ra['macro_f1']:.4f} refSens={ra['referable_sensitivity']:.4f} refSpec={ra['referable_specificity']:.4f}")
        acc = gate.get("accepted_accuracy")
        sens = gate.get("accepted_referable_sensitivity")
        print(f"  Safety gate: coverage={gate['coverage']:.3f}, accepted acc={acc:.4f}, "
              f"accepted refSens={sens if sens is None else f'{sens:.4f}'}")
    print("\nReferable DR = grade >= Moderate NPDR. Benchmark: sens >= 0.85, spec >= 0.825.")


if __name__ == "__main__":
    main()
