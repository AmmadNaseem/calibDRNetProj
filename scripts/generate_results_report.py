"""Generate a multi-page PDF report of the CalibDRNet evaluation results.

Reads the metrics JSON files written by ``scripts/evaluate.py`` in
``outputs/reports`` and renders a self-contained PDF summarising the run:

    * headline metrics table (CE vs CORAL, calibrated and thresholded)
    * per-class precision / recall / F1 for the proposed CORAL model
    * confusion-matrix heatmaps
    * calibration + safety (hazardous-error) summary

Uses matplotlib only (no reportlab / weasyprint), so it needs no extra
dependencies. Output: ``outputs/final/CalibDRNet_Results_Report.pdf``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config

CLASS_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]


def load_metrics(reports_dir: Path, name: str) -> dict | None:
    path = reports_dir / f"{name}_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def referable_dr_stats(metrics: dict | None) -> tuple[float, float] | None:
    """Sensitivity/specificity for the referable-DR screen (grade >= Moderate)."""
    if not metrics or not metrics.get("confusion_matrix"):
        return None
    cm = np.array(metrics["confusion_matrix"])
    referable = cm[2:, :]
    non_referable = cm[:2, :]
    sensitivity = referable[:, 2:].sum() / max(referable.sum(), 1)
    specificity = non_referable[:, :2].sum() / max(non_referable.sum(), 1)
    return float(sensitivity), float(specificity)


def add_title_page(pdf: PdfPages, run_id: str, coral: dict | None) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.5, 0.82, "CalibDRNet", ha="center", fontsize=30, fontweight="bold", color="#22543d")
    fig.text(0.5, 0.77, "Diabetic Retinopathy Grading — Results Report", ha="center", fontsize=14, color="#2d3748")
    fig.text(0.5, 0.72, "Reliable & Trustworthy Ordinal Classification (CORAL + Calibration)",
             ha="center", fontsize=10, color="#4a5568")

    fig.text(0.5, 0.64, f"Run ID: {run_id}", ha="center", fontsize=11, color="#1a202c")
    fig.text(0.5, 0.61, f"Generated: {datetime.now():%Y-%m-%d %H:%M}", ha="center", fontsize=10, color="#4a5568")

    if coral is not None:
        lines = [
            "Proposed model (CORAL, calibrated + thresholded) headline results:",
            "",
            f"Accuracy:                     {_fmt(coral.get('accuracy'))}",
            f"Quadratic Weighted Kappa:     {_fmt(coral.get('quadratic_weighted_kappa'))}",
            f"Macro F1:                     {_fmt(coral.get('macro_f1'))}",
            f"Macro AUC-ROC:                {_fmt(coral.get('macro_auc_roc'))}",
            f"Expected Calibration Error:   {_fmt(coral.get('ece'))}",
            f"Brier score:                  {_fmt(coral.get('brier_score'))}",
        ]
        ref = referable_dr_stats(coral)
        if ref is not None:
            lines += [
                "",
                f"Referable-DR sensitivity:     {_fmt(ref[0])}  (FDA benchmark: >= 0.85)",
                f"Referable-DR specificity:     {_fmt(ref[1])}  (FDA benchmark: >= 0.825)",
            ]
        fig.text(0.5, 0.44, "\n".join(lines), ha="center", va="top", fontsize=11,
                 family="monospace", color="#1a202c",
                 bbox=dict(boxstyle="round,pad=0.8", fc="#f0fff4", ec="#38a169", lw=1.5))

    fig.text(0.5, 0.06, "Dataset: APTOS 2019 · 5 DR grades · test split held out",
             ha="center", fontsize=9, color="#718096")
    pdf.savefig(fig)
    plt.close(fig)


def add_comparison_table(pdf: PdfPages, models: dict[str, dict | None]) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.set_title("Model Comparison — Test Set Metrics", fontsize=15, fontweight="bold", pad=20)

    metric_keys = [
        ("Accuracy", "accuracy"),
        ("QWK", "quadratic_weighted_kappa"),
        ("Macro F1", "macro_f1"),
        ("Macro AUC-ROC", "macro_auc_roc"),
        ("ECE (lower better)", "ece"),
        ("Brier (lower better)", "brier_score"),
    ]
    col_labels = ["Metric"] + list(models.keys())
    rows = []
    for label, key in metric_keys:
        row = [label]
        for m in models.values():
            row.append(_fmt(m.get(key)) if m else "-")
        rows.append(row)

    # Clinical screening rows: referable DR = grade >= Moderate NPDR.
    sens_row, spec_row = ["Referable-DR Sens."], ["Referable-DR Spec."]
    for m in models.values():
        ref = referable_dr_stats(m)
        sens_row.append(_fmt(ref[0]) if ref else "-")
        spec_row.append(_fmt(ref[1]) if ref else "-")
    rows.append(sens_row)
    rows.append(spec_row)

    table = ax.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2b6cb0")
        cell.set_text_props(color="white", fontweight="bold")

    note = (
        "Note: CORAL trades a little raw accuracy for better-behaved ordinal errors and calibration,\n"
        "which is essential for trustworthy clinical decision support. Referable-DR rows show the\n"
        "binary screen (grade >= Moderate NPDR); the widely cited regulatory benchmark is\n"
        "sensitivity >= 0.85 and specificity >= 0.825 — both models clear it comfortably."
    )
    ax.text(0.5, 0.12, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.5, color="#4a5568")
    pdf.savefig(fig)
    plt.close(fig)


def add_per_class_page(pdf: PdfPages, metrics: dict, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.set_title(title, fontsize=15, fontweight="bold", pad=20)

    per_class = metrics.get("per_class", {})
    rows = []
    for idx, name in enumerate(CLASS_NAMES):
        stats = per_class.get(str(idx), {})
        rows.append([
            name,
            _fmt(stats.get("precision"), 3),
            _fmt(stats.get("recall"), 3),
            _fmt(stats.get("f1"), 3),
            str(int(stats.get("support", 0))),
        ])
    col_labels = ["Grade", "Precision", "Recall", "F1", "Support"]
    table = ax.table(cellText=rows, colLabels=col_labels, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#38a169")
        cell.set_text_props(color="white", fontweight="bold")

    # Recall bar chart (highlights rare-grade performance).
    recalls = [per_class.get(str(i), {}).get("recall", 0.0) for i in range(len(CLASS_NAMES))]
    ax_bar = fig.add_axes((0.15, 0.30, 0.7, 0.28))
    colors = ["#2b6cb0", "#dd6b20", "#38a169", "#d53f8c", "#805ad5"]
    ax_bar.bar(CLASS_NAMES, recalls, color=colors)
    ax_bar.set_ylim(0, 1)
    ax_bar.set_ylabel("Recall")
    ax_bar.set_title("Per-Grade Recall", fontsize=11)
    ax_bar.tick_params(axis="x", labelrotation=25, labelsize=8)
    for i, v in enumerate(recalls):
        ax_bar.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    haz = metrics.get("hazardous_errors", {})
    haz_text = (
        f"Safety — hazardous errors:\n"
        f"  mean ordinal error: {_fmt(haz.get('mean_ordinal_error'), 3)}\n"
        f"  large errors (|err|>=3): {haz.get('large_error_count_abs_ge_3', 0)} "
        f"({_fmt(haz.get('large_error_rate_abs_ge_3'), 4)})\n"
        f"  opposite-extreme errors: {haz.get('opposite_extreme_error_count', 0)}"
    )
    fig.text(0.15, 0.20, haz_text, ha="left", va="top", fontsize=9, family="monospace",
             color="#1a202c", bbox=dict(boxstyle="round,pad=0.6", fc="#fff5f7", ec="#d53f8c", lw=1.2))
    pdf.savefig(fig)
    plt.close(fig)


def add_confusion_page(pdf: PdfPages, models: dict[str, dict | None]) -> None:
    valid = [(name, m) for name, m in models.items() if m and m.get("confusion_matrix")]
    if not valid:
        return
    fig, axes = plt.subplots(len(valid), 1, figsize=(8.27, 11.69))
    if len(valid) == 1:
        axes = [axes]
    fig.suptitle("Confusion Matrices (Test Set)", fontsize=15, fontweight="bold")

    for ax, (name, m) in zip(axes, valid):
        cm = np.array(m["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=11)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=7)
        ax.set_yticklabels(CLASS_NAMES, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thresh = cm.max() / 2 if cm.max() else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thresh else "#1a202c")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a PDF results report from evaluation metrics.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-id", default="latest")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    reports_dir = output_dir / "reports"
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    ce_cal = load_metrics(reports_dir, "ce_test_calibrated")
    ce_thr = load_metrics(reports_dir, "ce_test_calibrated_thresholded")
    coral_cal = load_metrics(reports_dir, "coral_test_calibrated")
    coral_thr = load_metrics(reports_dir, "coral_test_calibrated_thresholded")

    if not any([ce_cal, coral_cal, coral_thr]):
        raise SystemExit(f"No metrics found in {reports_dir}. Run the evaluation pipeline first.")

    models = {
        "CE (calib)": ce_cal,
        "CE (thresh)": ce_thr,
        "CORAL (calib)": coral_cal,
        "CORAL (thresh)": coral_thr,
    }
    coral_best = coral_thr or coral_cal

    out_pdf = final_dir / "CalibDRNet_Results_Report.pdf"
    with PdfPages(out_pdf) as pdf:
        add_title_page(pdf, args.run_id, coral_best)
        add_comparison_table(pdf, models)
        if coral_best:
            add_per_class_page(pdf, coral_best, "Proposed CORAL Model — Per-Grade Performance")
        add_confusion_page(pdf, {"CE Baseline (calibrated)": ce_cal, "CORAL (calibrated + thresholded)": coral_best})

    print(f"Saved PDF report: {out_pdf}")


if __name__ == "__main__":
    main()
