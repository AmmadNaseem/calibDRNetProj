"""Plot performance-metric comparison graphs from the evaluation reports.

Generates in outputs/plots:
    * performance_comparison.png   - grouped bars: Acc/QWK/F1/AUC/ECE/Brier per model
    * per_class_metrics.png        - per-grade precision/recall/F1 (CE vs CORAL)
    * referable_dr_screening.png   - referable-DR sensitivity/specificity vs benchmark
    * training_curves.png          - train loss + val QWK per epoch (if history CSVs exist)

Usage:
    python scripts/plot_performance_metrics.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config

CLASS_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
MODEL_COLORS = {"CE (calib)": "#4a90d9", "CE (thresh)": "#2b6cb0", "CORAL (calib)": "#68c380", "CORAL (thresh)": "#38a169"}


def load_metrics(reports_dir: Path, name: str) -> dict | None:
    path = reports_dir / f"{name}_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def referable_stats(m: dict) -> tuple[float, float]:
    cm = np.array(m["confusion_matrix"])
    sens = cm[2:, 2:].sum() / max(cm[2:, :].sum(), 1)
    spec = cm[:2, :2].sum() / max(cm[:2, :].sum(), 1)
    return float(sens), float(spec)


def plot_comparison(models: dict[str, dict], out: Path) -> None:
    metrics = [
        ("Accuracy", "accuracy", False),
        ("QWK", "quadratic_weighted_kappa", False),
        ("Macro F1", "macro_f1", False),
        ("Macro AUC", "macro_auc_roc", False),
        ("ECE", "ece", True),
        ("Brier", "brier_score", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Model Performance Comparison — Test Set", fontsize=15, fontweight="bold")
    for ax, (label, key, lower_better) in zip(axes.flat, metrics):
        names = list(models.keys())
        values = [models[n].get(key, 0.0) for n in names]
        bars = ax.bar(names, values, color=[MODEL_COLORS.get(n, "#888") for n in names])
        ax.set_title(f"{label}{' (lower is better)' if lower_better else ''}", fontsize=11)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        ax.set_ylim(0, max(values) * 1.25 if values else 1)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_per_class(ce: dict | None, coral: dict | None, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Per-Grade Performance — CE vs CORAL (thresholded)", fontsize=14, fontweight="bold")
    x = np.arange(len(CLASS_NAMES))
    width = 0.38
    for ax, metric in zip(axes, ["precision", "recall", "f1"]):
        if ce:
            vals = [ce["per_class"][str(i)][metric] for i in range(5)]
            ax.bar(x - width / 2, vals, width, label="CE baseline", color="#2b6cb0")
        if coral:
            vals = [coral["per_class"][str(i)][metric] for i in range(5)]
            ax.bar(x + width / 2, vals, width, label="CORAL (proposed)", color="#38a169")
        ax.set_title(metric.capitalize() + (" (Sensitivity)" if metric == "recall" else ""), fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_referable(models: dict[str, dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    names = list(models.keys())
    sens = [referable_stats(models[n])[0] for n in names]
    spec = [referable_stats(models[n])[1] for n in names]
    x = np.arange(len(names))
    width = 0.38
    ax.bar(x - width / 2, sens, width, label="Sensitivity (recall of referable DR)", color="#d53f8c")
    ax.bar(x + width / 2, spec, width, label="Specificity", color="#805ad5")
    ax.axhline(0.85, color="#d53f8c", ls="--", lw=1.2)
    ax.text(len(names) - 0.4, 0.853, "FDA sens. benchmark 0.85", fontsize=8, color="#d53f8c", ha="right")
    ax.axhline(0.825, color="#805ad5", ls=":", lw=1.2)
    ax.text(len(names) - 0.4, 0.80, "FDA spec. benchmark 0.825", fontsize=8, color="#805ad5", ha="right")
    for xi, (s, p) in enumerate(zip(sens, spec)):
        ax.text(xi - width / 2, s + 0.008, f"{s:.3f}", ha="center", fontsize=9)
        ax.text(xi + width / 2, p + 0.008, f"{p:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Referable-DR Screening (grade >= Moderate NPDR)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_training_curves(logs_dir: Path, out: Path) -> None:
    histories = {}
    for mode, label in [("ce", "CE baseline"), ("coral", "CORAL")]:
        candidates = sorted(logs_dir.glob(f"training_history_*_{mode}.csv"))
        if not candidates:
            continue
        rows = list(csv.DictReader(candidates[-1].open(encoding="utf-8")))
        try:
            epochs = [int(r["epoch"]) for r in rows]
            loss = [float(r["train_loss"]) for r in rows]
            qwk = [float(r["val_qwk"]) for r in rows]
        except (KeyError, ValueError):
            continue
        histories[label] = (epochs, loss, qwk)
    if not histories:
        print("No training history CSVs found; skipping training curves.")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Training Curves", fontsize=14, fontweight="bold")
    for label, (epochs, loss, qwk) in histories.items():
        color = "#2b6cb0" if "CE" in label else "#38a169"
        ax1.plot(epochs, loss, label=label, color=color)
        ax2.plot(epochs, qwk, label=label, color=color)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Train loss"); ax1.set_title("Training loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation QWK"); ax2.set_title("Validation QWK"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    reports_dir = output_dir / "reports"
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "CE (calib)": load_metrics(reports_dir, "ce_test_calibrated"),
        "CE (thresh)": load_metrics(reports_dir, "ce_test_calibrated_thresholded"),
        "CORAL (calib)": load_metrics(reports_dir, "coral_test_calibrated"),
        "CORAL (thresh)": load_metrics(reports_dir, "coral_test_calibrated_thresholded"),
    }
    models = {k: v for k, v in models.items() if v}
    if not models:
        raise SystemExit(f"No metrics found in {reports_dir}. Run evaluation first.")

    plot_comparison(models, plots_dir / "performance_comparison.png")
    plot_per_class(models.get("CE (thresh)"), models.get("CORAL (thresh)"), plots_dir / "per_class_metrics.png")
    plot_referable(models, plots_dir / "referable_dr_screening.png")
    plot_training_curves(output_dir / "logs", plots_dir / "training_curves.png")


if __name__ == "__main__":
    main()
