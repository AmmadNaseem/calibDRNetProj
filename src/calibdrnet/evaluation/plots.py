from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def plot_confusion_matrix(cm: list[list[int]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reliability_diagram(bins: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    centers = [(b["low"] + b["high"]) / 2 for b in bins]
    accuracies = [b["accuracy"] for b in bins]
    confidences = [b["confidence"] for b in bins]

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    plt.bar(centers, accuracies, width=1 / max(len(bins), 1), alpha=0.55, label="Accuracy")
    plt.plot(centers, confidences, marker="o", color="#b22222", label="Confidence")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_reliability_comparison(before_bins: list[dict], after_bins: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def curve(bins: list[dict]) -> tuple[list[float], list[float]]:
        populated = [b for b in bins if b["count"] > 0]
        centers = [(b["low"] + b["high"]) / 2 for b in populated]
        accuracies = [b["accuracy"] for b in populated]
        return centers, accuracies

    before_x, before_y = curve(before_bins)
    after_x, after_y = curve(after_bins)

    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="black", label="Perfect calibration")
    plt.plot(before_x, before_y, marker="s", color="#b22222", label="Before calibration")
    plt.plot(after_x, after_y, marker="o", color="#1f5fb2", label="After calibration")
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Diagram (Before vs After Calibration)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

