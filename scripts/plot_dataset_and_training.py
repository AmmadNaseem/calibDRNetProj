"""Generate dataset-distribution and training-progress graphs.

Produces three visualizations under ``outputs/plots``:

1. ``class_distribution_split.png``
   Number of images per DR grade in the train / val / test splits.

2. ``class_distribution_effective.png``
   Effective per-epoch class counts the model actually trains on after the
   weighted sampler balances the classes, with minority grades (which receive
   the stronger augmentation pipeline) highlighted.

3. ``training_curves_<mode>.png``
   Per-epoch training vs validation curves (loss, accuracy, macro-F1, QWK,
   ECE) so you can see how each metric changes during training.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config
from calibdrnet.data.loaders import minority_classes


CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
SPLIT_COLORS = {"train": "#2b6cb0", "val": "#dd6b20", "test": "#38a169"}


def read_labels(csv_path: Path) -> list[int]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return [int(row["diagnosis"]) for row in csv.DictReader(f)]


def counts_per_class(labels: list[int], num_classes: int) -> list[int]:
    counter = Counter(labels)
    return [counter.get(i, 0) for i in range(num_classes)]


def plot_split_distribution(split_dir: Path, num_classes: int, output_path: Path) -> None:
    splits = ["train", "val", "test"]
    data: dict[str, list[int]] = {}
    for split in splits:
        csv_path = split_dir / f"{split}_split.csv"
        if csv_path.exists():
            data[split] = counts_per_class(read_labels(csv_path), num_classes)

    x = np.arange(num_classes)
    width = 0.8 / max(len(data), 1)

    plt.figure(figsize=(10, 6))
    for i, (split, counts) in enumerate(data.items()):
        offset = (i - (len(data) - 1) / 2) * width
        bars = plt.bar(x + offset, counts, width, label=f"{split} (n={sum(counts)})", color=SPLIT_COLORS.get(split))
        for bar, value in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=8)

    plt.xticks(x, CLASS_NAMES)
    plt.xlabel("Diabetic Retinopathy Grade")
    plt.ylabel("Number of Images")
    plt.title("Class Distribution After Train / Val / Test Split")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved {output_path}")


def plot_effective_distribution(train_csv: Path, num_classes: int, output_path: Path) -> None:
    labels = read_labels(train_csv)
    original = counts_per_class(labels, num_classes)
    total = sum(original)

    # The weighted sampler draws ``total`` samples per epoch with weight 1/count,
    # which balances every present class to roughly total / num_present.
    present = [c for c in range(num_classes) if original[c] > 0]
    effective_each = total / max(len(present), 1)
    effective = [effective_each if original[c] > 0 else 0 for c in range(num_classes)]

    minority = minority_classes(train_csv, num_classes)

    x = np.arange(num_classes)
    width = 0.4

    plt.figure(figsize=(10, 6))
    orig_bars = plt.bar(x - width / 2, original, width, label="Original (raw split)", color="#a0aec0")
    eff_bars = plt.bar(x + width / 2, effective, width, label="Effective per epoch (weighted sampler)", color="#2b6cb0")

    for bar, value in zip(orig_bars, original):
        plt.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=8)
    for bar, value in zip(eff_bars, effective):
        plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.0f}", ha="center", va="bottom", fontsize=8)

    # Mark minority grades that receive the stronger augmentation pipeline.
    ymax = max(max(original), max(effective)) if original else 1
    for c in range(num_classes):
        if c in minority:
            plt.text(c, ymax * 1.05, "strong aug", ha="center", va="bottom", fontsize=8, color="#c53030", fontweight="bold")

    plt.xticks(x, CLASS_NAMES)
    plt.xlabel("Diabetic Retinopathy Grade")
    plt.ylabel("Number of Images (per training epoch)")
    plt.title("Effective Training Distribution After Sampling + Augmentation")
    plt.ylim(0, ymax * 1.18)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved {output_path}")


def read_history(history_path: Path) -> dict[str, list]:
    rows: dict[str, list] = defaultdict(list)
    with history_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                rows[key].append(value)
    return rows


def _to_float(values: list) -> list[float]:
    out = []
    for v in values:
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return out


def plot_training_curves(history_path: Path, mode: str, output_path: Path) -> None:
    history = read_history(history_path)
    epochs = [int(e) for e in history.get("epoch", [])]
    if not epochs:
        print(f"No epochs found in {history_path}, skipping.")
        return

    panels = [
        ("Loss", ["train_loss", "val_loss"]),
        ("Accuracy", ["train_accuracy", "val_accuracy"]),
        ("Macro F1", ["train_macro_f1", "val_macro_f1"]),
        ("Quadratic Weighted Kappa", ["train_qwk", "val_qwk"]),
        ("Calibration Error (ECE)", ["val_ece"]),
        ("Brier Score", ["val_brier"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for ax, (title, keys) in zip(axes, panels):
        for key in keys:
            if key in history:
                series = _to_float(history[key])
                label = key.replace("_", " ")
                ax.plot(epochs, series, marker="o", markersize=3, label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # Mark the best-QWK epoch.
    val_qwk = _to_float(history.get("val_qwk", []))
    if val_qwk:
        best_idx = int(np.nanargmax(val_qwk))
        best_epoch = epochs[best_idx]
        for ax in axes:
            ax.axvline(best_epoch, color="#c53030", linestyle="--", alpha=0.5)
        fig.suptitle(f"Training Progress ({mode})  |  best val QWK={val_qwk[best_idx]:.4f} @ epoch {best_epoch}", fontsize=14)
    else:
        fig.suptitle(f"Training Progress ({mode})", fontsize=14)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dataset distribution and training progress graphs.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    num_classes = cfg.get("num_classes", 5)
    output_dir = Path(cfg["paths"]["output_dir"])
    split_dir = output_dir / "splits"
    logs_dir = output_dir / "logs"
    plots_dir = output_dir / "plots"

    train_csv = split_dir / "train_split.csv"
    if not train_csv.exists():
        raise FileNotFoundError("Splits not found. Run scripts/prepare_splits.py first.")

    # 1 & 2: dataset distribution graphs.
    plot_split_distribution(split_dir, num_classes, plots_dir / "class_distribution_split.png")
    plot_effective_distribution(train_csv, num_classes, plots_dir / "class_distribution_effective.png")

    # 3: training-progress graphs (one per mode, if history exists).
    made_curves = False
    for mode in ("ce", "coral"):
        matches = sorted(logs_dir.glob(f"training_history_*_{mode}.csv"))
        if matches:
            plot_training_curves(matches[-1], mode, plots_dir / f"training_curves_{mode}.png")
            made_curves = True
    if not made_curves:
        print("No training history found yet. Run training first, then re-run this script for training curves.")


if __name__ == "__main__":
    main()
