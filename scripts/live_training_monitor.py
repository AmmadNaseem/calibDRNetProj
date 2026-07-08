"""Live training monitor.

Watches the per-epoch training-history CSV that the trainers write and redraws
the metric curves as each epoch completes. Run this in a second terminal while
``run_pipeline.py`` / ``train_coral.py`` / ``train_baseline.py`` is training.

It does not touch or slow the training process; it only reads the CSV file that
the trainer already flushes after every epoch.

Examples:
    python scripts/live_training_monitor.py --mode coral
    python scripts/live_training_monitor.py --mode ce --interval 5
    python scripts/live_training_monitor.py --mode coral --save   # headless, no window
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config


PANELS = [
    ("Loss", ["train_loss", "val_loss"]),
    ("Accuracy", ["train_accuracy", "val_accuracy"]),
    ("Macro F1", ["train_macro_f1", "val_macro_f1"]),
    ("Quadratic Weighted Kappa", ["train_qwk", "val_qwk"]),
    ("Calibration Error (ECE)", ["val_ece"]),
    ("Brier Score", ["val_brier"]),
]


def latest_history(logs_dir: Path, mode: str) -> Path | None:
    matches = sorted(logs_dir.glob(f"training_history_*_{mode}.csv"))
    return matches[-1] if matches else None


def read_history(path: Path) -> dict[str, list[float]]:
    data: dict[str, list[float]] = defaultdict(list)
    try:
        with path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for key, value in row.items():
                    try:
                        data[key].append(float(value))
                    except (TypeError, ValueError):
                        data[key].append(float("nan"))
    except FileNotFoundError:
        pass
    return data


def draw(fig, axes, history: dict[str, list[float]], mode: str) -> None:
    epochs = [int(e) for e in history.get("epoch", [])]
    for ax, (title, keys) in zip(axes, PANELS):
        ax.clear()
        for key in keys:
            if history.get(key):
                ax.plot(epochs, history[key], marker="o", markersize=3, label=key.replace("_", " "))
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        if any(history.get(k) for k in keys):
            ax.legend(fontsize=8)

    val_qwk = history.get("val_qwk", [])
    if val_qwk:
        best_idx = max(range(len(val_qwk)), key=lambda i: (val_qwk[i] if val_qwk[i] == val_qwk[i] else -1))
        best_epoch = epochs[best_idx]
        for ax in axes:
            ax.axvline(best_epoch, color="#c53030", linestyle="--", alpha=0.5)
        last_epoch = epochs[-1] if epochs else 0
        fig.suptitle(
            f"Live Training ({mode})  |  epoch {last_epoch}  |  best val QWK={val_qwk[best_idx]:.4f} @ epoch {best_epoch}",
            fontsize=14,
        )
    else:
        fig.suptitle(f"Live Training ({mode})  |  waiting for first epoch...", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))


def main() -> None:
    parser = argparse.ArgumentParser(description="Live training monitor that redraws metric curves each epoch.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mode", choices=["ce", "coral"], default="coral")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds.")
    parser.add_argument("--save", action="store_true", help="Headless mode: save a PNG each refresh instead of showing a window.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    logs_dir = output_dir / "logs"
    plots_dir = output_dir / "plots"

    fig, axes_grid = plt.subplots(2, 3, figsize=(16, 9))
    axes = list(axes_grid.ravel())

    if not args.save:
        plt.ion()
        plt.show(block=False)

    print(f"Watching {logs_dir} for training_history_*_{args.mode}.csv (Ctrl+C to stop)...")
    last_rows = -1
    try:
        while True:
            history_path = latest_history(logs_dir, args.mode)
            history = read_history(history_path) if history_path else {}
            rows = len(history.get("epoch", []))
            if rows != last_rows:
                draw(fig, axes, history, args.mode)
                last_rows = rows
                if args.save:
                    plots_dir.mkdir(parents=True, exist_ok=True)
                    out = plots_dir / f"training_curves_{args.mode}_live.png"
                    fig.savefig(out, dpi=150)
                    print(f"Updated {out} (epoch {rows})")
                else:
                    fig.canvas.draw_idle()
            if args.save:
                plt.pause(args.interval)
            else:
                plt.pause(args.interval)
    except KeyboardInterrupt:
        print("\nStopped monitoring.")


if __name__ == "__main__":
    main()
