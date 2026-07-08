"""Archive the current experiment outputs into a dated/versioned run folder.

Copies models, reports, plots, gradcam, final report, and logs into
``outputs/runs/<run_id>/`` and appends headline metrics to
``outputs/experiment_comparison.csv`` so runs can be compared over time.

Usage:
    python scripts/archive_experiment.py --config configs/default.yaml --run-id my_version
    (omit --run-id to use a timestamp like 20260708_153000_archive)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def append_comparison_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def metric_rows(run_id: str, cfg: dict, output_dir: Path) -> list[dict]:
    model_name = cfg.get("model", {}).get("name", "efficientnet_b0")
    image_size = cfg["image"]["size"]
    rows = []
    metric_files = {
        "ce_calibrated": output_dir / "reports" / "ce_test_calibrated_metrics.json",
        "ce_calibrated_thresholded": output_dir / "reports" / "ce_test_calibrated_thresholded_metrics.json",
        "coral_calibrated": output_dir / "reports" / "coral_test_calibrated_metrics.json",
        "coral_calibrated_thresholded": output_dir / "reports" / "coral_test_calibrated_thresholded_metrics.json",
    }
    for experiment_name, path in metric_files.items():
        data = read_json(path)
        if not data:
            continue
        rows.append(
            {
                "run_id": run_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": model_name,
                "image_size": image_size,
                "experiment": experiment_name,
                "accuracy": data.get("accuracy"),
                "macro_f1": data.get("macro_f1"),
                "qwk": data.get("quadratic_weighted_kappa"),
                "ece": data.get("ece"),
                "mce": data.get("mce"),
                "brier_score": data.get("brier_score"),
                "large_error_rate_abs_ge_3": data.get("hazardous_errors", {}).get("large_error_rate_abs_ge_3"),
                "opposite_extreme_error_rate": data.get("hazardous_errors", {}).get("opposite_extreme_error_rate"),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive the current experiment outputs as a dated version.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    run_id = args.run_id or os.environ.get("CALIBDRNET_RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S_archive")
    run_dir = output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    copy_if_exists(Path(args.config), run_dir / "config.yaml")
    copy_if_exists(output_dir / "models", run_dir / "models")
    copy_if_exists(output_dir / "reports", run_dir / "reports")
    copy_if_exists(output_dir / "plots", run_dir / "plots")
    copy_if_exists(output_dir / "gradcam", run_dir / "gradcam")
    copy_if_exists(output_dir / "final", run_dir / "final")
    copy_if_exists(output_dir / "logs", run_dir / "logs")

    summary = {
        "run_id": run_id,
        "archived_at": datetime.now().isoformat(timespec="seconds"),
        "config": args.config,
        "output_dir": str(output_dir),
        "model": cfg.get("model", {}).get("name", "efficientnet_b0"),
        "image_size": cfg["image"]["size"],
        "epochs": cfg["training"]["epochs"],
        "batch_size": cfg["training"]["batch_size"],
        "learning_rate": cfg["training"]["learning_rate"],
        "metrics": metric_rows(run_id, cfg, output_dir),
    }
    (run_dir / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for row in summary["metrics"]:
        append_comparison_row(output_dir / "experiment_comparison.csv", row)
        append_comparison_row(output_dir / "runs" / "experiment_comparison.csv", row)

    print(f"Archived experiment: {run_dir}")
    print(f"Comparison CSV: {output_dir / 'experiment_comparison.csv'}")


if __name__ == "__main__":
    main()
