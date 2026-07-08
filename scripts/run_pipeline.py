from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_step(name: str, command: list[str], env: dict[str, str]) -> None:
    print(f"\n=== {name} ===")
    print(" ".join(command))
    result = subprocess.run(command, cwd=PROJECT_ROOT, env=env)
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {name}")


# Subdirectories under output_dir that hold stale, run-specific artifacts which
# should be cleared before a fresh retrain so old and new results never mix.
# NOTE: "logs" and "splits" are deliberately NOT listed here -- training history
# logs are preserved across runs, and splits are reused for a fair comparison.
STALE_ARTIFACT_DIRS = ["models", "reports", "gradcam", "plots", "final"]
PRESERVED_DIRS = {"logs", "splits"}


def clean_previous_artifacts(output_dir: Path) -> None:
    import shutil

    print("\n=== 0. Clean previous artifacts (logs and splits are preserved) ===")
    for name in STALE_ARTIFACT_DIRS:
        if name in PRESERVED_DIRS:
            continue
        target = output_dir / name
        if target.exists():
            shutil.rmtree(target)
            print(f"Removed: {target}")
        target.mkdir(parents=True, exist_ok=True)
    print(f"Preserved: {', '.join(sorted(PRESERVED_DIRS))}")


def backup_previous_run(output_dir: Path, config: str, py: str, env: dict[str, str]) -> None:
    """Archive the previous run into a dated version folder before retraining.

    Uses scripts/archive_experiment.py, which copies models, reports, plots,
    gradcam, final report, and logs into outputs/runs/<version_id>/ and appends
    the metrics to experiment_comparison.csv. Skipped when there is nothing to
    back up (no trained models yet).
    """
    models_dir = output_dir / "models"
    has_models = models_dir.exists() and any(models_dir.glob("*.pt"))
    if not has_models:
        print("\n=== 0a. Backup previous run: skipped (no existing models) ===")
        return
    version_id = datetime.now().strftime("backup_%Y%m%d_%H%M%S")
    print(f"\n=== 0a. Backup previous run -> {output_dir / 'runs' / version_id} ===")
    run_step(
        f"Backup previous run as {version_id}",
        [py, "-B", "scripts/archive_experiment.py", "--config", config, "--run-id", version_id],
        env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CalibDRNet training, calibration, evaluation, and report pipeline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--skip-training", action="store_true", help="Use existing checkpoints and only run calibration/evaluation/finalization.")
    parser.add_argument("--no-clean", action="store_true", help="Do not delete previous models/reports/gradcam/plots before retraining.")
    parser.add_argument("--no-backup", action="store_true", help="Do not archive the previous run into outputs/runs before retraining.")
    parser.add_argument("--gradcam-images", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    py = sys.executable
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    env = os.environ.copy()
    env["CALIBDRNET_RUN_ID"] = run_id
    print(f"Run ID: {run_id}")

    # On a fresh retrain, first archive the previous run into a dated version
    # folder (outputs/runs/backup_YYYYMMDD_HHMMSS) so old models and reports are
    # never lost, then remove stale models/reports/gradcam/plots so previous
    # results are not mixed with the new run. Training-history logs and the data
    # splits are always preserved. Skipped when only re-evaluating existing
    # checkpoints (--skip-training) or when the user opts out (--no-clean).
    if not args.skip_training and not args.no_clean:
        if not args.no_backup:
            backup_previous_run(output_dir, args.config, py, env)
        clean_previous_artifacts(output_dir)

    run_step("1. Prepare stratified APTOS splits", [py, "-B", "scripts/prepare_splits.py", "--config", args.config], env)

    baseline_ckpt = output_dir / "models" / "baseline_ce_best.pt"
    coral_ckpt = output_dir / "models" / "coral_best.pt"
    temp_ce = output_dir / "models" / "temperature_ce.pt"
    temp_coral = output_dir / "models" / "temperature_coral.pt"
    clincal_ce = output_dir / "models" / "clincal_ce.pt"
    clincal_coral = output_dir / "models" / "clincal_coral.pt"
    dist_ce = output_dir / "models" / "distance_bank_ce.pt"
    dist_coral = output_dir / "models" / "distance_bank_coral.pt"
    thresholds_ce = output_dir / "models" / "thresholds_ce.json"
    thresholds_coral = output_dir / "models" / "thresholds_coral.json"

    if not args.skip_training:
        run_step("2. Train baseline model", [py, "-B", "scripts/train_baseline.py", "--config", args.config], env)
        run_step("3. Train CORAL ordinal model", [py, "-B", "scripts/train_coral.py", "--config", args.config], env)

    if not baseline_ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {baseline_ckpt}")
    if not coral_ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {coral_ckpt}")

    run_step(
        "4. Fit temperature scaling for baseline",
        [py, "-B", "scripts/fit_temperature.py", "--config", args.config, "--checkpoint", str(baseline_ckpt), "--mode", "ce"],
        env,
    )
    run_step(
        "5. Fit temperature scaling for CORAL",
        [py, "-B", "scripts/fit_temperature.py", "--config", args.config, "--checkpoint", str(coral_ckpt), "--mode", "coral"],
        env,
    )
    run_step(
        "5a. Fit CLIN-CAL class-specific calibration for baseline",
        [py, "-B", "scripts/fit_clincal.py", "--config", args.config, "--checkpoint", str(baseline_ckpt), "--mode", "ce"],
        env,
    )
    run_step(
        "5b. Fit CLIN-CAL class-specific calibration for CORAL",
        [py, "-B", "scripts/fit_clincal.py", "--config", args.config, "--checkpoint", str(coral_ckpt), "--mode", "coral"],
        env,
    )
    run_step(
        "5c. Fit DIST-ENS embedding bank for baseline",
        [py, "-B", "scripts/fit_distance_bank.py", "--config", args.config, "--checkpoint", str(baseline_ckpt), "--mode", "ce"],
        env,
    )
    run_step(
        "5d. Fit DIST-ENS embedding bank for CORAL",
        [py, "-B", "scripts/fit_distance_bank.py", "--config", args.config, "--checkpoint", str(coral_ckpt), "--mode", "coral"],
        env,
    )
    run_step(
        "6. Evaluate calibrated baseline on test split",
        [
            py,
            "-B",
            "scripts/evaluate.py",
            "--config",
            args.config,
            "--checkpoint",
            str(baseline_ckpt),
            "--mode",
            "ce",
            "--clincal",
            str(clincal_ce),
            "--distance-bank",
            str(dist_ce),
        ],
        env,
    )
    run_step(
        "7. Fit QWK thresholds for baseline",
        [
            py,
            "-B",
            "scripts/fit_thresholds.py",
            "--config",
            args.config,
            "--checkpoint",
            str(baseline_ckpt),
            "--mode",
            "ce",
            "--clincal",
            str(clincal_ce),
        ],
        env,
    )
    run_step(
        "8. Evaluate calibrated thresholded baseline on test split",
        [
            py,
            "-B",
            "scripts/evaluate.py",
            "--config",
            args.config,
            "--checkpoint",
            str(baseline_ckpt),
            "--mode",
            "ce",
            "--clincal",
            str(clincal_ce),
            "--distance-bank",
            str(dist_ce),
            "--thresholds",
            str(thresholds_ce),
        ],
        env,
    )
    run_step(
        "9. Evaluate calibrated CORAL on test split",
        [
            py,
            "-B",
            "scripts/evaluate.py",
            "--config",
            args.config,
            "--checkpoint",
            str(coral_ckpt),
            "--mode",
            "coral",
            "--clincal",
            str(clincal_coral),
            "--distance-bank",
            str(dist_coral),
        ],
        env,
    )
    run_step(
        "10. Fit QWK thresholds for CORAL",
        [
            py,
            "-B",
            "scripts/fit_thresholds.py",
            "--config",
            args.config,
            "--checkpoint",
            str(coral_ckpt),
            "--mode",
            "coral",
            "--clincal",
            str(clincal_coral),
        ],
        env,
    )
    run_step(
        "11. Evaluate calibrated thresholded CORAL on test split",
        [
            py,
            "-B",
            "scripts/evaluate.py",
            "--config",
            args.config,
            "--checkpoint",
            str(coral_ckpt),
            "--mode",
            "coral",
            "--clincal",
            str(clincal_coral),
            "--distance-bank",
            str(dist_coral),
            "--thresholds",
            str(thresholds_coral),
        ],
        env,
    )
    run_step(
        "12. Generate Grad-CAM clinical examples",
        [
            py,
            "-B",
            "scripts/generate_gradcam_report.py",
            "--config",
            args.config,
            "--checkpoint",
            str(coral_ckpt),
            "--mode",
            "coral",
            "--temperature",
            str(temp_coral),
            "--max-images",
            str(args.gradcam_images),
        ],
        env,
    )
    run_step(
        "12a. Evaluate CRAD risk-aware decisions + referral safety gate (CORAL)",
        [
            py,
            "-B",
            "scripts/evaluate_clinical_safety.py",
            "--config",
            args.config,
            "--checkpoint",
            str(coral_ckpt),
            "--mode",
            "coral",
            "--clincal",
            str(clincal_coral),
            "--distance-bank",
            str(dist_coral),
        ],
        env,
    )
    run_step(
        "12b. Evaluate CRAD risk-aware decisions + referral safety gate (CE)",
        [
            py,
            "-B",
            "scripts/evaluate_clinical_safety.py",
            "--config",
            args.config,
            "--checkpoint",
            str(baseline_ckpt),
            "--mode",
            "ce",
            "--clincal",
            str(clincal_ce),
            "--distance-bank",
            str(dist_ce),
        ],
        env,
    )
    run_step(
        "12c. Plot performance metric graphs",
        [py, "-B", "scripts/plot_performance_metrics.py", "--config", args.config],
        env,
    )
    run_step("13. Finalize project report", [py, "-B", "scripts/finalize_project.py", "--config", args.config], env)

    print("\nPipeline complete.")
    print(f"Run ID: {run_id}")
    print(f"Final report: {output_dir / 'final' / 'CalibDRNet_Final_Report.md'}")


if __name__ == "__main__":
    main()

