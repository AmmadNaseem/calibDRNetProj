from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
from calibdrnet.config import ensure_output_dirs, load_config


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def split_summary(path: Path) -> str:
    if not path.exists():
        return "not generated"
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(int(row["diagnosis"]) for row in rows)
    return f"{len(rows)} images; class counts {dict(sorted(counts.items()))}"


def metric_row(name: str, metrics: dict) -> str:
    if not metrics:
        return f"| {name} | n/a | n/a | n/a | n/a | n/a | n/a |"
    auc = metrics.get("macro_auc_roc")
    auc_str = f"{auc:.4f}" if isinstance(auc, (int, float)) else "n/a"
    return (
        f"| {name} | {metrics.get('accuracy', 0):.4f} | {metrics.get('macro_f1', 0):.4f} | "
        f"{auc_str} | {metrics.get('quadratic_weighted_kappa', 0):.4f} | {metrics.get('ece', 0):.4f} | "
        f"{metrics.get('brier_score', 0):.4f} |"
    )


def efficiency_block(metrics: dict) -> str:
    eff = metrics.get("efficiency") if metrics else None
    if not eff:
        return "Efficiency metrics not available."
    return (
        f"- Parameters: {eff.get('num_parameters', 0):,}\n"
        f"- Model size: {eff.get('model_size_mb', 0):.2f} MB\n"
        f"- Inference time: {eff.get('inference_time_ms', 0):.2f} ms/image"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    output_dir = Path(cfg["paths"]["output_dir"])
    model_name = cfg.get("model", {}).get("name", "efficientnet_b0")
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    ce_metrics = read_json(output_dir / "reports" / "ce_test_calibrated_metrics.json")
    ce_threshold_metrics = read_json(output_dir / "reports" / "ce_test_calibrated_thresholded_metrics.json")
    coral_metrics = read_json(output_dir / "reports" / "coral_test_calibrated_metrics.json")
    coral_threshold_metrics = read_json(output_dir / "reports" / "coral_test_calibrated_thresholded_metrics.json")
    gradcam_report = read_json(output_dir / "reports" / "coral_gradcam_report.json")

    report = f"""# CalibDRNet Final Project Report

## Project Goal

CalibDRNet implements an ordinally calibrated, uncertainty-aware, explainable deep learning framework for diabetic retinopathy severity grading.

## Methodology Stages

| Image Step | Project Implementation | Output |
|---|---|---|
| 1. Dataset | APTOS 2019 labeled images from `../aptos2019-blindness-detection` (80/20 train-test split) | Stratified train/val/test CSV files |
| 2. Preprocessing | Crop black region, resize 512x512, CLAHE, normalization, augmentation (rotation, flip, zoom, brightness, contrast) | Implemented in `src/calibdrnet/data/dataset.py` |
| 3. Feature Extraction | EfficientNetV2-B0 backbone (ImageNet pretrained) + global average pooling | Baseline and CORAL checkpoints |
| 4. Ordinal Learning Head | CORAL ordinal thresholds (K=4) | `coral_best.pt` |
| 5. Probability Calibration | Temperature scaling on validation set | `temperature_ce.pt`, `temperature_coral.pt` |
| 6. Predicted Output | 5-class probabilities, grade argmax, top-2 predictions | Evaluation JSON reports |
| 7. Explainability | Grad-CAM heatmaps | `gradcam/*.png` |
| 8. Uncertainty and Calibration Quality | ECE, MCE, Brier, reliability bins | Metrics JSON + reliability diagrams |
| 9. Clinical Recommendation | Confidence-aware referral rules | Clinical examples JSON |
| 10. Clinical Report Generator | Final markdown report with top-2 and Grad-CAM examples | This report |
| 11. Reliability Diagram | Before/after calibration comparison | `plots/*reliability_before_after.png` |
| 12. Evaluation Metrics | Accuracy, Macro F1, AUC-ROC, QWK, calibration + efficiency metrics | Metrics table below |
| 13. Deployment Scope | Saved `.pt` checkpoints for future app/API use | `models/*.pt` |

## Dataset Splits

- Train: {split_summary(output_dir / "splits" / "train_split.csv")}
- Validation: {split_summary(output_dir / "splits" / "val_split.csv")}
- Test: {split_summary(output_dir / "splits" / "test_split.csv")}

## Test Metrics

| Model | Accuracy | Macro F1 | AUC-ROC | QWK | ECE | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
{metric_row(f"{model_name} + CE + Temperature", ce_metrics)}
{metric_row(f"{model_name} + CE + Temperature + QWK Thresholds", ce_threshold_metrics)}
{metric_row(f"{model_name} + CORAL + Temperature", coral_metrics)}
{metric_row(f"{model_name} + CORAL + Temperature + QWK Thresholds", coral_threshold_metrics)}

## Efficiency Metrics

{efficiency_block(ce_metrics)}

## Hazardous Error Analysis

Baseline CE:

```json
{json.dumps(ce_metrics.get("hazardous_errors", {}), indent=2)}
```

CORAL:

```json
{json.dumps(coral_metrics.get("hazardous_errors", {}), indent=2)}
```

## Generated Artifacts

- Baseline checkpoint: `{output_dir / "models" / "baseline_ce_best.pt"}`
- CORAL checkpoint: `{output_dir / "models" / "coral_best.pt"}`
- Baseline temperature: `{output_dir / "models" / "temperature_ce.pt"}`
- CORAL temperature: `{output_dir / "models" / "temperature_coral.pt"}`
- Confusion matrices: `{output_dir / "plots"}`
- Reliability diagrams: `{output_dir / "plots"}`
- Grad-CAM examples: `{output_dir / "gradcam"}`
- Clinical examples: `{output_dir / "reports"}`

## Grad-CAM Examples Generated

{len(gradcam_report.get("gradcam_examples", []))} Grad-CAM example(s) are listed in `reports/coral_gradcam_report.json`.

## Final Notes

For meaningful thesis results, run the full pipeline with `configs/default.yaml` on a CUDA GPU or Google Colab. CPU smoke-mode results only verify that the project code works end-to-end.
"""

    report_path = final_dir / "CalibDRNet_Final_Report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved final report: {report_path}")


if __name__ == "__main__":
    main()
