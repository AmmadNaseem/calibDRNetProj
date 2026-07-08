# CalibDRNet Final Project Report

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

- Train: 2563 images; class counts {0: 1264, 1: 259, 2: 699, 3: 135, 4: 206}
- Validation: 366 images; class counts {0: 180, 1: 37, 2: 100, 3: 19, 4: 30}
- Test: 733 images; class counts {0: 361, 1: 74, 2: 200, 3: 39, 4: 59}

## Test Metrics

| Model | Accuracy | Macro F1 | AUC-ROC | QWK | ECE | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| efficientnet_b2 + CE + Temperature | 0.8595 | 0.6979 | 0.8837 | 0.9188 | 0.0861 | 0.2233 |
| efficientnet_b2 + CE + Temperature + QWK Thresholds | 0.8486 | 0.6903 | 0.8837 | 0.9296 | 0.0861 | 0.2233 |
| efficientnet_b2 + CORAL + Temperature | 0.8022 | 0.4715 | 0.9139 | 0.9016 | 0.1081 | 0.2956 |
| efficientnet_b2 + CORAL + Temperature + QWK Thresholds | 0.8172 | 0.6566 | 0.9139 | 0.9186 | 0.1081 | 0.2956 |

## Efficiency Metrics

- Parameters: 7,708,039
- Model size: 29.40 MB
- Inference time: 13.50 ms/image

## Hazardous Error Analysis

Baseline CE:

```json
{
  "mean_ordinal_error": 0.17735334242837653,
  "large_error_count_abs_ge_3": 1,
  "large_error_rate_abs_ge_3": 0.001364256480218281,
  "opposite_extreme_error_count": 0,
  "opposite_extreme_error_rate": 0.0
}
```

CORAL:

```json
{
  "mean_ordinal_error": 0.24147339699863574,
  "large_error_count_abs_ge_3": 0,
  "large_error_rate_abs_ge_3": 0.0,
  "opposite_extreme_error_count": 0,
  "opposite_extreme_error_rate": 0.0
}
```

## Generated Artifacts

- Baseline checkpoint: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\models\baseline_ce_best.pt`
- CORAL checkpoint: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\models\coral_best.pt`
- Baseline temperature: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\models\temperature_ce.pt`
- CORAL temperature: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\models\temperature_coral.pt`
- Confusion matrices: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\plots`
- Reliability diagrams: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\plots`
- Grad-CAM examples: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\gradcam`
- Clinical examples: `E:\AamadNaseem\MSAIEngineering\1_SemesterSpring2026\AI_in_Healthcare\Projects\CalibDRNet-Repo\calibDRNetProj\outputs\reports`

## Grad-CAM Examples Generated

12 Grad-CAM example(s) are listed in `reports/coral_gradcam_report.json`.

## Final Notes

For meaningful thesis results, run the full pipeline with `configs/default.yaml` on a CUDA GPU or Google Colab. CPU smoke-mode results only verify that the project code works end-to-end.
