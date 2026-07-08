# CalibDRNet

CalibDRNet is an ordinally calibrated, uncertainty-aware, and explainable deep learning pipeline for diabetic retinopathy (DR) grading on the APTOS 2019 dataset (5 grades: No DR, Mild, Moderate, Severe, Proliferative).

## Method Components

- **Backbone:** EfficientNet-B0
- **CE baseline:** cross-entropy classifier (for comparison)
- **CORAL ordinal model:** ordinal regression head that respects the grade ordering
- **CLAHE preprocessing** + augmentation, stratified train/val/test split
- **Calibration:**
  - Temperature scaling (global)
  - CLIN-CAL: class-specific temperature scaling
- **Thresholds:** QWK-optimized decision thresholds
- **DIST-ENS:** distance-based uncertainty (flags out-of-distribution cases for review)
- **Grad-CAM** explanations with calibrated confidence
- **Browser demo app** (Flask)

## Folder Layout

```text
calibDRNetProj/
  configs/
    default.yaml        # main configuration
    smoke.yaml          # fast sanity-check configuration
  scripts/              # runnable pipeline steps
  src/calibdrnet/       # library code
  outputs/              # generated models, reports, plots, final report
```

The dataset is expected next to the project:

```text
../aptos2019-blindness-detection/
  train.csv
  train_images/
  test.csv
  test_images/
```

## Setup

From `calibDRNetProj`:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start

Run the full pipeline (train → calibrate → threshold → evaluate → Grad-CAM → report):

```powershell
python scripts/run_pipeline.py --config configs/default.yaml --run-id b0_224_run_01 --gradcam-images 12
```

Fast sanity check (a few batches only, not for real accuracy):

```powershell
python scripts/run_pipeline.py --config configs/smoke.yaml --gradcam-images 1
```

Re-run calibration/evaluation on existing checkpoints (no retraining):

```powershell
python scripts/run_pipeline.py --config configs/default.yaml --skip-training
```

Launch the browser demo (after checkpoints exist):

```powershell
python scripts/run_browser_app.py --config configs/default.yaml --host 127.0.0.1 --port 7860
```

Then open http://127.0.0.1:7860. The app loads the trained checkpoints from `outputs/models`.

## Pipeline Steps

`run_pipeline.py` runs these in order:

1. Prepare stratified APTOS splits
2. Train baseline CE model
3. Train CORAL ordinal model
4. Fit temperature scaling (CE and CORAL)
5. Fit CLIN-CAL class-specific calibration (CE and CORAL)
6. Fit DIST-ENS embedding bank (CE and CORAL)
7. Fit QWK thresholds (CE and CORAL)
8. Evaluate on the test split (calibrated, and calibrated + thresholded)
9. Generate Grad-CAM clinical examples
10. Finalize the project report

## Manual Commands

If you prefer running steps individually:

```powershell
# 1. Dataset splits
python scripts/prepare_splits.py --config configs/default.yaml

# 2. Train models
python scripts/train_baseline.py --config configs/default.yaml
python scripts/train_coral.py --config configs/default.yaml

# 3. Calibration (global temperature + class-specific CLIN-CAL)
python scripts/fit_temperature.py --config configs/default.yaml --checkpoint outputs/models/coral_best.pt --mode coral
python scripts/fit_clincal.py --config configs/default.yaml --checkpoint outputs/models/coral_best.pt --mode coral

# 4. Distance-based uncertainty (DIST-ENS)
python scripts/fit_distance_bank.py --config configs/default.yaml --checkpoint outputs/models/coral_best.pt --mode coral

# 5. QWK thresholds
python scripts/fit_thresholds.py --config configs/default.yaml --checkpoint outputs/models/coral_best.pt --mode coral --clincal outputs/models/clincal_coral.pt

# 6. Evaluate (calibrated + thresholded, with uncertainty)
python scripts/evaluate.py --config configs/default.yaml --checkpoint outputs/models/coral_best.pt --mode coral --clincal outputs/models/clincal_coral.pt --distance-bank outputs/models/distance_bank_coral.pt --thresholds outputs/models/thresholds_coral.json

# 7. Grad-CAM explainability
python scripts/generate_gradcam_report.py --config configs/default.yaml --checkpoint outputs/models/coral_best.pt --mode coral --temperature outputs/models/temperature_coral.pt --max-images 12

# 8. Final report
python scripts/finalize_project.py --config configs/default.yaml
```

Swap `coral` / `coral_best.pt` for `ce` / `baseline_ce_best.pt` to run the baseline.

## Visualizations and Diagrams

These scripts generate figures into `outputs/plots/`. They are optional and can be run any time.

```powershell
# Dataset distribution (per-class counts after split) + effective distribution
# after the weighted sampler, plus training-progress curves (once training exists).
python scripts/plot_dataset_and_training.py --config configs/default.yaml

# Methodology diagram (saved as methodology_diagram.png and .svg)
python scripts/plot_methodology.py --config configs/default.yaml
```

### Live Training Monitor

Watch metrics update live while training runs. Start training in one terminal,
then run this in a second terminal:

```powershell
# Live window that redraws each epoch (loss, accuracy, F1, QWK, ECE, Brier)
python scripts/live_training_monitor.py --mode coral

# Headless mode (no window) - saves outputs/plots/training_curves_coral_live.png each epoch
python scripts/live_training_monitor.py --mode coral --save
```

Produced figures:

```text
outputs/plots/class_distribution_split.png        # images per grade in train/val/test
outputs/plots/class_distribution_effective.png    # balanced counts + minority strong-aug markers
outputs/plots/training_curves_ce.png              # CE training vs validation curves
outputs/plots/training_curves_coral.png           # CORAL training vs validation curves
outputs/plots/methodology_diagram.png             # full methodology diagram
outputs/plots/methodology_diagram.svg             # vector version for reports
```

## Browser Demo

```powershell
python scripts/run_browser_app.py --config configs/default.yaml --host 127.0.0.1 --port 7860
```

Then open http://127.0.0.1:7860 and upload a fundus image to get a graded prediction with a Grad-CAM overlay.

For each uploaded image the app shows:

- Predicted grade, calibrated confidence, and calibration status
- A grounded plain-language AI explanation ("why this decision?") derived from the
  Grad-CAM attention regions, calibrated confidence, and runner-up grade
- The 5-class probability bars and the Grad-CAM heatmap
- A **Download PDF Report** button that saves a one-page summary of the result

## Outputs

```text
outputs/
  models/     # trained checkpoints, calibrators, thresholds, distance banks
  reports/    # metrics JSON, clinical examples, Grad-CAM report
  plots/      # confusion matrices, reliability diagrams, distribution + methodology figures
  gradcam/    # Grad-CAM heatmap images
  splits/     # train/val/test CSVs
  final/      # CalibDRNet_Final_Report.md
```

## Metrics to Report

- Accuracy, Macro F1, Quadratic Weighted Kappa (QWK)
- ECE, MCE, Brier score (calibration quality)
- Per-class recall and confusion matrix
- Hazardous error rate
- Reliability diagram
- Grad-CAM examples with calibrated confidence
- DIST-ENS flagged-for-review rate

## Note

Full training should be done on a CUDA GPU (or Colab). CPU-only runs are practical for the smoke test but too slow for full training.
