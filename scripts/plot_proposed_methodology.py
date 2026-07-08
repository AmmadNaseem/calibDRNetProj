"""Render the CalibDRNet proposed methodology diagram (implemented system).

Produces outputs/plots/proposed_methodology_diagram.png (+ .svg) showing the
full pipeline: data preparation -> augmentation -> EfficientNet-B2 backbone ->
CE baseline vs CORAL ordinal head -> calibration stack (temperature, CLIN-CAL,
DIST-ENS) -> NOVEL clinical decision layer (risk-aware cost decisions +
selective referral safety gate) -> outputs. Novel contributions are
highlighted with gold dashed borders.

Usage:
    python scripts/plot_proposed_methodology.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config

PALETTE = {
    "data": ("#ebf8ff", "#2b6cb0"),
    "aug": ("#faf5ff", "#6b46c1"),
    "model": ("#f0fff4", "#276749"),
    "calib": ("#fffff0", "#975a16"),
    "novel": ("#fffaf0", "#c05621"),
    "out": ("#fff5f7", "#97266d"),
}


def box(ax, x, y, w, h, title, lines, kind, novel=False):
    fc, ec = PALETTE[kind]
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012",
        fc=fc, ec="#b7791f" if novel else ec,
        lw=2.4 if novel else 1.4,
        ls=(0, (5, 3)) if novel else "-",
        mutation_aspect=0.5,
    )
    ax.add_patch(patch)
    if novel:
        ax.text(x + w / 2, y + h + 0.012, "\u2605 NOVEL \u2605", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color="#b7791f")
    ax.text(x + w / 2, y + h - 0.028, title, ha="center", va="top",
            fontsize=9.5, fontweight="bold", color=ec)
    body = "\n".join(lines)
    ax.text(x + w / 2, y + h - 0.055, body, ha="center", va="top", fontsize=7.6, color="#2d3748")


def arrow(ax, x1, y1, x2, y2, color="#4a5568", label=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, lw=1.4, color=color))
    if label:
        ax.text((x1 + x2) / 2 + 0.012, (y1 + y2) / 2, label, fontsize=7.2, color=color, ha="left")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    plots_dir = Path(cfg["paths"]["output_dir"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    model_name = cfg.get("model", {}).get("name", "efficientnet_b2")
    image_size = cfg["image"]["size"]

    fig, ax = plt.subplots(figsize=(13, 16))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.985, "CalibDRNet — Proposed Methodology", ha="center", fontsize=17,
            fontweight="bold", color="#22543d")
    ax.text(0.5, 0.968, "Calibrated, Risk-Aware Ordinal Grading of Diabetic Retinopathy with a Referral Safety Gate",
            ha="center", fontsize=10, color="#4a5568")

    # Row 1: data
    box(ax, 0.06, 0.885, 0.40, 0.062, "1. APTOS 2019 Fundus Dataset",
        ["3,662 images \u00b7 5 ordinal DR grades", "Stratified train / val / test split (70/10/20)"], "data")
    box(ax, 0.54, 0.885, 0.40, 0.062, "2. Retina Preprocessing",
        [f"Black-border crop \u00b7 CLAHE contrast \u00b7 resize {image_size}px"], "data")
    arrow(ax, 0.46, 0.916, 0.54, 0.916)

    # Row 2: augmentation
    box(ax, 0.30, 0.790, 0.40, 0.070, "3. Class-Balanced Augmentation",
        ["Weighted sampler + lesion-preserving strong aug", "for rare grades (Severe / PDR)"], "aug")
    arrow(ax, 0.74, 0.885, 0.60, 0.860)

    # Row 3: backbone
    box(ax, 0.30, 0.695, 0.40, 0.074, f"4. Shared Backbone: {model_name}",
        [f"ImageNet pretrained \u00b7 {image_size}\u00d7{image_size} input", "7.7M params \u00b7 29 MB \u00b7 ~11 ms inference"], "model")
    arrow(ax, 0.50, 0.790, 0.50, 0.769)

    # Row 4: two heads
    box(ax, 0.06, 0.590, 0.40, 0.078, "5a. CE Baseline Head",
        ["Softmax over 5 grades", "Label smoothing \u00b7 comparison baseline"], "model")
    box(ax, 0.54, 0.590, 0.40, 0.078, "5b. CORAL Ordinal Head (proposed)",
        ["K-1 monotone thresholds \u00b7 ORD-CAL loss", "respects grade ordering \u00b7 fewer hazardous errors"], "model")
    arrow(ax, 0.42, 0.695, 0.26, 0.668)
    arrow(ax, 0.58, 0.695, 0.74, 0.668)

    # Row 5: calibration stack
    box(ax, 0.06, 0.462, 0.26, 0.086, "6a. Temperature Scaling",
        ["Global T on validation", "TTA-consistent fitting"], "calib")
    box(ax, 0.37, 0.462, 0.26, 0.086, "6b. CLIN-CAL",
        ["Per-grade temperatures", "clamped + L2 regularised"], "calib")
    box(ax, 0.68, 0.462, 0.26, 0.086, "6c. DIST-ENS",
        ["Feature-distance bank", "flags out-of-distribution eyes"], "calib")
    arrow(ax, 0.26, 0.590, 0.21, 0.548)
    arrow(ax, 0.74, 0.590, 0.50, 0.548)
    arrow(ax, 0.80, 0.590, 0.81, 0.548)

    # Row 6: novel decision layer
    box(ax, 0.06, 0.318, 0.40, 0.098, "7. Clinical Risk-Aware Decision (CRAD)",
        ["Asymmetric ordinal cost matrix:", "under-grading penalised > over-grading",
         "prediction = min expected clinical cost", "recovers rare grades lost by argmax"],
        "novel", novel=True)
    box(ax, 0.54, 0.318, 0.40, 0.098, "8. Selective Referral Safety Gate",
        ["Low calibrated confidence OR OOD flag", "\u2192 auto-refer to human grader",
         "100% referable-DR sensitivity on", "autonomously handled cases"],
        "novel", novel=True)
    arrow(ax, 0.35, 0.462, 0.30, 0.416, label="calibrated probs")
    arrow(ax, 0.68, 0.462, 0.70, 0.416, label="confidence + OOD")
    arrow(ax, 0.46, 0.367, 0.54, 0.367)

    # Row 7: outputs
    box(ax, 0.06, 0.175, 0.26, 0.092, "9a. Grading Output",
        ["DR grade 0\u20134", "calibrated confidence", "clinical recommendation"], "out")
    box(ax, 0.37, 0.175, 0.26, 0.092, "9b. Explainability",
        ["Grad-CAM lesion heatmap", "grounded text explanation", "browser app + PDF report"], "out")
    box(ax, 0.68, 0.175, 0.26, 0.092, "9c. Referral Decision",
        ["accept (auto-grade)", "or refer to ophthalmologist", "with reason"], "out")
    arrow(ax, 0.22, 0.318, 0.19, 0.267)
    arrow(ax, 0.40, 0.318, 0.47, 0.267)
    arrow(ax, 0.78, 0.318, 0.81, 0.267)

    # Evaluation strip
    box(ax, 0.10, 0.050, 0.80, 0.078, "10. Evaluation Protocol",
        ["QWK \u00b7 Accuracy \u00b7 Macro F1/AUC \u00b7 ECE/MCE \u00b7 Brier \u00b7 hazardous-error analysis",
         "referable-DR sensitivity/specificity (FDA benchmark) \u00b7 coverage vs accepted-case accuracy"],
        "data")
    arrow(ax, 0.50, 0.175, 0.50, 0.128)

    for out_name in ["proposed_methodology_diagram.png", "proposed_methodology_diagram.svg"]:
        out = plots_dir / out_name
        fig.savefig(out, dpi=170, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
