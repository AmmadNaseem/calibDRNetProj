"""Render the CalibDRNet methodology diagram to an image file.

Produces ``outputs/plots/methodology_diagram.png`` using matplotlib so it needs
no external tools (no mermaid-cli / graphviz).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import _bootstrap  # noqa: F401
from calibdrnet.config import load_config


# Color palette per methodology stage.
PALETTE = {
    "data": ("#ebf8ff", "#2b6cb0", "#1a365d"),
    "aug": ("#fffaf0", "#dd6b20", "#7b341e"),
    "model": ("#f0fff4", "#38a169", "#22543d"),
    "calib": ("#faf5ff", "#805ad5", "#44337a"),
    "out": ("#fff5f7", "#d53f8c", "#702459"),
}


def box(ax, xy, w, h, text, kind, fontsize=10, bold=False):
    face, edge, txt = PALETTE[kind]
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.6,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=txt,
        fontweight="bold" if bold else "normal",
        wrap=True,
    )
    return (x, y, w, h)


def arrow(ax, p1, p2, color="#4a5568", label=None):
    a = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.4,
        color=color,
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(a)
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ax.text(mx, my, label, ha="center", va="center", fontsize=8, color=color,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def build(ax):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 26)
    ax.axis("off")

    W = 5.2
    H = 1.2
    cx = 6  # center column

    # --- Data prep ---
    a = box(ax, (cx, 25), W, H, "APTOS 2019 Dataset\n3662 fundus images · 5 DR grades", "data", bold=True)
    b = box(ax, (cx, 23.2), W, H, "Stratified Split\n70% train · 10% val · 20% test", "data")
    c = box(ax, (cx, 21.4), W, H, "Preprocessing\nBlack-border crop → CLAHE → Resize 224", "data")

    # --- Minority branch ---
    d = box(ax, (cx, 19.6), 3.4, 1.0, "Grade is minority?", "aug", bold=True)
    e1 = box(ax, (2.9, 17.7), 4.6, 1.35,
             "Strong Augmentation\n±45° rotate · shear · translate\ngrid distortion · hue/sat · dropout", "aug", fontsize=9)
    e2 = box(ax, (9.1, 17.7), 4.6, 1.35,
             "Normal Augmentation\nflip · ±25° rotate · mild affine", "aug", fontsize=9)
    f = box(ax, (cx, 15.7), W, H, "Weighted Random Sampler\nbalances all grades per epoch", "aug")

    # --- Model / training ---
    g = box(ax, (cx, 13.9), W, H, "EfficientNet-B0 Backbone\nImageNet pretrained", "model", bold=True)
    h1 = box(ax, (2.9, 12.0), 4.4, 1.2, "CE Baseline Head\ncross-entropy", "model", fontsize=9)
    h2 = box(ax, (9.1, 12.0), 4.4, 1.2, "CORAL Ordinal Head\nORD-CAL · monotone thresholds", "model", fontsize=9)
    i = box(ax, (cx, 10.1), W, H,
            "Training Loop\nAdamW · warmup + cosine LR · early stop on val QWK", "model", fontsize=9)

    # --- Calibration / thresholds / uncertainty ---
    j = box(ax, (cx, 8.3), W, H, "Probability Calibration", "calib", bold=True)
    j1 = box(ax, (2.9, 6.5), 4.4, 1.2, "Temperature Scaling\nglobal T", "calib", fontsize=9)
    j2 = box(ax, (9.1, 6.5), 4.4, 1.2, "CLIN-CAL\nclass-specific T · clamped + L2", "calib", fontsize=9)
    k = box(ax, (cx, 4.7), W, H, "QWK Threshold Optimization\nfit on validation split", "calib", fontsize=9)
    l = box(ax, (cx, 2.9), W, H, "DIST-ENS Uncertainty\nfeature-distance bank · flags OOD cases", "calib", fontsize=9)

    # --- Outputs ---
    m = box(ax, (cx, 1.1), W, H,
            "Evaluation + Grad-CAM + Clinical Recommendation + Browser App", "out", bold=True, fontsize=9)

    # Arrows (vertical spine)
    arrow(ax, (cx, a[1] - H / 2), (cx, b[1] + H / 2))
    arrow(ax, (cx, b[1] - H / 2), (cx, c[1] + H / 2))
    arrow(ax, (cx, c[1] - H / 2), (cx, d[1] + 0.5))

    # Branch out to augmentations
    arrow(ax, (d[0] - 1.0, d[1] - 0.5), (e1[0], e1[1] + 0.68), label="Mild/Severe/PDR")
    arrow(ax, (d[0] + 1.0, d[1] - 0.5), (e2[0], e2[1] + 0.68), label="No DR/Moderate")
    arrow(ax, (e1[0], e1[1] - 0.68), (f[0] - 1.4, f[1] + H / 2))
    arrow(ax, (e2[0], e2[1] - 0.68), (f[0] + 1.4, f[1] + H / 2))

    arrow(ax, (cx, f[1] - H / 2), (cx, g[1] + H / 2))

    # Backbone to two heads
    arrow(ax, (cx, g[1] - H / 2), (h1[0], h1[1] + 0.6))
    arrow(ax, (cx, g[1] - H / 2), (h2[0], h2[1] + 0.6))
    arrow(ax, (h1[0], h1[1] - 0.6), (cx - 1.4, i[1] + H / 2))
    arrow(ax, (h2[0], h2[1] - 0.6), (cx + 1.4, i[1] + H / 2))

    arrow(ax, (cx, i[1] - H / 2), (cx, j[1] + H / 2))

    # Calibration to two methods
    arrow(ax, (cx, j[1] - H / 2), (j1[0], j1[1] + 0.6))
    arrow(ax, (cx, j[1] - H / 2), (j2[0], j2[1] + 0.6))
    arrow(ax, (j1[0], j1[1] - 0.6), (cx - 1.4, k[1] + H / 2))
    arrow(ax, (j2[0], j2[1] - 0.6), (cx + 1.4, k[1] + H / 2))

    arrow(ax, (cx, k[1] - H / 2), (cx, l[1] + H / 2))
    arrow(ax, (cx, l[1] - H / 2), (cx, m[1] + H / 2))

    # Legend
    labels = [
        ("Data preparation", "data"),
        ("Augmentation + balancing", "aug"),
        ("Model + training", "model"),
        ("Calibration + uncertainty", "calib"),
        ("Evaluation + delivery", "out"),
    ]
    for idx, (text, kind) in enumerate(labels):
        face, edge, _ = PALETTE[kind]
        y = 25.4 - idx * 0.7
        ax.add_patch(FancyBboxPatch((0.15, y - 0.22), 0.4, 0.4,
                                    boxstyle="round,pad=0.02", fc=face, ec=edge, lw=1.4))
        ax.text(0.7, y, text, ha="left", va="center", fontsize=8, color="#2d3748")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the CalibDRNet methodology diagram to PNG.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    plots_dir = Path(cfg["paths"]["output_dir"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 17))
    fig.suptitle("CalibDRNet — Proposed Methodology", fontsize=16, fontweight="bold", y=0.99)
    build(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    for ext in ("png", "svg"):
        out = plots_dir / f"methodology_diagram.{ext}"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
