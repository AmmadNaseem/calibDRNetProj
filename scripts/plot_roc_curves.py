"""Generate ROC/AUC curves and related performance plots for CalibDRNet.

Runs the trained CE and CORAL models on the test split (calibrated, matching
the evaluation protocol) and produces in outputs/plots:

    * roc_curves_ce.png / roc_curves_coral.png  - per-grade one-vs-rest ROC + AUC
    * roc_referable_dr.png                      - binary referable-DR ROC (CE vs CORAL)
    * precision_recall_curves.png               - per-grade PR curves (CORAL)
    * risk_coverage_curve.png                   - accuracy vs coverage (selective referral)

Also caches test probabilities to outputs/reports/test_probs_<mode>.npz so the
plots can be regenerated instantly without re-running the models.

Usage:
    python scripts/plot_roc_curves.py [--config configs/default.yaml] [--recompute]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import ClassSpecificTemperatureScaler, probs_to_logits
from calibdrnet.config import load_config
from calibdrnet.data.loaders import build_loader
from calibdrnet.evaluation.collect import collect_probs_and_labels
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier
from calibdrnet.utils import get_device, load_checkpoint, seed_everything

CLASS_NAMES = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
CLASS_COLORS = ["#2b6cb0", "#dd6b20", "#38a169", "#d53f8c", "#805ad5"]


def get_test_probs(cfg: dict, mode: str, output_dir: Path, recompute: bool) -> tuple[np.ndarray, np.ndarray]:
    cache = output_dir / "reports" / f"test_probs_{mode}.npz"
    if cache.exists() and not recompute:
        data = np.load(cache)
        return data["labels"], data["probs"]

    device = get_device()
    seed_everything(cfg["seed"])
    model_name = cfg.get("model", {}).get("name", "efficientnet_b0")
    ckpt_name = "coral_best.pt" if mode == "coral" else "baseline_ce_best.pt"
    model = EfficientNetCORAL(cfg["num_classes"], False, model_name) if mode == "coral" else EfficientNetClassifier(cfg["num_classes"], False, model_name)
    checkpoint = load_checkpoint(output_dir / "models" / ckpt_name, device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    calibrator = ClassSpecificTemperatureScaler.load(output_dir / "models" / f"clincal_{mode}.pt", device)
    loader = build_loader(output_dir / "splits" / "test_split.csv", cfg["paths"]["train_images"], "test", cfg)
    tta = cfg.get("evaluation", {}).get("tta", False)
    labels_t, probs_t = collect_probs_and_labels(model, loader, device, mode, tta=tta)
    with torch.no_grad():
        probs_t = torch.softmax(calibrator(probs_to_logits(probs_t.to(device))), dim=1).cpu()
    labels, probs = labels_t.numpy(), probs_t.numpy()
    np.savez_compressed(cache, labels=labels, probs=probs)
    print(f"Cached test probabilities: {cache}")
    return labels, probs


def plot_roc_per_class(labels: np.ndarray, probs: np.ndarray, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    aucs = []
    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        y_true = (labels == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true, probs[:, i])
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{name} (AUC={roc_auc:.3f})")
    macro = float(np.mean(aucs))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"{title}\nMacro AUC = {macro:.3f}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_referable_roc(results: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for (name, (labels, probs)), color in zip(results.items(), ["#2b6cb0", "#38a169"]):
        y_true = (labels >= 2).astype(int)
        score = probs[:, 2:].sum(axis=1)  # probability of referable DR
        fpr, tpr, _ = roc_curve(y_true, score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Chance")
    ax.axhline(0.85, color="#d53f8c", ls=":", lw=1.2)
    ax.text(0.55, 0.86, "FDA sensitivity benchmark 0.85", fontsize=8, color="#d53f8c")
    ax.set_xlabel("1 - Specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title("Referable-DR Screening ROC (grade >= Moderate NPDR)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_pr_curves(labels: np.ndarray, probs: np.ndarray, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        y_true = (labels == i).astype(int)
        precision, recall, _ = precision_recall_curve(y_true, probs[:, i])
        ap = average_precision_score(y_true, probs[:, i])
        ax.plot(recall, precision, color=color, lw=1.8, label=f"{name} (AP={ap:.3f})")
        prevalence = y_true.mean()
        ax.axhline(prevalence, color=color, ls=":", lw=0.7, alpha=0.4)
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title}\n(dotted lines = class prevalence baselines)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def plot_risk_coverage(results: dict[str, tuple[np.ndarray, np.ndarray]], out: Path) -> None:
    """Selective-prediction curve: accuracy on accepted cases vs coverage."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for (name, (labels, probs)), color in zip(results.items(), ["#2b6cb0", "#38a169"]):
        conf = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        order = np.argsort(-conf)  # most confident first
        correct = (preds == labels)[order]
        coverage = np.arange(1, len(labels) + 1) / len(labels)
        accepted_acc = np.cumsum(correct) / np.arange(1, len(labels) + 1)
        ax.plot(coverage, accepted_acc, color=color, lw=2, label=name)
    ax.set_xlabel("Coverage (fraction of cases handled autonomously)")
    ax.set_ylabel("Accuracy on accepted cases")
    ax.set_title("Risk-Coverage Curve (selective referral)", fontsize=12, fontweight="bold")
    ax.set_xlim(0.1, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--recompute", action="store_true", help="Ignore the cached probabilities and re-run the models.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["paths"]["output_dir"])
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for mode, label in [("ce", "CE baseline"), ("coral", "CORAL (proposed)")]:
        labels, probs = get_test_probs(cfg, mode, output_dir, args.recompute)
        results[label] = (labels, probs)
        plot_roc_per_class(labels, probs, f"Per-Grade ROC Curves — {label} (test set)",
                           plots_dir / f"roc_curves_{mode}.png")

    plot_referable_roc(results, plots_dir / "roc_referable_dr.png")
    coral_labels, coral_probs = results["CORAL (proposed)"]
    plot_pr_curves(coral_labels, coral_probs, "Per-Grade Precision-Recall — CORAL (test set)",
                   plots_dir / "precision_recall_curves.png")
    plot_risk_coverage(results, plots_dir / "risk_coverage_curve.png")


if __name__ == "__main__":
    main()
