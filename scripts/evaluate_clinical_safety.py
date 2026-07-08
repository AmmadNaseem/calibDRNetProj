"""Evaluate the CRAD novel blocks: risk-aware decisions + referral safety gate.

Fits the under-grading cost factor and the referral confidence threshold on
the VALIDATION split, then evaluates on the TEST split. No retraining needed —
this reuses the trained checkpoint and CLIN-CAL calibrator.

Usage:
    python scripts/evaluate_clinical_safety.py --config configs/default.yaml \
        --checkpoint outputs/models/coral_best.pt --mode coral \
        --clincal outputs/models/clincal_coral.pt \
        --distance-bank outputs/models/distance_bank_coral.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import ClassSpecificTemperatureScaler, TemperatureScaler, probs_to_logits
from calibdrnet.clinical.risk_decision import (
    apply_safety_gate,
    clinical_cost_matrix,
    fit_referral_threshold,
    fit_under_factor,
    gate_report,
    risk_aware_predictions,
)
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.loaders import build_loader
from calibdrnet.evaluation.collect import collect_probs_and_labels
from calibdrnet.evaluation.metrics import classification_metrics
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier
from calibdrnet.uncertainty.distance import DistanceBank
from calibdrnet.utils import get_device, load_checkpoint, seed_everything


@torch.no_grad()
def calibrated_probs(model, loader, device, mode, calibrator, tta):
    labels, probs = collect_probs_and_labels(model, loader, device, mode, tta=tta)
    if calibrator is not None:
        probs = torch.softmax(calibrator(probs_to_logits(probs.to(device))), dim=1).cpu()
    return labels.numpy(), probs.numpy()


@torch.no_grad()
def collect_features(model, loader, device):
    feats = []
    for batch in loader:
        feats.append(model.backbone(batch["image"].to(device)).cpu())
    return torch.cat(feats)


def referable_stats(labels: np.ndarray, preds: np.ndarray) -> tuple[float, float]:
    referable = labels >= 2
    sens = float((preds[referable] >= 2).mean()) if referable.any() else 1.0
    spec = float((preds[~referable] < 2).mean()) if (~referable).any() else 1.0
    return sens, spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=["ce", "coral"], required=True)
    parser.add_argument("--clincal", default=None)
    parser.add_argument("--temperature", default=None)
    parser.add_argument("--distance-bank", default=None)
    parser.add_argument("--target-sensitivity", type=float, default=0.95, help="Validation referable-DR sensitivity target for the cost factor.")
    parser.add_argument("--target-accuracy", type=float, default=0.90, help="Validation accepted-case accuracy target for the referral gate.")
    parser.add_argument("--max-referral-rate", type=float, default=0.30)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = get_device()
    output_dir = Path(cfg["paths"]["output_dir"])
    tta = cfg.get("evaluation", {}).get("tta", False)

    model_name = cfg.get("model", {}).get("name", "efficientnet_b0")
    model = EfficientNetCORAL(cfg["num_classes"], False, model_name) if args.mode == "coral" else EfficientNetClassifier(cfg["num_classes"], False, model_name)
    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    calibrator = None
    if args.clincal:
        calibrator = ClassSpecificTemperatureScaler.load(args.clincal, device)
    elif args.temperature:
        calibrator = TemperatureScaler.load(args.temperature, device)

    # ---- Fit both blocks on VALIDATION ----
    val_loader = build_loader(output_dir / "splits" / "val_split.csv", cfg["paths"]["train_images"], "val", cfg)
    val_labels, val_probs = calibrated_probs(model, val_loader, device, args.mode, calibrator, tta)

    under_factor = fit_under_factor(val_probs, val_labels, min_referable_sensitivity=args.target_sensitivity)
    cost = clinical_cost_matrix(cfg["num_classes"], under_factor)
    val_preds = risk_aware_predictions(val_probs, cost)
    tau = fit_referral_threshold(
        val_probs.max(axis=1), (val_preds == val_labels), target_accuracy=args.target_accuracy,
        max_referral_rate=args.max_referral_rate,
    )
    print(f"Fitted on validation: under_factor={under_factor}, referral_threshold={tau:.2f}")

    # ---- Evaluate on TEST ----
    test_loader = build_loader(output_dir / "splits" / "test_split.csv", cfg["paths"]["train_images"], "test", cfg)
    labels, probs = calibrated_probs(model, test_loader, device, args.mode, calibrator, tta)

    argmax_preds = probs.argmax(axis=1)
    risk_preds = risk_aware_predictions(probs, cost)

    ood_flags = None
    if args.distance_bank:
        bank = DistanceBank.load(args.distance_bank, device)
        feats = collect_features(model, test_loader, device)
        _, uncertain = bank.compute(feats.to(device))
        ood_flags = uncertain.cpu().numpy()

    accepted = apply_safety_gate(probs.max(axis=1), tau, ood_flags)

    def block(preds: np.ndarray) -> dict:
        sens, spec = referable_stats(labels, preds)
        m = classification_metrics(labels, probs, n_bins=cfg["calibration"]["n_bins"], preds=preds)
        return {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "quadratic_weighted_kappa": m["quadratic_weighted_kappa"],
            "referable_sensitivity": sens,
            "referable_specificity": spec,
            "per_class_recall": {str(i): m["per_class"][str(i)]["recall"] for i in range(cfg["num_classes"])},
            "hazardous_errors": m["hazardous_errors"],
        }

    results = {
        "mode": args.mode,
        "under_factor": under_factor,
        "referral_threshold": tau,
        "cost_matrix": cost.tolist(),
        "argmax_baseline": block(argmax_preds),
        "risk_aware": block(risk_preds),
        "safety_gate": gate_report(labels, risk_preds, accepted),
    }

    out_path = output_dir / "reports" / f"{args.mode}_clinical_safety_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def prow(name: str, r: dict) -> None:
        print(f"{name:<22} acc={r['accuracy']:.4f} qwk={r['quadratic_weighted_kappa']:.4f} f1={r['macro_f1']:.4f} "
              f"refSens={r['referable_sensitivity']:.4f} refSpec={r['referable_specificity']:.4f}")

    print("\n--- Test results ---")
    prow("Argmax (baseline)", results["argmax_baseline"])
    prow("Risk-aware (CRAD)", results["risk_aware"])
    print("\nPer-grade recall (argmax -> risk-aware):")
    names = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
    for i, n in enumerate(names):
        a = results["argmax_baseline"]["per_class_recall"][str(i)]
        b = results["risk_aware"]["per_class_recall"][str(i)]
        print(f"  {n:<18} {a:.3f} -> {b:.3f}")
    g = results["safety_gate"]
    print(f"\nSafety gate: coverage={g['coverage']:.3f} (refers {g['referral_rate']*100:.1f}% to human)")
    if "accepted_accuracy" in g:
        print(f"  accepted-case accuracy={g['accepted_accuracy']:.4f}, "
              f"referable sens={g.get('accepted_referable_sensitivity')}, "
              f"spec={g.get('accepted_referable_specificity')}")
    if "referred_case_error_rate" in g:
        print(f"  error rate among referred cases={g['referred_case_error_rate']:.4f} (caught by the gate)")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
