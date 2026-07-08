from __future__ import annotations

import argparse
from pathlib import Path

import torch

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import ClassSpecificTemperatureScaler, TemperatureScaler, probs_to_logits
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.loaders import build_loader
from calibdrnet.evaluation.collect import collect_probs_and_labels
from calibdrnet.evaluation.metrics import classification_metrics
from calibdrnet.evaluation.thresholds import apply_thresholds, optimize_qwk_thresholds, probability_to_score, save_thresholds
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier
from calibdrnet.utils import get_device, load_checkpoint, seed_everything


@torch.no_grad()
def collect_probs(model, loader, device: torch.device, mode: str, calibrator=None, tta: bool = False):
    # Mirror evaluate.py exactly: TTA-average the probabilities first, then
    # calibrate the log-probabilities of the averaged distribution.
    labels, probs = collect_probs_and_labels(model, loader, device, mode, tta=tta)
    if calibrator is not None:
        probs = torch.softmax(calibrator(probs_to_logits(probs.to(device))), dim=1).cpu()
    return labels.numpy(), probs.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=["ce", "coral"], required=True)
    parser.add_argument("--temperature", default=None)
    parser.add_argument("--clincal", default=None, help="CLIN-CAL calibrator; must match the one used at evaluation.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = get_device()
    output_dir = Path(cfg["paths"]["output_dir"])
    model_name = cfg.get("model", {}).get("name", "efficientnet_b0")

    model = EfficientNetCORAL(cfg["num_classes"], False, model_name) if args.mode == "coral" else EfficientNetClassifier(cfg["num_classes"], False, model_name)
    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    # Thresholds must be optimised on the SAME calibrated probabilities that
    # evaluation applies them to, otherwise the expected-value scores shift and
    # the QWK thresholds collapse. CLIN-CAL takes precedence over global scaling.
    if args.clincal:
        calibrator = ClassSpecificTemperatureScaler.load(args.clincal, device)
    elif args.temperature:
        calibrator = TemperatureScaler.load(args.temperature, device)
    else:
        calibrator = None

    val_loader = build_loader(output_dir / "splits" / "val_split.csv", cfg["paths"]["train_images"], "val", cfg)
    tta = cfg.get("evaluation", {}).get("tta", False)
    labels, probs = collect_probs(model, val_loader, device, args.mode, calibrator, tta=tta)
    thresholds = optimize_qwk_thresholds(labels, probs)
    preds = apply_thresholds(probability_to_score(probs), thresholds)
    metrics = classification_metrics(labels, probs, n_bins=cfg["calibration"]["n_bins"], preds=preds)

    out_path = output_dir / "models" / f"thresholds_{args.mode}.json"
    save_thresholds(out_path, thresholds, "validation_qwk")
    print(f"Thresholds: {thresholds}")
    print(f"Validation thresholded QWK: {metrics['quadratic_weighted_kappa']:.4f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
