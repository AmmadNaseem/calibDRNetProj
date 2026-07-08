from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import ClassSpecificTemperatureScaler, TemperatureScaler, probs_to_logits
from calibdrnet.clinical.recommendations import clinical_recommendation
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.loaders import build_loader
from calibdrnet.evaluation.metrics import classification_metrics
from calibdrnet.evaluation.plots import plot_confusion_matrix, plot_reliability_comparison, plot_reliability_diagram
from calibdrnet.evaluation.thresholds import apply_thresholds, load_thresholds, probability_to_score
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier, coral_logits_to_probs
from calibdrnet.uncertainty.distance import DistanceBank
from calibdrnet.utils import get_device, load_checkpoint, save_json, seed_everything


def _forward_probs(model, images: torch.Tensor, mode: str) -> torch.Tensor:
    raw_logits = model(images)
    if mode == "coral":
        return coral_logits_to_probs(raw_logits)
    return torch.softmax(raw_logits, dim=1)


def _probs_from_features(model, features: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "coral":
        return coral_logits_to_probs(model.head(features))
    return torch.softmax(model.classifier(features), dim=1)


@torch.no_grad()
def predict(
    model,
    loader,
    device: torch.device,
    mode: str,
    calibrator=None,
    max_batches: int | None = None,
    tta: bool = False,
):
    model.eval()
    uncalibrated_probs = []
    calibrated_probs = []
    all_labels = []
    all_features = []
    image_ids = []
    for batch_idx, batch in enumerate(tqdm(loader, leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        # Base view: compute backbone features once and reuse for both the
        # class probabilities and DIST-ENS distance uncertainty.
        features = model.backbone(images)
        probs_sum = _probs_from_features(model, features, mode)
        n_views = 1
        # Test-time augmentation: average over horizontal and vertical flips.
        if tta:
            probs_sum = probs_sum + _forward_probs(model, torch.flip(images, dims=[3]), mode)
            probs_sum = probs_sum + _forward_probs(model, torch.flip(images, dims=[2]), mode)
            n_views = 3
        probs = probs_sum / n_views
        logits = probs_to_logits(probs)
        uncalibrated = probs
        calibrated = torch.softmax(calibrator(logits), dim=1) if calibrator is not None else uncalibrated
        uncalibrated_probs.append(uncalibrated.cpu())
        calibrated_probs.append(calibrated.cpu())
        all_labels.append(labels.cpu())
        all_features.append(features.cpu())
        image_ids.extend(batch["image_id"])
    return (
        torch.cat(all_labels).numpy(),
        torch.cat(uncalibrated_probs).numpy(),
        torch.cat(calibrated_probs).numpy(),
        torch.cat(all_features),
        image_ids,
    )


@torch.no_grad()
def compute_efficiency(model, loader, device: torch.device, n_runs: int = 20) -> dict:
    model.eval()
    num_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    batch = next(iter(loader))
    sample = batch["image"][:1].to(device)
    for _ in range(3):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_runs):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - start) / n_runs * 1000.0
    return {
        "num_parameters": int(num_params),
        "model_size_mb": float(size_mb),
        "inference_time_ms": float(inference_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=["ce", "coral"], required=True)
    parser.add_argument("--temperature", default=None)
    parser.add_argument("--clincal", default=None, help="Path to a CLIN-CAL class-specific temperature scaler.")
    parser.add_argument("--distance-bank", default=None, help="Path to a DIST-ENS training embedding bank.")
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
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

    # CLIN-CAL (class-specific) takes precedence over global temperature scaling.
    calibrator = None
    calibrated = False
    if args.clincal:
        calibrator = ClassSpecificTemperatureScaler.load(args.clincal, device)
        calibrated = True
    elif args.temperature:
        calibrator = TemperatureScaler.load(args.temperature, device)
        calibrated = True

    distance_bank = DistanceBank.load(args.distance_bank, device) if args.distance_bank else None

    split_csv = output_dir / "splits" / f"{args.split}_split.csv"
    loader = build_loader(split_csv, cfg["paths"]["train_images"], args.split, cfg)
    labels, uncalibrated_probs, probs, features, image_ids = predict(
        model,
        loader,
        device,
        args.mode,
        calibrator,
        cfg["training"].get("max_eval_batches"),
        tta=cfg.get("evaluation", {}).get("tta", False),
    )

    distances = None
    uncertain_flags = None
    if distance_bank is not None:
        dist_tensor, uncertain_tensor = distance_bank.compute(features.to(device))
        distances = dist_tensor.cpu().numpy()
        uncertain_flags = uncertain_tensor.cpu().numpy()

    preds = None
    threshold_suffix = ""
    if args.thresholds:
        thresholds = load_thresholds(args.thresholds)
        preds = apply_thresholds(probability_to_score(probs), thresholds)
        threshold_suffix = "_thresholded"

    examples = []
    final_preds = probs.argmax(axis=1) if preds is None else preds
    confidences = probs.max(axis=1)
    top2_order = np.argsort(-probs, axis=1)[:, :2]
    for i, (image_id, label, pred, conf) in enumerate(zip(image_ids, labels, final_preds, confidences)):
        pred = int(pred)
        conf = float(conf)
        top2 = [
            {"grade": int(top2_order[i, 0]), "probability": float(probs[i, top2_order[i, 0]])},
            {"grade": int(top2_order[i, 1]), "probability": float(probs[i, top2_order[i, 1]])},
        ]
        example = {
            "image_id": image_id,
            "true_grade": int(label),
            "predicted_grade": pred,
            "confidence": conf,
            "top2_predictions": top2,
            **clinical_recommendation(
                pred,
                conf,
                reliable_threshold=cfg["clinical"]["reliable_confidence_threshold"],
                uncertain_threshold=cfg["clinical"]["uncertain_confidence_threshold"],
            ),
        }
        if distances is not None:
            example["distance_uncertainty"] = float(distances[i])
            example["distance_flag_review"] = bool(uncertain_flags[i])
        examples.append(example)

    name = f"{args.mode}_{args.split}_{'calibrated' if calibrated else 'uncalibrated'}{threshold_suffix}"
    metrics = classification_metrics(labels, probs, n_bins=cfg["calibration"]["n_bins"], preds=preds)
    metrics["efficiency"] = compute_efficiency(model, loader, device)
    if distances is not None:
        metrics["distance_uncertainty"] = {
            "mean_distance": float(distances.mean()),
            "max_distance": float(distances.max()),
            "flagged_for_review": int(uncertain_flags.sum()),
            "flagged_rate": float(uncertain_flags.mean()),
            "threshold": float(distance_bank.threshold),
        }
    save_json(metrics, output_dir / "reports" / f"{name}_metrics.json")
    save_json({"examples": examples}, output_dir / "reports" / f"{name}_clinical_examples.json")
    plot_confusion_matrix(metrics["confusion_matrix"], output_dir / "plots" / f"{name}_confusion_matrix.png")
    plot_reliability_diagram(metrics["reliability_bins"], output_dir / "plots" / f"{name}_reliability_diagram.png")
    if calibrated:
        before_bins = classification_metrics(labels, uncalibrated_probs, n_bins=cfg["calibration"]["n_bins"], preds=preds)["reliability_bins"]
        plot_reliability_comparison(
            before_bins,
            metrics["reliability_bins"],
            output_dir / "plots" / f"{name}_reliability_before_after.png",
        )
    auc = metrics.get("macro_auc_roc")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Macro AUC-ROC: {auc:.4f}" if auc is not None else "Macro AUC-ROC: n/a")
    print(f"QWK: {metrics['quadratic_weighted_kappa']:.4f}")
    print(f"ECE: {metrics['ece']:.4f}")
    print(f"Brier: {metrics['brier_score']:.4f}")
    if distances is not None:
        print(f"DIST-ENS flagged for review: {int(uncertain_flags.sum())}/{len(uncertain_flags)} (mean distance {distances.mean():.3f})")
    print(f"Params: {metrics['efficiency']['num_parameters']:,} | Size: {metrics['efficiency']['model_size_mb']:.2f} MB | Inference: {metrics['efficiency']['inference_time_ms']:.2f} ms")


if __name__ == "__main__":
    main()
