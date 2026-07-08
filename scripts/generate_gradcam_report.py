from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import TemperatureScaler, probs_to_logits
from calibdrnet.clinical.recommendations import GRADE_NAMES, clinical_recommendation
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.dataset import APTOSDataset
from calibdrnet.explainability.gradcam import GradCAM, get_efficientnet_last_conv, save_gradcam_overlay
from calibdrnet.explainability.explain import explain_prediction
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier, coral_logits_to_probs
from calibdrnet.utils import get_device, load_checkpoint, save_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=["ce", "coral"], required=True)
    parser.add_argument("--temperature", default=None)
    parser.add_argument("--max-images", type=int, default=12)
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
    model.eval()
    scaler = TemperatureScaler.load(args.temperature, device) if args.temperature else None

    dataset = APTOSDataset(
        output_dir / "splits" / "test_split.csv",
        cfg["paths"]["train_images"],
        "test",
        cfg["image"]["size"],
        cfg["image"]["clahe"],
        cfg["image"]["clahe_clip_limit"],
        cfg["image"]["clahe_tile_grid_size"],
    )
    gradcam = GradCAM(model, get_efficientnet_last_conv(model))
    report = []

    for idx in range(min(args.max_images, len(dataset))):
        item = dataset[idx]
        image_tensor = item["image"].unsqueeze(0).to(device)
        label = int(item["label"].item())
        image_id = str(item["image_id"])
        raw_logits = model(image_tensor)
        if args.mode == "coral":
            probs = coral_logits_to_probs(raw_logits)
            logits = probs_to_logits(probs)
        else:
            logits = raw_logits
        if scaler is not None:
            logits = scaler(logits)
        probs = torch.softmax(logits, dim=1)
        pred = int(probs.argmax(dim=1).item())
        confidence = float(probs.max().item())
        probs_np = probs.squeeze(0).detach().cpu().numpy()
        top2_order = probs_np.argsort()[::-1][:2]
        top2 = [
            {"grade": int(top2_order[0]), "probability": float(probs_np[top2_order[0]])},
            {"grade": int(top2_order[1]), "probability": float(probs_np[top2_order[1]])},
        ]
        cam = gradcam(image_tensor, pred if args.mode == "ce" else min(pred, cfg["num_classes"] - 2))

        image_path = Path(cfg["paths"]["train_images"]) / f"{image_id}.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        title = f"True: {GRADE_NAMES[label]} | Pred: {GRADE_NAMES[pred]} | Conf: {confidence:.2f}"
        out_path = output_dir / "gradcam" / f"{image_id}_{args.mode}.png"
        save_gradcam_overlay(image, cam, out_path, title)
        recommendation = clinical_recommendation(
            pred,
            confidence,
            reliable_threshold=cfg["clinical"]["reliable_confidence_threshold"],
            uncertain_threshold=cfg["clinical"]["uncertain_confidence_threshold"],
        )
        explanation = explain_prediction(
            cam,
            pred,
            confidence,
            top2=top2,
            calibration_status=recommendation.get("calibration_status"),
            recommendation=recommendation.get("recommendation"),
        )
        report.append(
            {
                "image_id": image_id,
                "true_grade": label,
                "predicted_grade": pred,
                "confidence": confidence,
                "top2_predictions": top2,
                "gradcam_path": str(out_path),
                "explanation": explanation,
                **recommendation,
            }
        )

    gradcam.remove_hooks()
    save_json({"gradcam_examples": report}, output_dir / "reports" / f"{args.mode}_gradcam_report.json")
    print(f"Saved Grad-CAM examples to {output_dir / 'gradcam'}")


if __name__ == "__main__":
    main()
