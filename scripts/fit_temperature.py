from __future__ import annotations

import argparse
from pathlib import Path

import torch

import _bootstrap  # noqa: F401
from calibdrnet.calibration.temperature import TemperatureScaler, probs_to_logits
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.loaders import build_loader
from calibdrnet.evaluation.collect import collect_probs_and_labels
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier
from calibdrnet.utils import get_device, load_checkpoint, seed_everything


@torch.no_grad()
def collect_logits(model, loader, device: torch.device, mode: str, max_batches: int | None = None, tta: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    # Fit on the same TTA-averaged log-prob logits that evaluation calibrates.
    labels, probs = collect_probs_and_labels(model, loader, device, mode, tta=tta, max_batches=max_batches)
    return probs_to_logits(probs), labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=["ce", "coral"], required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = get_device()
    output_dir = Path(cfg["paths"]["output_dir"])
    val_csv = output_dir / "splits" / "val_split.csv"

    model_name = cfg.get("model", {}).get("name", "efficientnet_b0")
    model = EfficientNetCORAL(cfg["num_classes"], False, model_name) if args.mode == "coral" else EfficientNetClassifier(cfg["num_classes"], False, model_name)
    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    val_loader = build_loader(val_csv, cfg["paths"]["train_images"], "val", cfg)
    tta = cfg.get("evaluation", {}).get("tta", False)
    logits, labels = collect_logits(model, val_loader, device, args.mode, cfg["training"].get("max_val_batches"), tta=tta)
    scaler = TemperatureScaler().to(device)
    temperature = scaler.fit(logits.to(device), labels.to(device), max_iter=cfg["calibration"]["max_iter"])
    out_path = output_dir / "models" / f"temperature_{args.mode}.pt"
    scaler.save(out_path)
    print(f"Temperature={temperature:.4f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
