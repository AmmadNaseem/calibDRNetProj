from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.loaders import build_loader
from calibdrnet.models.efficientnet import EfficientNetCORAL, EfficientNetClassifier
from calibdrnet.uncertainty.distance import DistanceBank, extract_embeddings
from calibdrnet.utils import get_device, load_checkpoint, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the DIST-ENS training embedding bank.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--mode", choices=["ce", "coral"], required=True)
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

    train_csv = output_dir / "splits" / "train_split.csv"
    train_loader = build_loader(train_csv, cfg["paths"]["train_images"], "val", cfg)
    embeddings = extract_embeddings(model, train_loader, device, cfg["training"].get("max_train_batches"))

    threshold = cfg.get("uncertainty", {}).get("distance_threshold", 0.70)
    bank = DistanceBank(embeddings, threshold=threshold)
    out_path = output_dir / "models" / f"distance_bank_{args.mode}.pt"
    bank.save(out_path)
    print(f"DIST-ENS bank: {embeddings.shape[0]} embeddings, dim={embeddings.shape[1]}, threshold={threshold}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
