from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from datetime import datetime

import torch

import _bootstrap  # noqa: F401
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.loaders import build_loader, coral_pos_weight
from calibdrnet.models.efficientnet import EfficientNetCORAL
from calibdrnet.training.engine import append_epoch_history, build_scheduler, run_epoch, save_model
from calibdrnet.training.losses import CORALLoss, ORDCALLoss
from calibdrnet.utils import get_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    seed_everything(cfg["seed"])
    device = get_device()
    output_dir = Path(cfg["paths"]["output_dir"])
    split_dir = output_dir / "splits"
    run_id = os.environ.get("CALIBDRNET_RUN_ID") or datetime.now().strftime("%Y%m%d_%H%M%S_manual")

    train_csv = split_dir / "train_split.csv"
    val_csv = split_dir / "val_split.csv"
    if not train_csv.exists():
        raise FileNotFoundError("Run scripts/prepare_splits.py first.")

    train_loader = build_loader(
        train_csv,
        cfg["paths"]["train_images"],
        "train",
        cfg,
        weighted=cfg["training"].get("coral_weighted_sampler", False),
    )
    val_loader = build_loader(val_csv, cfg["paths"]["train_images"], "val", cfg)

    model = EfficientNetCORAL(
        cfg["num_classes"],
        cfg["training"]["pretrained"],
        cfg.get("model", {}).get("name", "efficientnet_b0"),
    ).to(device)
    pos_weight = None
    if cfg["training"].get("coral_loss_pos_weight", False):
        pos_weight = coral_pos_weight(train_csv, cfg["num_classes"]).to(device)
    if cfg["training"].get("ordinal_loss", "coral") == "ord_cal":
        ocfg = cfg.get("ord_cal", {})
        criterion = ORDCALLoss(
            num_classes=cfg["num_classes"],
            margin=ocfg.get("margin", 0.1),
            monotonic_weight=ocfg.get("monotonic_weight", 0.1),
            margin_weight=ocfg.get("margin_weight", 0.05),
            smoothness_weight=ocfg.get("smoothness_weight", 0.05),
            pos_weight=pos_weight,
        )
    else:
        criterion = CORALLoss(num_classes=cfg["num_classes"], pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = build_scheduler(optimizer, cfg)

    best_qwk = -1.0
    patience = 0
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            "coral",
            cfg["training"]["mixed_precision"],
            cfg["training"].get("max_train_batches"),
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            "coral",
            cfg["training"]["mixed_precision"],
            cfg["training"].get("max_val_batches"),
        )
        print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f} val_qwk={val_metrics['quadratic_weighted_kappa']:.4f}")
        if scheduler is not None:
            scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        print(f"  epoch_time={epoch_seconds:.1f}s")
        append_epoch_history(output_dir / "logs" / f"training_history_{run_id}_coral.csv", run_id, "coral", epoch, train_metrics, val_metrics, epoch_seconds)
        append_epoch_history(output_dir / "logs" / "training_history_all.csv", run_id, "coral", epoch, train_metrics, val_metrics, epoch_seconds)
        save_model(model, output_dir / "models" / "latest" / "coral_latest.pt", "coral", epoch, val_metrics)
        if cfg["training"].get("save_every_epoch", True):
            save_model(model, output_dir / "models" / "history" / run_id / f"coral_epoch_{epoch:03d}.pt", "coral", epoch, val_metrics)
        if val_metrics["quadratic_weighted_kappa"] > best_qwk:
            best_qwk = val_metrics["quadratic_weighted_kappa"]
            patience = 0
            save_model(model, output_dir / "models" / "coral_best.pt", "coral", epoch, val_metrics)
            save_model(
                model,
                output_dir / "models" / "history" / run_id / f"coral_best_epoch_{epoch:03d}_qwk_{best_qwk:.4f}.pt",
                "coral",
                epoch,
                val_metrics,
            )
        else:
            patience += 1
            min_epochs = cfg["training"].get("min_epochs", 0)
            early_stopping_enabled = cfg["training"].get("early_stopping", True)
            if (
                early_stopping_enabled
                and epoch >= min_epochs
                and patience >= cfg["training"]["early_stopping_patience"]
            ):
                print("Early stopping.")
                break

    print(f"Best CORAL val QWK={best_qwk:.4f} (best checkpoint saved to coral_best.pt).")


if __name__ == "__main__":
    main()
