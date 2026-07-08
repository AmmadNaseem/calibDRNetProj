from __future__ import annotations

from pathlib import Path
import csv

import torch
from torch import nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from calibdrnet.evaluation.metrics import classification_metrics
from calibdrnet.models.efficientnet import coral_logits_to_probs


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    """Cosine annealing learning-rate schedule with optional linear warmup.

    Returns None when the schedule is disabled via ``training.lr_scheduler: false``.
    Step once per epoch.
    """
    tcfg = cfg["training"]
    if not tcfg.get("lr_scheduler", True):
        return None
    epochs = int(tcfg["epochs"])
    warmup = int(tcfg.get("warmup_epochs", 0))
    if warmup > 0 and epochs > warmup:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=warmup
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup_sched, cosine_sched], milestones=[warmup]
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    mode: str,
    mixed_precision: bool = True,
    max_batches: int | None = None,
) -> dict:
    is_train = optimizer is not None
    model.train(is_train)
    scaler = GradScaler("cuda", enabled=mixed_precision and device.type == "cuda")
    total_loss = 0.0
    all_labels = []
    all_probs = []

    seen = 0
    for batch_idx, batch in enumerate(tqdm(loader, leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        seen += images.size(0)
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with autocast("cuda", enabled=mixed_precision and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.detach().cpu()) * images.size(0)
        if mode == "coral":
            probs = coral_logits_to_probs(logits.detach())
        else:
            probs = torch.softmax(logits.detach(), dim=1)
        all_probs.append(probs.cpu())
        all_labels.append(labels.cpu())

    labels_tensor = torch.cat(all_labels)
    probs_tensor = torch.cat(all_probs)
    metrics = classification_metrics(labels_tensor.numpy(), probs_tensor.numpy())
    metrics["loss"] = total_loss / max(seen, 1)
    return metrics


def save_model(
    model: nn.Module,
    path: str | Path,
    mode: str,
    epoch: int,
    metrics: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "mode": mode,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def append_epoch_history(
    path: str | Path,
    run_id: str,
    mode: str,
    epoch: int,
    train_metrics: dict,
    val_metrics: dict,
    epoch_seconds: float | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    row = {
        "run_id": run_id,
        "mode": mode,
        "epoch": epoch,
        "epoch_seconds": round(epoch_seconds, 2) if epoch_seconds is not None else None,
        "train_loss": train_metrics.get("loss"),
        "train_accuracy": train_metrics.get("accuracy"),
        "train_macro_f1": train_metrics.get("macro_f1"),
        "train_qwk": train_metrics.get("quadratic_weighted_kappa"),
        "val_loss": val_metrics.get("loss"),
        "val_accuracy": val_metrics.get("accuracy"),
        "val_macro_f1": val_metrics.get("macro_f1"),
        "val_qwk": val_metrics.get("quadratic_weighted_kappa"),
        "val_ece": val_metrics.get("ece"),
        "val_brier": val_metrics.get("brier_score"),
    }
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
