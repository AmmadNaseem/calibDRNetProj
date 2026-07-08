"""Shared probability collection that exactly mirrors scripts/evaluate.py.

Calibrators (temperature / CLIN-CAL) and QWK thresholds are fitted on
validation probabilities and later applied to test probabilities computed by
``scripts/evaluate.py``. Evaluation averages TTA views and converts the
averaged probabilities back to log-space before calibration. If fitting uses
raw logits or skips TTA, the score scale shifts and the fitted parameters
collapse at evaluation time (this previously drove the CE thresholded
accuracy down to ~0.30). This module keeps both sides identical.
"""

from __future__ import annotations

import torch
from tqdm import tqdm

from calibdrnet.models.efficientnet import coral_logits_to_probs


def _forward_probs(model, images: torch.Tensor, mode: str) -> torch.Tensor:
    raw_logits = model(images)
    if mode == "coral":
        return coral_logits_to_probs(raw_logits)
    return torch.softmax(raw_logits, dim=1)


@torch.no_grad()
def collect_probs_and_labels(
    model,
    loader,
    device: torch.device,
    mode: str,
    tta: bool = False,
    max_batches: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (labels, probs) computed the same way evaluation computes them."""
    model.eval()
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch_idx, batch in enumerate(tqdm(loader, leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = batch["image"].to(device)
        probs = _forward_probs(model, images, mode)
        if tta:
            probs = probs + _forward_probs(model, torch.flip(images, dims=[3]), mode)
            probs = probs + _forward_probs(model, torch.flip(images, dims=[2]), mode)
            probs = probs / 3.0
        all_probs.append(probs.cpu())
        all_labels.append(batch["label"])
    return torch.cat(all_labels), torch.cat(all_probs)
