from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F


class DistanceBank:
    """DIST-ENS: distance-aware epistemic uncertainty from a training embedding bank.

    Stores L2-normalised backbone embeddings of the training set. At inference the
    cosine similarity of a test embedding to its nearest training neighbour is
    converted to a distance in ``[0, 1]``; large distances indicate the sample is
    far from anything seen during training (novel/out-of-distribution) and should
    be flagged for expert review. Uses a single forward pass — far cheaper than
    Monte Carlo dropout or deep ensembles.
    """

    def __init__(self, embeddings: torch.Tensor, threshold: float = 0.70) -> None:
        self.embeddings = F.normalize(embeddings.float(), dim=1)
        self.threshold = float(threshold)

    @torch.no_grad()
    def compute(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (distance, uncertain_mask) for a batch of backbone features."""
        feats = F.normalize(features.float().to(self.embeddings.device), dim=1)
        similarities = feats @ self.embeddings.T
        max_similarity, _ = similarities.max(dim=1)
        distance = 1.0 - torch.sigmoid(max_similarity)
        uncertain = distance > self.threshold
        return distance, uncertain

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"embeddings": self.embeddings.cpu(), "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "DistanceBank":
        data = torch.load(Path(path), map_location=device)
        bank = cls(data["embeddings"].to(device), data.get("threshold", 0.70))
        return bank


@torch.no_grad()
def extract_embeddings(model, loader, device: torch.device, max_batches: int | None = None) -> torch.Tensor:
    """Extract backbone (global-average-pooled) embeddings for every sample in a loader."""
    model.eval()
    chunks = []
    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = batch["image"].to(device)
        features = model.backbone(images)
        chunks.append(features.detach().cpu())
    return torch.cat(chunks, dim=0)
