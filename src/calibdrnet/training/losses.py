from __future__ import annotations

import torch
from torch import nn

from calibdrnet.data.dataset import make_level_targets
from calibdrnet.models.efficientnet import coral_logits_to_probs


class CORALLoss(nn.Module):
    def __init__(self, num_classes: int = 5, pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        levels = make_level_targets(labels, self.num_classes)
        return self.loss(logits, levels)


class ORDCALLoss(nn.Module):
    """ORD-CAL: monotonicity-constrained ordinal loss with margin separation.

    Combines four terms on the ``num_classes - 1`` cumulative threshold logits:
    1. CORAL base term (BCE over cumulative "grade > k" targets) — the proven core.
    2. Monotonicity penalty enforcing P(y>0) >= P(y>1) >= ... (non-increasing
       cumulative probabilities) so reconstructed class probabilities stay valid.
    3. Margin separation between adjacent reconstructed class probabilities so
       clinically similar grades (e.g. 2 vs 3) remain distinguishable.
    4. Smoothness regularization keeping neighbouring threshold logits close,
       stabilising the ordinal geometry.
    """

    def __init__(
        self,
        num_classes: int = 5,
        margin: float = 0.1,
        monotonic_weight: float = 0.1,
        margin_weight: float = 0.05,
        smoothness_weight: float = 0.05,
        pos_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.margin = margin
        self.monotonic_weight = monotonic_weight
        self.margin_weight = margin_weight
        self.smoothness_weight = smoothness_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        levels = make_level_targets(labels, self.num_classes)
        loss_base = self.bce(logits, levels)

        cum_probs = torch.sigmoid(logits)
        # Monotonicity: penalise any increase across successive thresholds.
        loss_monotonic = torch.relu(cum_probs[:, 1:] - cum_probs[:, :-1] + self.margin).mean()

        # Margin separation between adjacent reconstructed class probabilities.
        class_probs = coral_logits_to_probs(logits)
        adjacent_diff = (class_probs[:, :-1] - class_probs[:, 1:]).abs()
        loss_margin = torch.relu(self.margin - adjacent_diff).mean()

        # Smoothness of neighbouring threshold logits.
        loss_smooth = torch.nn.functional.mse_loss(logits[:, 1:], logits[:, :-1])

        return (
            loss_base
            + self.monotonic_weight * loss_monotonic
            + self.margin_weight * loss_margin
            + self.smoothness_weight * loss_smooth
        )


