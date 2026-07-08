from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class TemperatureScaler(nn.Module):
    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(init_temperature))))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp_min(1e-6)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
        self.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.detach().cpu())

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"temperature": float(self.temperature.detach().cpu())}, path)

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "TemperatureScaler":
        data = torch.load(Path(path), map_location=device)
        scaler = cls(data["temperature"]).to(device)
        scaler.eval()
        return scaler


class ClassSpecificTemperatureScaler(nn.Module):
    """CLIN-CAL: class-specific (vector) temperature scaling.

    Standard temperature scaling divides all logits by a single scalar T,
    treating every DR grade identically. CLIN-CAL learns one temperature per
    class and jointly optimises them by negative log-likelihood on the
    validation set, giving better-calibrated per-grade confidence. Falls back to
    behaving like global scaling when all temperatures converge to the same value.
    """

    def __init__(self, num_classes: int = 5, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.log_temperature = nn.Parameter(
            torch.full((num_classes,), float(torch.log(torch.tensor(float(init_temperature)))))
        )

    # Keep per-class temperatures in a clinically sensible range. Rare grades
    # (e.g. grade 3) have very few validation samples, so an unconstrained fit
    # can drive their temperature to extreme values (>>1) that destroy overall
    # calibration. Clamping plus L2 regularisation toward T=1 prevents this.
    MIN_TEMPERATURE = 0.5
    MAX_TEMPERATURE = 3.0

    @property
    def temperatures(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(self.MIN_TEMPERATURE, self.MAX_TEMPERATURE)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperatures

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200, reg_weight: float = 0.05) -> list[float]:
        self.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            # L2 penalty pulls log-temperatures toward 0 (i.e. T=1), so classes
            # with too little data fall back to no rescaling instead of blowing up.
            reg = reg_weight * (self.log_temperature ** 2).mean()
            loss = criterion(self.forward(logits), labels) + reg
            loss.backward()
            return loss

        optimizer.step(closure)
        return [float(t) for t in self.temperatures.detach().cpu()]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"temperatures": [float(t) for t in self.temperatures.detach().cpu()]},
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device) -> "ClassSpecificTemperatureScaler":
        data = torch.load(Path(path), map_location=device)
        temps = torch.tensor(data["temperatures"], dtype=torch.float32)
        scaler = cls(num_classes=temps.numel()).to(device)
        with torch.no_grad():
            scaler.log_temperature.copy_(torch.log(temps.clamp_min(1e-6)).to(device))
        scaler.eval()
        return scaler


def probs_to_logits(probs: torch.Tensor) -> torch.Tensor:
    return torch.log(probs.clamp_min(1e-8))

