from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_root = path.resolve().parents[1]
    cfg["project_root"] = str(project_root)
    cfg["paths"]["output_dir"] = str((project_root / cfg["paths"]["output_dir"]).resolve())
    cfg["paths"]["dataset_root"] = str((project_root / cfg["paths"]["dataset_root"]).resolve())
    cfg["paths"]["train_csv"] = str((project_root / cfg["paths"]["train_csv"]).resolve())
    cfg["paths"]["train_images"] = str((project_root / cfg["paths"]["train_images"]).resolve())
    return cfg


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    output_dir = Path(cfg["paths"]["output_dir"])
    for name in ["splits", "models", "plots", "reports", "gradcam", "logs"]:
        (output_dir / name).mkdir(parents=True, exist_ok=True)

