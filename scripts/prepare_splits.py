from __future__ import annotations

import argparse
import random
from pathlib import Path

import _bootstrap  # noqa: F401
from calibdrnet.config import ensure_output_dirs, load_config
from calibdrnet.data.splits import create_stratified_splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_output_dirs(cfg)
    random.seed(cfg["seed"])
    split_dir = Path(cfg["paths"]["output_dir"]) / "splits"
    paths = create_stratified_splits(
        train_csv=cfg["paths"]["train_csv"],
        output_dir=split_dir,
        seed=cfg["seed"],
        train_size=cfg["split"]["train_size"],
        val_size=cfg["split"]["val_size"],
        test_size=cfg["split"]["test_size"],
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
