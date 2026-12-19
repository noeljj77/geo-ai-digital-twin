"""Reproducibility and configuration utilities shared by every block."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) and force deterministic cuDNN."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML config, resolve every entry of ``paths`` to an absolute path
    (relative to the config file's directory) and create those directories.

    Args:
        path: Path to ``config.yaml``. Relative paths are resolved against the
            current working directory first, then against the project root.

    Returns:
        The parsed configuration dictionary. ``config["paths"]`` values are
        absolute path strings and ``config["project_root"]`` holds the config
        file's directory.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh)

    root = cfg_path.parent
    config["project_root"] = str(root)
    resolved: dict[str, str] = {}
    for key, rel in config.get("paths", {}).items():
        p = Path(rel)
        p = p if p.is_absolute() else root / p
        p.mkdir(parents=True, exist_ok=True)
        resolved[key] = str(p)
    config["paths"] = resolved
    return config
