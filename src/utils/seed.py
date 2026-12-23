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
SMOKE_ROOT: Path = PROJECT_ROOT / "outputs" / "smoke"

# Deterministic cuBLAS needs this before the first CUDA matrix product.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) and force deterministic kernels.

    The flash and memory-efficient attention backends have non-deterministic gradients,
    so only the math backend stays enabled.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True)


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, smoke: bool = False) -> dict[str, Any]:
    """Load the YAML config, resolve every entry of ``paths`` to an absolute path
    (relative to the config file's directory) and create those directories.

    Args:
        path: Path to ``config.yaml``. Relative paths are resolved against the
            current working directory first, then against the project root.
        smoke: With the default config, resolve ``paths`` under ``outputs/smoke`` so a
            smoke run cannot overwrite full results. Custom configs keep their paths.

    Returns:
        The parsed configuration dictionary. ``config["paths"]`` values are
        absolute path strings and ``config["project_root"]`` holds the directory
        they are relative to.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh)

    root = SMOKE_ROOT if smoke and cfg_path == DEFAULT_CONFIG_PATH else cfg_path.parent
    config["project_root"] = str(root)
    resolved: dict[str, str] = {}
    for key, rel in config.get("paths", {}).items():
        p = Path(rel)
        p = p if p.is_absolute() else root / p
        p.mkdir(parents=True, exist_ok=True)
        resolved[key] = str(p)
    config["paths"] = resolved
    return config
